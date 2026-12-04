//! `ti gen`: self-play game generator for the data flywheel.
//!
//! Why it lives in the hub: the Modal image builds only `ti`. `ti sprt` needs an external engine binary, so it
//! cannot generate games there; this command plays the games in-process against the linked engine crate and
//! writes BINARY files only (D806, user order: no JSON for game data): STEM.tgam (standard game file) + STEM.tbst (the
//! engine's best move and score per ply + the game's DAG id), see `BinOut`.
//!
//! Rules: Botzone. The game ends the moment either side is stuck and the mobile side absorbs the empties
//! (`bz_over` / `bz_counts`), so no pass is ever emitted.
//!
//!   ti gen --out STEM [--games 500] [--unsafe-fixed-nodes N] [--threads auto]
//!          [--seq-dag DB (default data/dag/seq_dag.db)] [--src NAME] [--book FILE] [--book0 N]
//!          [--label-dump FILE] [--label-from-ply N (default 4: skip armD labels on opening plies)]
//!
//! LAWS A12 (D927): the engine is the current main, proved before the first game by `genguard::require_main_engine`
//! (node-for-node equal to the main gate exe); --network / --policy / --tt-bits / --time-ms are refused, TT = 2^22;
//! weakening via --unsafe-fixed-nodes is explicit opt-in only and is NEVER used for training data.
//!
//! WHY armD IS THE DEFAULT (DO NOT SIMPLIFY — see crate::armlabel + D1827):
//! fixed 5k-node labels bake the D1944/D1948 late-game compression blind spot into training
//! (v29 static sits at +-100 where mates live at +-1995x). armD greedy-regret costs a mean
//! ~2,638 nodes/label (med 779, p90 7898) — 4.89x cheaper than Arm C — because ~49% of
//! positions exit at R1_quiet depth 2. Reverting the default to fixed nodes reinstates
//! the blind spot AND burns ~5x the label compute.
//!
//! LAWS A12 (D927): the engine is ALWAYS the current main, proved before the first game by `genguard::require_main_engine`
//! (node-for-node equal to the main gate exe); --network / --policy / --tt-bits / --time-ms are refused, TT = 2^22,
//! nodes >= 5,000; STEM.engine.json records which main made the files; an existing STEM is never overwritten.
//!
//! THE ONE RULE (user order, D787; D804: the database is the sequence DAG = PGN-like game sequences): the game record
//! is the chain of moves from the start. At every ply take the legal moves, ask the sequence DAG which of them continue
//! a recorded game that has exactly the moves played so far (a game still being played on another thread counts),
//! search with the engine (5,000 nodes) and play the engine's BEST ROOT MOVE THAT HAS NOT BEEN PLAYED YET after this
//! sequence. If every legal move continues a recorded sequence, play the engine's best move. Once the sequence matches
//! nothing recorded, every move is new. Nothing else.
//!
//! Each finished game is written to the sequence DAG (numeric game id `gid`). A game whose complete sequence is already
//! in the DAG is NOT written to the files again (counted as a duplicate in the log); a stored game's `gid` is in the .tbst.
//!
//! Defaults: 5,000 nodes per move, up to 6 threads. `--book` gives start positions (the engine is never changed by it).
//! CLEAN STOP (user D1174): a file named STOP in the --out folder (or `--stop-file PATH`) is checked before every new
//! game: no new game starts, the games already being played finish and are written, the files are closed, exit 0.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;


use titanium::nnue::Nnue;
use titanium::search::{IterSnap, SearchResult, StopReason, MATE};
use titanium::{Board, Move, MoveList, SearchLimits, Searcher};

const MATE_BOUND: i32 = MATE - 2000;

use crate::dag::{move_text, seq_child, seq_code, seq_root, SeqDag};

/// Guard `.tbst`/`.tgam` training labels against partial-iteration phantom mates (`D1713`).
/// When a node/time-capped search aborts mid-iteration with a mate claim (`|score| >= MATE_BOUND`),
/// fall back to the newest prior completed `IterSnap` (if non-mate or proven within its depth horizon),
/// or emit `NO_SCORE` so `ti data games-tdat` omits the position rather than writing an unverified proof.
fn safe_gen_score(res: &SearchResult) -> i16 {
    if res.score.abs() < MATE_BOUND || matches!(res.stopped_by, None | Some(StopReason::Completed)) {
        return titanium::ttcodec::enc_score(res.score);
    }
    let completed = &res.iters[..res.iters.len().saturating_sub(1)];
    for snap in completed.iter().rev() {
        if snap.score.abs() < MATE_BOUND {
            return titanium::ttcodec::enc_score(snap.score);
        }
        let plies = (MATE - snap.score.abs()).max(0) as u32;
        if u32::from(snap.depth) >= plies {
            return titanium::ttcodec::enc_score(snap.score);
        }
    }
    crate::gamedata::NO_SCORE
}

/// Edge text of a move as the position DAG stores it (clone source normalised by the engine's move decoder).
pub(crate) fn edge_text(b: &Board, m: Move) -> String {
    let m = if m.is_pass() { m } else { titanium::ttcodec::decode_move(b, titanium::ttcodec::move_code(m)).unwrap_or(m) };
    move_text(m)
}

/// Binary output of `ti gen` (user order D806: no JSON for game data). Two files, games in the same order:
///   `STEM.tgam`: the standard game file (docs/DATASET_GUIDE.md 3.1, version 1): played move + depth + score per ply.
///   `STEM.tbst`: the labels the game file has no room for. Header 24 B: `TBST`, u32 version 1, u64 games, u64 plies; then per
///   game: u32 `gid` (the game's id in the sequence DAG), then per ply 4 B: u16 move code (10 bits, the ENGINE'S OWN best
///   move at this position, whether or not novelty played another one) + i16 score code of that best move (mover's view).
/// Counts in both headers are rewritten after every game, so a killed run leaves readable files.
pub(crate) struct BinOut {
    tg: File,
    tb: File,
    pub games: u64,
    pub plies: u64,
}

impl BinOut {
    pub(crate) fn create(stem: &str) -> std::io::Result<BinOut> {
        let mut o = BinOut { tg: File::create(format!("{stem}.tgam"))?, tb: File::create(format!("{stem}.tbst"))?, games: 0, plies: 0 };
        let mut h = [0u8; 32];
        h[0..4].copy_from_slice(crate::gamedata::TGAM_MAGIC);
        h[4..8].copy_from_slice(&1u32.to_le_bytes());
        h[24..28].copy_from_slice(&1u32.to_le_bytes()); // one source
        o.tg.write_all(&h)?;
        let mut t = [0u8; 24];
        t[0..4].copy_from_slice(b"TBST");
        t[4..8].copy_from_slice(&1u32.to_le_bytes());
        o.tb.write_all(&t)?;
        Ok(o)
    }

    /// Append one game: the packed game and its labels `(best move code, best score code)` per ply.
    pub(crate) fn append(&mut self, g: &crate::gamedata::PackedGame, gid: u32, best: &[(u16, i16)]) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom};
        debug_assert_eq!(g.plies.len(), best.len());
        let mut buf = Vec::with_capacity(g.byte_len());
        g.write(&mut buf)?;
        self.tg.write_all(&buf)?;
        let mut lb = Vec::with_capacity(4 + best.len() * 4);
        lb.extend_from_slice(&gid.to_le_bytes());
        for &(c, s) in best {
            lb.extend_from_slice(&c.to_le_bytes());
            lb.extend_from_slice(&s.to_le_bytes());
        }
        self.tb.write_all(&lb)?;
        self.games += 1;
        self.plies += g.plies.len() as u64;
        self.tg.seek(SeekFrom::Start(8))?;
        self.tg.write_all(&self.games.to_le_bytes())?;
        self.tg.write_all(&self.plies.to_le_bytes())?;
        self.tg.seek(SeekFrom::End(0))?;
        self.tb.seek(SeekFrom::Start(8))?;
        self.tb.write_all(&self.games.to_le_bytes())?;
        self.tb.write_all(&self.plies.to_le_bytes())?;
        self.tb.seek(SeekFrom::End(0))?;
        Ok(())
    }
}

/// sequence hash -> (move code -> games in flight that played it)
type Fly = HashMap<u64, HashMap<u16, u32>>;

#[derive(Default)]
struct Counters {
    /// plies played
    plies: AtomicU64,
    /// the engine's best move had not been played after this sequence
    best_new: AtomicU64,
    /// the best move had been played; a lower ranked, never played move was taken
    switched: AtomicU64,
    /// every move the engine can choose had been played; novelty ignored, best move taken
    all_seen: AtomicU64,
    least_sw: AtomicU64,
    /// engine searches made (fixed-budget first choices + exclusion re-searches; armD-labeled plies skip the fixed search)
    searches: AtomicU64,
    /// wall time all threads spent in DAG reads and write-backs (nanoseconds, summed over threads)
    dag_ns: AtomicU64,
    /// the engine returned an already played move although unplayed ones existed (the ban did not take): must stay 0
    ban_miss: AtomicU64,
    dag_written: AtomicU64,
    dag_retries: AtomicU64,
    /// games whose complete sequence was already in the DAG (not written to the file)
    dup_games: AtomicU64,
    /// D24 armD labels produced via the shared label_position entry point
    armd_labels: AtomicU64,
    /// armD labels that hit the 40k fuse with no rule firing
    armd_fuse: AtomicU64,
    /// poison drops (unconfirmed mates / mate-scale cliffs; never trained on)
    armd_poison: AtomicU64,
    /// too-easy skips (forced wins; proof territory, never trained on)
    armd_skipped: AtomicU64,
    /// armD label nodes spent in total (canary: compare vs ~2,638/row reference)
    armd_nodes: AtomicU64,
    /// unlabeled plies (opening book skip + R0 tail fast playout): best_bin filler
    unlabeled_plies: AtomicU64,
    /// games that entered R0 tail mode
    tail_games: AtomicU64,
    /// tail games whose real result contradicts the leader at the trigger
    tail_flip: AtomicU64,
    /// reason histogram for the canary report
    armd_reasons: Mutex<HashMap<&'static str, u64>>,
}

/// D2112 (tightened GLM option): fixed-budget labeling is experiment-only.
/// The standard path always uses armD; `--unsafe-fixed-nodes` or an explicit
/// `--nodes` without `--experiment` is a hard refusal, not a warning.
pub(crate) fn fixed_budget_needs_experiment(
    unsafe_fixed: Option<u64>,
    explicit_nodes: Option<u64>,
    exp: &Option<String>,
) -> bool {
    (unsafe_fixed.is_some() || explicit_nodes.is_some()) && exp.is_none()
}

/// R0-tail trigger (counsel D3): two consecutive LABELED R0 plies with the same
/// absolute leader start unlabeled fast playout. Movers alternate sides, so an
/// equal leader shows as opposite signs; the leader is the winning side.
/// Non-R0 plies reset the streak. Returns Some(absolute winning side 0/1).
/// Absolute colors: occ[0] = black = side to move when turn == 0.
pub(crate) fn r0_tail_update(prev: &mut Option<(i8, u8)>, reason: &str, score: i32, turn: u8) -> Option<u8> {
    if reason != "R0_saturated" {
        *prev = None;
        return None;
    }
    let s = score.signum() as i8;
    let out = match *prev {
        Some((ps, _)) if s != 0 && ps != 0 && s != ps => Some(if score > 0 { turn } else { 1 - turn }),
        _ => None,
    };
    *prev = Some((s, turn));
    out
}

pub fn run_gen(args: &[String]) -> ExitCode {
    let Some(out) = crate::flag_str(args, "--out") else {
        eprintln!("usage: ti gen --out STEM [--games 500] [--unsafe-fixed-nodes N] [--threads auto] [--seq-dag DB] [--src NAME] [--book FILE] [--book0 N] [--stop-file PATH (default: STOP in the --out folder)] [--label-dump FILE] [--label-from-ply N (default 4: skip armD labels on opening plies)]");
        eprintln!("  default labels: armD greedy-regret (D1827, shared with ti ltc); fixed-budget labels require explicit --unsafe-fixed-nodes N (never for training data)");
        return ExitCode::FAILURE;
    };
    // D1174: clean stop. Before each new game the threads look for this file; if it exists no new game starts.
    let stop_file = crate::flag_str(args, "--stop-file").unwrap_or_else(|| {
        let dir = std::path::Path::new(&out).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
        dir.join("STOP").to_string_lossy().into_owned()
    });
    // Optional per-position label dump (canary + audits). Carries the ABSOLUTE position
    // (occ_black, occ_white, turn) so the D24 canary can feed the exact same triples to
    // ti ltc (converted to its mover-relative input convention) and require bit-identical
    // (score, nodes, depth, reason, decision, best-code) back.
    let label_dump: Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>> = match crate::flag_str(args, "--label-dump") {
        Some(p) => match std::fs::File::create(&p) {
            Ok(f) => {
                let mut w = std::io::BufWriter::new(f);
                use std::io::Write as _;
                let _ = writeln!(w, "game\tply\tocc_black\tocc_white\tturn\tscore\tnodes\tdepth\treason\tdecision\tbest_code");
                Some(std::sync::Mutex::new(w))
            }
            Err(e) => {
                eprintln!("gen: cannot create --label-dump {p}: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let stopped = std::sync::atomic::AtomicBool::new(false);
    // LAWS A12 (D927): one idiot-proof generator. STANDARD (default): the engine is the current main (behavioural check
    // below) with its own net / policy / SmallNet, TT 2^22, >= 5,000 nodes per move; the weakening flags are refused.
    // EXPERIMENT (D931): only with --experiment NAME; overrides allowed; outputs AND the DAG must be under experiments/.
    let exp = crate::genguard::experiment(args);
    crate::genguard::announce("gen", &exp);
    if exp.is_none() {
        if let Err(e) = crate::genguard::refuse_weakening_flags("gen", args, &["--network", "--policy", "--tt-bits", "--time-ms"]) {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    let games = crate::flag_u64(args, "--games").unwrap_or(500) as u32;
    // WHY armD IS THE DEFAULT (DO NOT SIMPLIFY — see crate::armlabel WHY header + D1827):
    // fixed 5k-node labels bake the D1948 late-game compression blind spot into training
    // and cost ~5x the compute (armD mean ~2,638 nodes/label, 48.9% R1_quiet at depth 2).
    // --unsafe-fixed-nodes N explicitly opts OUT (legacy path, never for training data).
    let unsafe_fixed = crate::flag_u64(args, "--unsafe-fixed-nodes");
    let explicit_nodes = crate::flag_u64(args, "--nodes");
    let use_armd = unsafe_fixed.is_none() && explicit_nodes.is_none();
    let nodes = unsafe_fixed.or(explicit_nodes).unwrap_or_else(|| crate::genguard::standard().nodes);
    // DXXXX: unlabeled opening plies (book-induced duplicates carry no learning signal;
    // verified by the 60 s throughput test before changing the default of 4).
    let label_from_ply = crate::flag_u64(args, "--label-from-ply").unwrap_or(4) as u32;
    if fixed_budget_needs_experiment(unsafe_fixed, explicit_nodes, &exp) {
        eprintln!("gen: --unsafe-fixed-nodes / --nodes select the legacy fixed-budget labeler, which is EXPERIMENT-ONLY (pass --experiment NAME); the standard path always uses armD");
        return ExitCode::FAILURE;
    }
    if use_armd {
        eprintln!("gen: {}", crate::armlabel::WHY_ARMD);
        // NOTE (D2086): the D2078 fut-off switch lives AFTER the identity block
        // below — the main-engine identity check compares at bundled defaults.
    } else if explicit_nodes.is_some() {
        eprintln!("gen: WARNING: explicit --nodes selects the legacy fixed-budget labeler (deprecated); default is armD greedy-regret — silence this with --unsafe-fixed-nodes N");
    } else {
        eprintln!("gen: WARNING: --unsafe-fixed-nodes legacy fixed-budget labeling ENABLED (not D24; do not use for training data)");
    }
    if exp.is_none() {
        if let Err(e) = crate::genguard::check_nodes("gen", nodes) {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    let dag_path = crate::flag_str(args, "--seq-dag").unwrap_or_else(|| match &exp {
        None => "data/dag/seq_dag.db".into(),
        Some(_) => format!("{}/seq_dag.db", std::path::Path::new(&out).parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| ".".into())),
    });
    for p in [&out, &dag_path] {
        if let Err(e) = crate::genguard::check_output("gen", &exp, p) {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    if let (Some(_), Some(pol)) = (&exp, crate::flag_str(args, "--policy")) {
        titanium::policy::configure(&pol);
    }
    // D1041: on a Docker box (no main checkout) the identity is proven against the PC's recorded main behaviour
    let fingerprint = crate::flag_str(args, "--main-fingerprint");
    let identity = match &fingerprint {
        Some(f) => crate::genguard::check_fingerprint("gen", f),
        None => crate::genguard::require_main_engine("gen"),
    };
    // D1041 shard: --shard K/N plays only the 2-ply openings whose sequence hash % N == K (several machines, one DAG
    // each, no duplicated work); the label of every ply is still the engine's unrestricted best move and score.
    let shard: Option<(u64, u64)> = match crate::flag_str(args, "--shard") {
        None => None,
        Some(s) => match s.split_once('/').and_then(|(k, n)| Some((k.parse::<u64>().ok()?, n.parse::<u64>().ok()?))) {
            Some((k, n)) if n >= 2 && k < n => Some((k, n)),
            _ => {
                eprintln!("gen: --shard must be K/N with 0 <= K < N, N >= 2 (got {s})");
                return ExitCode::FAILURE;
            }
        },
    };
    let engine_id = match (identity, &exp) {
        (Ok(id), _) => {
            eprintln!("gen: engine = current main {} (identity check: {} positions, {} nodes equal to the main exe)", id.main_commit, id.positions, id.nodes);
            Some(id)
        }
        (Err(e), None) if fingerprint.is_some() => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
        (Err(e), None) => {
            if let Err(e2) = crate::genguard::rebuild_and_rerun("gen", &e) {
                eprintln!("{e}
{e2}");
            }
            return ExitCode::FAILURE;
        }
        (Err(e), Some(_)) => {
            eprintln!("gen: EXPERIMENT engine differs from main (allowed in an experiment): {e}");
            None
        }
    };
    // D2078 (+GLM D2086: the identity check above MUST run at bundled defaults —
    // it compares in-process node counts against a main serve child with futility
    // ON; flipping the switch earlier makes every check fail into rebuild_and_rerun).
    // From here on, moves AND armD labels share SmallNet-prune-free search.
    if use_armd {
        titanium::search::set_smallnet_child_prune(false);
    }
    assert!(
        !use_armd || !titanium::search::smallnet_child_prune_enabled(),
        "ti gen armD requires smallnet_child_prune OFF (SmallNet ON poisons training labels)"
    );
    if use_armd {
        eprintln!("search_config: smallnet_child_prune=OFF (full BigNet child eval; LMR/NMP active)");
    }
    let node_limit = Some(nodes);
    let default_threads = std::thread::available_parallelism().map_or(1, |n| n.get()).saturating_sub(2).clamp(1, 6) as u64;
    let threads = crate::flag_u64(args, "--threads").unwrap_or(default_threads).max(1) as usize;
    let book0 = crate::flag_u64(args, "--book0").unwrap_or(0) as usize;
    let tt_bits = match &exp {
        Some(_) => crate::flag_u64(args, "--tt-bits").map_or(crate::genguard::standard().tt_bits, |v| v as usize),
        None => crate::genguard::standard().tt_bits,
    };
    let src = crate::flag_str(args, "--src").unwrap_or_else(|| {
        std::path::Path::new(&out).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| out.clone())
    });

    let owned_net: Option<Nnue> = match (&exp, crate::flag_str(args, "--network")) {
        (Some(_), Some(p)) if p != "bundled" => match Nnue::load(&p) {
            Ok(n) => Some(n),
            Err(e) => {
                eprintln!("gen: cannot load network {p}: {e}");
                return ExitCode::FAILURE;
            }
        },
        _ => None,
    };
    let net: Option<&Nnue> = Some(owned_net.as_ref().unwrap_or_else(|| Nnue::bundled_static()));
    // armD labels always use the bundled main net (same as move selection); --network is an experiment-only override.
    let nn: &Nnue = net.expect("ti gen requires a net");

    let book: Option<Vec<String>> = match crate::flag_str(args, "--book") {
        Some(p) => match std::fs::read_to_string(&p) {
            Ok(t) => Some(t.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect()),
            Err(e) => {
                eprintln!("gen: cannot read book {p}: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let book = book.filter(|l| !l.is_empty());

    if let Some(parent) = std::path::Path::new(&dag_path).parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(parent);
    }
    let dag = match SeqDag::open(&dag_path) {
        Ok(d) => {
            eprintln!("gen: sequence DAG {dag_path} (read + write-back)");
            d
        }
        Err(e) => {
            eprintln!("gen: {e}");
            return ExitCode::FAILURE;
        }
    };
    // Moves chosen by games that are still being played (their game reaches the DAG only when it ends). Without this
    // the games running on the other threads are invisible and 6 threads replay the same line (measured D779).
    let fly: Mutex<Fly> = Mutex::new(HashMap::new());

    // --out is the file STEM (a trailing .tgam / .jsonl is stripped): STEM.tgam + STEM.tbst, binary only (D806)
    let stem = out.trim_end_matches(".jsonl").trim_end_matches(".tgam").to_string();
    for ext in ["tgam", "tbst", "engine.json"] {
        if std::path::Path::new(&format!("{stem}.{ext}")).exists() {
            eprintln!("gen: {stem}.{ext} already exists; refusing to overwrite (pick a new --out)");
            return ExitCode::FAILURE;
        }
    }
    let mut id = match &engine_id {
        Some(e) => e.json(),
        None => serde_json::json!({ "identity_check": "FAILED: the engine is NOT the current main (experiment)" }),
    };
    id["mode"] = serde_json::json!(match &exp { Some(n) => format!("EXPERIMENTAL: {n}"), None => "STANDARD (LAWS A12)".to_string() });
    id["tt_bits"] = serde_json::json!(tt_bits);
    id["network"] = serde_json::json!(crate::flag_str(args, "--network").filter(|_| exp.is_some()).unwrap_or_else(|| "bundled".into()));
    id["nodes_per_move"] = serde_json::json!(nodes);
    id["label_policy"] = serde_json::json!(if use_armd { format!("{} (D24 default)", crate::armlabel::POLICY_ID) } else { "fixed-nodes legacy (explicit opt-in; NOT D24)".to_string() });
    id["label_budget"] = serde_json::json!(if use_armd { "armD R1-R4 dynamic, 40k node fuse, depth cap min(10,empties+2)".to_string() } else { format!("fixed {nodes} nodes") });
    id["shard"] = serde_json::json!(shard.map(|(k, n)| format!("{k}/{n} (2-ply openings by sequence hash, D1041)")));
    id["started"] = serde_json::json!(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
    if let Err(e) = std::fs::write(format!("{stem}.engine.json"), serde_json::to_string_pretty(&id).unwrap_or_default()) {
        eprintln!("gen: cannot write {stem}.engine.json: {e}");
        return ExitCode::FAILURE;
    }
    let w = match BinOut::create(&stem) {
        Ok(f) => Mutex::new(f),
        Err(e) => {
            eprintln!("gen: cannot create {stem}.tgam/.tbst: {e}");
            return ExitCode::FAILURE;
        }
    };
    // DAG game index = run start (unix seconds) * 100000 + attempt number: unique per run (D783).
    let idx_base: i64 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64) * 100_000;
    let next = AtomicU32::new(0);
    let done = AtomicU32::new(0);
    let cnt = Counters::default();
    let err: Mutex<Option<String>> = Mutex::new(None);
    let t0 = std::time::Instant::now();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let run = || -> Result<(), String> {
                    let conn = dag.connect()?;
                    // moves (codes) already played after this sequence: the DAG + games in flight
                    // code -> number of games that played it (DAG + in flight)
                    let played_from = |h: u64| -> Result<HashMap<u16, i64>, String> {
                        let mut out: HashMap<u16, i64> = conn.children(h)?.into_iter().collect();
                        if let Some(m) = fly.lock().unwrap().get(&h) {
                            for (c, k) in m {
                                *out.entry(*c).or_insert(0) += *k as i64;
                            }
                        }
                        Ok(out)
                    };
                    loop {
                        let game = next.fetch_add(1, Ordering::Relaxed);
                        if game >= games || err.lock().unwrap().is_some() {
                            return Ok(());
                        }
                        // D1174: STOP file -> start no new game (games in flight on other threads finish and are written)
                        if stopped.load(Ordering::Relaxed) || std::path::Path::new(&stop_file).exists() || crate::stopctl::stop_all_path().exists() {
                            stopped.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                        let idx = book.as_ref().map_or(0, |l| (book0 + game as usize) % l.len());
                        let start = match book.as_ref() {
                            Some(l) => Board::from_str(&l[idx]).ok_or_else(|| format!("bad book line: {}", l[idx]))?,
                            None => Board::start(),
                        };
                        let mut b = start;
                        let mut h = seq_root(&start);
                        let mut searcher = Searcher::with_tt_bits_unconfigured(tt_bits);
                        searcher.set_nnue(net);
                        // D24: dedicated label searcher (own TT, reset per position inside
                        // label_position for bit-identical labels regardless of game history).
                        let mut label_searcher = Searcher::with_tt_bits_unconfigured(tt_bits);
                        label_searcher.set_nnue(net);
                        let mut plies_bin: Vec<(u16, i16)> = Vec::new();
                        let mut best_bin: Vec<(u16, i16)> = Vec::new();
                        let mut played: Vec<Move> = Vec::new();
                        let mut reserved: Vec<(u64, u16)> = Vec::new();
                        let mut ply = 0u32;
                        // R0 tail mode (counsel D3): two consecutive labeled R0 plies with the
                        // same absolute leader switch the rest of the game to unlabeled warm
                        // fast playout; trigger_leader audits the decision at game end.
                        let mut tail = false;
                        let mut prev_r0: Option<(i8, u8)> = None;
                        let mut trigger_leader: Option<u8> = None;
                        let mut ml = MoveList::new();
                        while !b.bz_over() && ply < 400 && b.has_moves(b.turn) {
                            let limits = SearchLimits {
                                time: None,
                                max_nodes: node_limit,
                                max_depth: 30,
                            };
                            // THE ONE RULE: the engine's best root move that has not been played after this sequence.
                            // At most two searches per ply: (1) the engine's own first choice (also the label of this
                            // position); only when that move was already played here, (2) one search that leaves
                            // out every move already played here at once.
                            let t_dag = std::time::Instant::now();
                            let mut played_here = played_from(h)?;
                            cnt.dag_ns.fetch_add(t_dag.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            if let (Some((k, n)), 1) = (shard, ply) {
                                // ply 1 (second move): moves whose 2-ply sequence belongs to another shard count as
                                // played many times, so the novelty rule never picks them while an own-shard move exists
                                b.legal_moves_dedup_into(&mut ml);
                                for m in ml.iter() {
                                    let c = seq_code(&b, m);
                                    let x = seq_child(h, c);
                                    if (x ^ (x >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) % n != k {
                                        let e = played_here.entry(c).or_insert(0);
                                        *e = (*e).max(1 << 40);
                                    }
                                }
                            }
                            // First choice: the armD label's own move on labeled plies (a single cold run
                            // doubles as move source + label; counsel D1/D2). Unlabeled plies (book skip,
                            // R0 tail) and legacy mode keep the fixed-budget search exactly as before.
                            let unlabeled = tail || (use_armd && ply < label_from_ply);
                            let mut lab_best: Option<Move> = None;
                            let mut lab_ts: i16 = crate::gamedata::NO_SCORE;
                            let mut lab_reason: &'static str = "";
                            let mut lab_score: i32 = 0;
                            let first: titanium::search::SearchResult;
                            if use_armd && !unlabeled {
                                let lab = crate::armlabel::label_position(&mut label_searcher, nn, b.occ[0], b.occ[1], b.turn);
                                cnt.armd_labels.fetch_add(1, Ordering::Relaxed);
                                cnt.armd_nodes.fetch_add(lab.nodes, Ordering::Relaxed);
                                *cnt.armd_reasons.lock().unwrap().entry(lab.reason).or_insert(0) += 1;
                                if lab.reason.starts_with("fuse") || lab.reason == "R4_depthcap" {
                                    cnt.armd_fuse.fetch_add(1, Ordering::Relaxed);
                                }
                                let use_s = match lab.use_ {
                                    crate::armlabel::LabelUse::Keep => "keep",
                                    crate::armlabel::LabelUse::ProvenMate => { cnt.armd_skipped.fetch_add(1, Ordering::Relaxed); "mate:proven" }
                                    crate::armlabel::LabelUse::DropPoison => { cnt.armd_poison.fetch_add(1, Ordering::Relaxed); "drop:poison" }
                                    crate::armlabel::LabelUse::SkipTooEasy => { cnt.armd_skipped.fetch_add(1, Ordering::Relaxed); "skip:too-easy" }
                                };
                                if let Some(w) = &label_dump {
                                    // D24 canary join key: absolute position + full label. best_code is
                                    // lab.best's move code (0 when None) — identical to ltc's code column.
                                    let best_code = lab.best.map(titanium::ttcodec::move_code).unwrap_or(0);
                                    let _ = writeln!(w.lock().unwrap(), "{game}\t{ply}\t{:016x}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{best_code}", b.occ[0], b.occ[1], b.turn, lab.score, lab.nodes, lab.depth, lab.reason, use_s);
                                }
                                lab_best = lab.best;
                                lab_ts = match lab.use_ {
                                    crate::armlabel::LabelUse::Keep => titanium::ttcodec::enc_score(lab.score),
                                    _ => crate::gamedata::NO_SCORE,
                                };
                                lab_reason = lab.reason;
                                lab_score = lab.score;
                                // R0 tail trigger (counsel D3): two consecutive labeled R0 plies with
                                // the same absolute leader; movers alternate, so equal leader = opposite signs.
                                match r0_tail_update(&mut prev_r0, lab.reason, lab.score, b.turn) {
                                    Some(leader) => {
                                        if !tail {
                                            tail = true;
                                            trigger_leader = Some(leader);
                                            cnt.tail_games.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                    None => {}
                                }
                                match lab.best {
                                    Some(m0) => {
                                        first = titanium::search::SearchResult {
                                            best: Some(m0),
                                            score: lab.score,
                                            depth: lab.depth,
                                            nodes: lab.nodes,
                                            ..Default::default()
                                        };
                                    }
                                    None => {
                                        // fuse_no_depth (no iterations ran): fall back to the fixed search for the move
                                        let f = searcher.search_bz(&b, &limits);
                                        cnt.searches.fetch_add(1, Ordering::Relaxed);
                                        let Some(m0) = f.best else { break };
                                        first = f;
                                    }
                                }
                            } else {
                                let f = searcher.search_bz(&b, &limits);
                                cnt.searches.fetch_add(1, Ordering::Relaxed);
                                let Some(m0) = f.best else { break };
                                first = f;
                            }
                            let Some(m0) = first.best else { break };
                            let top: Option<(Move, i16)> = Some((m0, safe_gen_score(&first)));
                            cnt.plies.fetch_add(1, Ordering::Relaxed);
                            let (mv, r) = if !played_here.contains_key(&seq_code(&b, m0)) {
                                cnt.best_new.fetch_add(1, Ordering::Relaxed);
                                (m0, first)
                            } else {
                                b.legal_moves_dedup_into(&mut ml);
                                let banned: Vec<Move> = ml.iter().filter(|m| played_here.contains_key(&seq_code(&b, *m))).collect();
                                if banned.len() >= ml.len() {
                                    // every legal move continues a recorded sequence (user D804): play the engine's best move
                                    // among the LEAST-played ones; each step raises that move's count, so repeated descent
                                    // always reaches a branch the DAG does not cover
                                    cnt.all_seen.fetch_add(1, Ordering::Relaxed);
                                    let nof = |m: &Move| played_here.get(&seq_code(&b, *m)).copied().unwrap_or(0);
                                    let least = ml.iter().map(|m| nof(&m)).min().unwrap_or(0);
                                    if nof(&m0) == least {
                                        (m0, first)
                                    } else {
                                        let skip: Vec<Move> = ml.iter().filter(|m| nof(m) > least).collect();
                                        let second = searcher.search_bz_excluding(&b, &limits, &skip);
                                        cnt.searches.fetch_add(1, Ordering::Relaxed);
                                        match second.best {
                                            Some(m) if nof(&m) == least => {
                                                cnt.least_sw.fetch_add(1, Ordering::Relaxed);
                                                (m, second)
                                            }
                                            other => {
                                                if other.is_some() {
                                                    cnt.ban_miss.fetch_add(1, Ordering::Relaxed);
                                                }
                                                (m0, first)
                                            }
                                        }
                                    }
                                } else {
                                    let second = searcher.search_bz_excluding(&b, &limits, &banned);
                                    cnt.searches.fetch_add(1, Ordering::Relaxed);
                                    match second.best {
                                        Some(m) if !played_here.contains_key(&seq_code(&b, m)) => {
                                            cnt.switched.fetch_add(1, Ordering::Relaxed);
                                            (m, second)
                                        }
                                        other => {
                                            // unplayed moves exist but the engine returned a played one: the ban did not
                                            // take (counted, must stay 0); the first choice is played
                                            if other.is_some() {
                                                cnt.ban_miss.fetch_add(1, Ordering::Relaxed);
                                            }
                                            cnt.all_seen.fetch_add(1, Ordering::Relaxed);
                                            (m0, first)
                                        }
                                    }
                                }
                            };
                            // reserve the chosen move so games running on other threads see it at once
                            let code = seq_code(&b, mv);
                            *fly.lock().unwrap().entry(h).or_default().entry(code).or_insert(0) += 1;
                            reserved.push((h, code));
                            h = seq_child(h, code);
                            // best-move label: armD's own best on labeled plies (computed above, same cold run
                            // as the first choice); (0, NO_SCORE) filler on unlabeled plies so best_bin stays
                            // aligned with plies_bin; legacy fixed-budget best exactly as before.
                            let (tm, ts): (u16, i16) = if use_armd && !unlabeled {
                                (titanium::ttcodec::move_code(lab_best.unwrap_or(mv)), lab_ts)
                            } else if use_armd {
                                // Unlabeled ply (opening skip / R0 tail fast playout): filler keeps
                                // best_bin aligned with plies_bin; games-tdat drops filler plies.
                                cnt.unlabeled_plies.fetch_add(1, Ordering::Relaxed);
                                (0u16, crate::gamedata::NO_SCORE)
                            } else {
                                let (m, s) = top.unwrap_or_else(|| (mv, safe_gen_score(&r)));
                                (titanium::ttcodec::move_code(m), s)
                            };
                            best_bin.push((tm, ts));
                            plies_bin.push((titanium::ttcodec::move_code(mv) | ((r.depth as u16).min(63) << 10), safe_gen_score(&r)));
                            played.push(mv);
                            b = b.make(mv);
                            ply += 1;
                        }
                        let (bx, bo) = b.bz_counts();
                        let res = if bx > bo { 2u8 } else if bx < bo { 0u8 } else { 1u8 };
                        // R0-tail audit: the leader at the trigger must win; a flip means the
                        // trigger fired on a position that was not actually decided (tighten it).
                        if let Some(leader) = trigger_leader {
                            let (cb, cw) = (b.occ[0].count_ones(), b.occ[1].count_ones());
                            if cb != cw && (if cb > cw { 0u8 } else { 1u8 }) != leader {
                                cnt.tail_flip.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        // the game goes into the sequence DAG first; its game id is written to the file with it
                        let t_w = std::time::Instant::now();
                        let stored = conn.record(&src, idx_base + game as i64, start, &played, res, true)?;
                        cnt.dag_ns.fetch_add(t_w.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        match stored {
                            Some((gid, r)) => {
                                cnt.dag_written.fetch_add(1, Ordering::Relaxed);
                                cnt.dag_retries.fetch_add(r as u64, Ordering::Relaxed);
                                let pg = crate::gamedata::PackedGame {
                                    occ: start.occ,
                                    blockers: start.blockers,
                                    turn: start.turn,
                                    cand_seat: 2, // self-play: no gate candidate (D930; 0 before)
                                    forfeit: false,
                                    final_cnt: [bx.min(254) as u8, bo.min(254) as u8],
                                    result: res,
                                    src: 0,
                                    book: idx as u32,
                                    pair: game,
                                    plies: std::mem::take(&mut plies_bin),
                                };
                                w.lock().unwrap().append(&pg, gid as u32, &best_bin).map_err(|e| format!("write {stem}.tgam/.tbst: {e}"))?;
                            }
                            None => {
                                cnt.dup_games.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        // the game is in the DAG now: drop its in-flight reservations
                        {
                            let mut f = fly.lock().unwrap();
                            for (hk, c) in reserved.drain(..) {
                                if let Some(m) = f.get_mut(&hk) {
                                    if let Some(n) = m.get_mut(&c) {
                                        *n -= 1;
                                        if *n == 0 {
                                            m.remove(&c);
                                        }
                                    }
                                    if m.is_empty() {
                                        f.remove(&hk);
                                    }
                                }
                            }
                        }
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if d % 50 == 0 {
                            let el = t0.elapsed().as_secs_f64();
                            eprintln!(
                                "gen: {d} games ({el:.0}s elapsed), {} duplicates, {:.2} searches/ply, DAG share of thread time {:.1}%",
                                cnt.dup_games.load(Ordering::Relaxed),
                                cnt.searches.load(Ordering::Relaxed) as f64 / cnt.plies.load(Ordering::Relaxed).max(1) as f64,
                                100.0 * cnt.dag_ns.load(Ordering::Relaxed) as f64 / 1e9 / (el * threads as f64).max(1e-9)
                            );
                        }
                    }
                };
                if let Err(e) = run() {
                    *err.lock().unwrap() = Some(e);
                }
            });
        }
    });
    if let Some(e) = err.lock().unwrap().take() {
        eprintln!("gen: FAILED: {e}");
        return ExitCode::FAILURE;
    }
    let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
    eprintln!(
        "gen: {} plies: best move not played yet {}, a lower ranked never played move taken {}, every move already played (least-played best taken: {} of them) {}",
        g(&cnt.plies),
        g(&cnt.best_new),
        g(&cnt.switched),
        g(&cnt.least_sw),
        g(&cnt.all_seen)
    );
    eprintln!("gen: {} searches ({:.2} per ply), ban misses {}", g(&cnt.searches), g(&cnt.searches) as f64 / g(&cnt.plies).max(1) as f64, g(&cnt.ban_miss));
    eprintln!("gen: sequence DAG write-back: {} games stored, {} repeated sequences (already in the DAG: W/D/L counts updated, not written to the file again), {} conflict retries", g(&cnt.dag_written), g(&cnt.dup_games), g(&cnt.dag_retries));
    if stopped.load(Ordering::Relaxed) {
        eprintln!("gen: STOPPED CLEANLY by {stop_file}: no new games started, every game in flight finished and written");
    }
    eprintln!("gen: done {} games -> {stem}.tgam + {stem}.tbst in {:.0}s on {threads} thread(s)", done.load(Ordering::Relaxed), t0.elapsed().as_secs_f64());
    if use_armd {
        let n = g(&cnt.armd_labels).max(1);
        let mut reasons: Vec<(String, u64)> = cnt.armd_reasons.lock().unwrap().iter().map(|(k, v)| (k.to_string(), *v)).collect();
        reasons.sort_by(|a, b| b.1.cmp(&a.1));
        let rs: Vec<String> = reasons.iter().map(|(k, v)| format!("{k}={v}")).collect();
        eprintln!("gen: armD labels {} (mean {:.0} nodes/ply, poison-dropped {}, too-easy-skipped {}) | reasons: {}", n, g(&cnt.armd_nodes) as f64 / n as f64, g(&cnt.armd_poison), g(&cnt.armd_skipped), rs.join(" "));
        eprintln!("gen: unlabeled plies {} (opening skip + R0 tail); tail games {}, tail flips {}", g(&cnt.unlabeled_plies), g(&cnt.tail_games), g(&cnt.tail_flip));
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod gen_mate_guard_tests {
    use super::*;
    use titanium::ttcodec::{dec_score, enc_score};

    fn snap(depth: u8, score: i32) -> IterSnap {
        IterSnap { depth, score, ..IterSnap::default() }
    }

    #[test]
    fn normal_cp_on_node_cap_is_kept() {
        let r = SearchResult {
            score: 245,
            depth: 8,
            stopped_by: Some(StopReason::Nodes),
            iters: vec![snap(7, 210), snap(8, 245)],
            ..SearchResult::default()
        };
        assert_eq!(safe_gen_score(&r), enc_score(245));
        assert_eq!(dec_score(safe_gen_score(&r)), 245);
    }

    #[test]
    fn completed_mate_is_kept() {
        let r = SearchResult {
            score: MATE - 3,
            depth: 3,
            stopped_by: Some(StopReason::Completed),
            iters: vec![snap(3, MATE - 3)],
            ..SearchResult::default()
        };
        assert_eq!(safe_gen_score(&r), enc_score(MATE - 3));
        let r_none = SearchResult { score: -(MATE - 2), stopped_by: None, ..SearchResult::default() };
        assert_eq!(safe_gen_score(&r_none), enc_score(-(MATE - 2)));
    }

    #[test]
    fn partial_mate_falls_back_to_prior_completed_cp() {
        let r = SearchResult {
            score: -(MATE - 12),
            depth: 26,
            stopped_by: Some(StopReason::Nodes),
            iters: vec![snap(20, -1850), snap(26, -(MATE - 12))],
            ..SearchResult::default()
        };
        assert_eq!(safe_gen_score(&r), enc_score(-1850));
        assert_eq!(dec_score(safe_gen_score(&r)), -1850);
    }

    #[test]
    fn partial_mate_without_safe_prior_returns_no_score() {
        let r = SearchResult {
            score: -(MATE - 12),
            depth: 6,
            stopped_by: Some(StopReason::Nodes),
            iters: vec![snap(5, -(MATE - 14)), snap(6, -(MATE - 12))],
            ..SearchResult::default()
        };
        assert_eq!(safe_gen_score(&r), crate::gamedata::NO_SCORE);
        let single = SearchResult {
            score: MATE - 10,
            depth: 4,
            stopped_by: Some(StopReason::Time),
            iters: vec![snap(4, MATE - 10)],
            ..SearchResult::default()
        };
        assert_eq!(safe_gen_score(&single), crate::gamedata::NO_SCORE);
    }

    #[test]
    fn prior_completed_horizon_proven_mate_is_kept() {
        let r = SearchResult {
            score: -(MATE - 3),
            depth: 8,
            stopped_by: Some(StopReason::Nodes),
            iters: vec![snap(4, -(MATE - 3)), snap(8, -(MATE - 3))],
            ..SearchResult::default()
        };
        assert_eq!(safe_gen_score(&r), enc_score(-(MATE - 3)));
    }
}

#[cfg(test)]
mod fixed_budget_gating_tests {
    use super::fixed_budget_needs_experiment;
    #[test]
    fn unsafe_fixed_and_nodes_need_experiment() {
        assert!(fixed_budget_needs_experiment(Some(5000), None, &None));
        assert!(fixed_budget_needs_experiment(None, Some(5000), &None));
        assert!(fixed_budget_needs_experiment(Some(5000), Some(5000), &None));
    }
    #[test]
    fn experiment_unlocks_and_armd_needs_nothing() {
        assert!(!fixed_budget_needs_experiment(Some(5000), None, &Some("x".into())));
        assert!(!fixed_budget_needs_experiment(None, Some(5000), &Some("x".into())));
        assert!(!fixed_budget_needs_experiment(None, None, &None));
    }
    #[test]
    fn r0_tail_needs_two_consecutive_same_leader() {
        use super::r0_tail_update;
        let mut st = None;
        // first R0: no trigger yet
        assert_eq!(r0_tail_update(&mut st, "R0_saturated", 800, 0), None);
        // non-R0 resets the streak
        assert_eq!(r0_tail_update(&mut st, "R3_accel", 750, 1), None);
        // mover 1 R0 winning (+750): first of a streak
        assert_eq!(r0_tail_update(&mut st, "R0_saturated", 750, 1), None);
        // mover 0 R0 losing (-800): same absolute leader (1) two in a row
        assert_eq!(r0_tail_update(&mut st, "R0_saturated", -800, 0), Some(1));
        // streak continues while R0 holds (no re-trigger needed; tail is already on)
        assert_eq!(r0_tail_update(&mut st, "R0_saturated", -810, 0), None);
    }
    #[test]
    fn r0_tail_ignores_zero_and_flips() {
        use super::r0_tail_update;
        let mut st = None;
        assert_eq!(r0_tail_update(&mut st, "R0_saturated", 800, 0), None);
        // zero score: no leader, no trigger (but streak state updates)
        assert_eq!(r0_tail_update(&mut st, "R0_saturated", 0, 1), None);
        assert_eq!(r0_tail_update(&mut st, "R0_saturated", -800, 0), None);
    }
}
