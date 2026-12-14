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

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;


use titanium::nnue::Nnue;
use titanium::search::{SearchResult, StopReason, MATE};
use titanium::{Board, Move, MoveList, SearchLimits, Searcher};

const MATE_BOUND: i32 = MATE - 2000;

/// D2299: serializes the global ECACHE_BITS flip during label-searcher construction so the
/// 6 gen threads never leak the 2^15 ecache into a play searcher (see the construction site).
pub(crate) static ECACHE_LOCK: Mutex<()> = Mutex::new(());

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
    /// certified ProvenMate rows saved to `<stem>.tiproof.tdat`
    armd_proven_saved: AtomicU64,
    /// armD label nodes spent in total (canary: compare vs ~2,638/row reference)
    armd_nodes: AtomicU64,
    /// unlabeled plies (opening book skip + R0 tail fast playout): best_bin filler
    unlabeled_plies: AtomicU64,
    /// games that entered R0 tail mode
    tail_games: AtomicU64,
    /// tail games whose real result contradicts the leader at the trigger
    tail_flip: AtomicU64,
    /// stateless-walk games that kept their opening (past the d2 reroll gate)
    walk_games: AtomicU64,
    /// discarded walk openings (terminal or |d2| > 250 cp at ply k)
    walk_rerolls: AtomicU64,
    /// root-Q policy frames written cleanly to `<stem>.rootq.bin`
    rootq_frames: AtomicU64,
    /// root-Q policy frames dropped due to `LabelUse::DropPoison`
    rootq_poison: AtomicU64,
    /// reason histogram for the canary report
    armd_reasons: Mutex<HashMap<&'static str, u64>>,
}

/// D2162: thread/game-seeded xorshift64 for the stateless opening walk (no shared state).
pub(crate) fn xorshift64(x: &mut u64) -> u64 {
    let mut v = *x;
    v ^= v << 13;
    v ^= v >> 7;
    v ^= v << 17;
    *x = v;
    v
}

/// D2162: walk length, uniform in 6..=8.
pub(crate) fn walk_k(rng: &mut u64) -> u32 {
    6 + (xorshift64(rng) % 3) as u32
}

/// D2162: one walk ply: 50/50 clone-vs-jump class when both exist, then uniform in class
/// (reservoir sampling, no allocation).
pub(crate) fn walk_pick(ml: &MoveList, rng: &mut u64) -> Option<Move> {
    let mut clones = 0u32;
    let mut jumps = 0u32;
    for m in ml.iter() {
        if m.is_clone() {
            clones += 1;
        } else {
            jumps += 1;
        }
    }
    if clones + jumps == 0 {
        return None;
    }
    let want_clone = if clones > 0 && jumps > 0 { xorshift64(rng) % 2 == 0 } else { clones > 0 };
    let mut n = 0u32;
    let mut pick = None;
    for m in ml.iter() {
        if m.is_clone() == want_clone {
            n += 1;
            if xorshift64(rng) % n as u64 == 0 {
                pick = Some(m);
            }
        }
    }
    pick
}

/// Sharded D4-canonical seen-set so walk/early opening plies get cold `armD` labeled
/// AT MOST ONCE per distinct D4 position across a run (zero repeated `startpos` / ply-1 work).
pub(crate) struct SeenOpenings {
    shards: Vec<Mutex<HashSet<u64>>>,
    per_shard_cap: usize,
}

impl SeenOpenings {
    pub(crate) fn new(n_shards: usize, total_cap: usize) -> Self {
        let n = n_shards.max(1);
        Self {
            shards: (0..n).map(|_| Mutex::new(HashSet::new())).collect(),
            per_shard_cap: (total_cap / n).max(1),
        }
    }

    pub(crate) fn claim(&self, key: u64) -> bool {
        let idx = ((key ^ (key >> 32)) as usize) % self.shards.len();
        let mut guard = self.shards[idx].lock().unwrap();
        if guard.contains(&key) || guard.len() >= self.per_shard_cap {
            return false;
        }
        guard.insert(key)
    }
}

pub(crate) fn default_gen_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64);
    let pid = std::process::id() as u64;
    crate::dag::splitmix(nanos ^ pid.rotate_left(32) ^ 0x243F_6A88_85A3_08D3)
}

/// Build a certified 48B `.tdat` record for a solver-proven mate position (`LabelUse::ProvenMate`).
/// `occ0`/`occ1` stay absolute `(black, white)` with `stm = b.turn` to match `games-tdat` and `mapper::board_of`.
pub(crate) fn proven_mate_rec(b: &Board, score: i32) -> crate::data::Rec {
    crate::data::Rec {
        occ0: b.occ[0],
        occ1: b.occ[1],
        outcome: if score > 0 { 1.0 } else { 0.0 },
        cp: score as f32,
        wsum: 1.0,
        p3: 0.0,
        cp5k: score as f32,
        zx: 0,
        stm: b.turn,
        teacher_kind: 2,
        proof_kind: 6,
        relabel_src: 6,
        ti_clash: 0,
        best_mv: 0, played_mv: 0,
    }
}

struct ProofOut {
    path: String,
    w: Option<std::io::BufWriter<File>>,
}

impl ProofOut {
    fn new(path: String) -> Self {
        Self { path, w: None }
    }

    fn write_mate(&mut self, b: &Board, score: i32) -> std::io::Result<()> {
        if self.w.is_none() {
            self.w = Some(std::io::BufWriter::new(File::create(&self.path)?));
        }
        let rec = proven_mate_rec(b, score);
        self.w.as_mut().unwrap().write_all(&rec.to_bytes())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if let Some(w) = &mut self.w {
            w.flush()?;
        }
        Ok(())
    }
}

struct RootQOut {
    path: String,
    w: Option<std::io::BufWriter<File>>,
}

impl RootQOut {
    fn new(path: String) -> Self {
        Self { path, w: None }
    }

    fn write_frames(&mut self, frames: &[Vec<u8>]) -> std::io::Result<()> {
        if frames.is_empty() {
            return Ok(());
        }
        if self.w.is_none() {
            self.w = Some(std::io::BufWriter::with_capacity(1 << 20, File::create(&self.path)?));
        }
        let w = self.w.as_mut().unwrap();
        for f in frames {
            w.write_all(f)?;
        }
        w.flush()?;
        w.get_ref().sync_data()
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if let Some(w) = &mut self.w {
            w.flush()?;
            w.get_ref().sync_data()?;
        }
        Ok(())
    }
}

/// Run one cold `armD` label on `b` at `ply`, updating shared counters, optional `--label-dump`,
/// and optional `<stem>.tiproof.tdat`, returning `(lab, encoded_best_score_or_NO_SCORE)`.
fn run_armd_label(
    label_searcher: &mut Searcher,
    nn: &Nnue,
    b: &Board,
    ply: u32,
    game: u32,
    cnt: &Counters,
    label_dump: Option<&Mutex<std::io::BufWriter<std::fs::File>>>,
    proof_out: Option<&Mutex<ProofOut>>,
) -> (crate::armlabel::ArmDLabel, i16) {
    let lab = crate::armlabel::label_position_ply(label_searcher, nn, b.occ[0], b.occ[1], b.turn, ply);
    cnt.armd_labels.fetch_add(1, Ordering::Relaxed);
    cnt.armd_nodes.fetch_add(lab.nodes, Ordering::Relaxed);
    *cnt.armd_reasons.lock().unwrap().entry(lab.reason).or_insert(0) += 1;
    if lab.reason.starts_with("fuse") || lab.reason == "R4_depthcap" {
        cnt.armd_fuse.fetch_add(1, Ordering::Relaxed);
    }
    let use_s = match lab.use_ {
        crate::armlabel::LabelUse::Keep => "keep",
        crate::armlabel::LabelUse::ProvenMate => {
            cnt.armd_skipped.fetch_add(1, Ordering::Relaxed);
            if let Some(po) = proof_out {
                match po.lock().unwrap().write_mate(b, lab.score) {
                    Ok(()) => { cnt.armd_proven_saved.fetch_add(1, Ordering::Relaxed); }
                    Err(e) => eprintln!("gen: warning: failed to write tiproof: {e}"),
                }
            }
            "mate:proven"
        }
        crate::armlabel::LabelUse::DropPoison => { cnt.armd_poison.fetch_add(1, Ordering::Relaxed); "drop:poison" }
        crate::armlabel::LabelUse::SkipTooEasy => { cnt.armd_skipped.fetch_add(1, Ordering::Relaxed); "skip:too-easy" }
    };
    if let Some(w) = label_dump {
        // D24 canary join key: absolute position + full label. best_code is
        // lab.best's move code (0 when None) — identical to ltc's code column.
        let best_code = lab.best.map(titanium::ttcodec::move_code).unwrap_or(0);
        let _ = writeln!(w.lock().unwrap(), "{game}\t{ply}\t{:016x}\t{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{best_code}", b.occ[0], b.occ[1], b.turn, lab.score, lab.nodes, lab.depth, lab.reason, use_s);
    }
    let ts = match lab.use_ {
        crate::armlabel::LabelUse::Keep => titanium::ttcodec::enc_score(lab.score),
        _ => crate::gamedata::NO_SCORE,
    };
    (lab, ts)
}

/// D2162: OS-held exclusive per-STEM lock for the whole worker run (fs2: LockFileEx on
/// Windows, flock on Unix). Auto-releases on crash/kill; a second worker on the same
/// STEM fails immediately instead of interleaving writes. The file itself may linger;
/// only the held lock matters, never mere existence.
pub(crate) fn acquire_stem_lock(stem: &str) -> Result<std::fs::File, String> {
    use fs2::FileExt;
    let p = format!("{stem}.lock");
    let f = std::fs::OpenOptions::new().read(true).write(true).create(true).open(&p).map_err(|e| format!("gen: cannot open {p}: {e}"))?;
    f.try_lock_exclusive().map_err(|e| format!("gen: {stem} is locked by another running worker ({p}: {e}); refusing second instance"))?;
    Ok(f)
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
        eprintln!("usage: ti gen --out STEM [--games 500] [--unsafe-fixed-nodes N] [--threads auto] [--seq-dag DB] [--src NAME] [--book FILE] [--book0 N] [--seed N] [--no-opening-walk] [--cold-labels] [--cold-from-ply N (D2293: label plies >= N cold, warm before)] [--stop-file PATH (default: STOP in the --out folder)] [--pause-file PATH (default: PAUSE in the --out folder; content = resume timestamp, D2255)] [--label-dump FILE] [--label-from-ply N (default 4: skip armD labels on opening plies)]");
        eprintln!("  default labels: armD greedy-regret (D1827, shared with ti ltc); fixed-budget labels require explicit --unsafe-fixed-nodes N (never for training data)");
        return ExitCode::FAILURE;
    };
    // D1174: clean stop. Before each new game the threads look for this file; if it exists no new game starts.
    // D2255: timed pause (PAUSE file, `<stem dir>/PAUSE` by default) parks new games until its
    // timestamp; STOP always wins over PAUSE.
    let pause_file = crate::flag_str(args, "--pause-file").unwrap_or_else(|| {
        let dir = std::path::Path::new(&out).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
        dir.join("PAUSE").to_string_lossy().into_owned()
    });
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
    // D2255: set while a timed pause is active (games in flight finish and are written; no new game starts)
    let paused = std::sync::atomic::AtomicBool::new(false);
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
    // D2162 stateless opening walk (default): per-game seed stream, k uniform in 6..=8
    // unlabeled plies, 50/50 clone-vs-jump then uniform in class, reroll on terminal or
    // |depth-2 score| > 250 cp at ply k. Disjoint across boxes via unique --seed, zero
    // shared state. --no-opening-walk restores the legacy stateful DAG exclusion.
    let seed: u64 = crate::flag_u64(args, "--seed").unwrap_or_else(default_gen_seed);
    let walk = !crate::has_flag(args, "--no-opening-walk");
    // D2162b: --cold-labels is now a no-op (labeler is always cold by default per D2299).
    if crate::has_flag(args, "--cold-labels") {
        crate::armlabel::COLD_LABELS.store(true, Ordering::Relaxed);
    }
    // D2299: --cold-from-ply N (N>0) keeps plies < N warm (cheaper fallback for the canary);
    // default 0 = always cold. Wired so the ABBA canary can fall back without a rebuild.
    if let Some(v) = crate::flag_u64(args, "--cold-from-ply") {
        if use_armd && v > 0 {
            crate::armlabel::COLD_FROM_PLY.store(v as u32, Ordering::Relaxed);
            eprintln!("gen: warm plies < {}, cold plies >= {} (D2299 fallback)", v, v);
        }
    }
    if fixed_budget_needs_experiment(unsafe_fixed, explicit_nodes, &exp) {
        eprintln!("gen: --unsafe-fixed-nodes / --nodes select the legacy fixed-budget labeler, which is EXPERIMENT-ONLY (pass --experiment NAME); the standard path always uses armD");
        return ExitCode::FAILURE;
    }
    let explicit_rq = crate::flag_u64(args, "--rootq-every");
    if use_armd && exp.is_none() && explicit_rq == Some(0) {
        eprintln!("gen: --rootq-every 0 disables root-Q sidecar emission on the standard path (LAWS D24b); pass --experiment NAME");
        return ExitCode::FAILURE;
    }
    let rootq_every: u64 = explicit_rq.unwrap_or(if use_armd { 16 } else { 0 });
    if use_armd {
        // NOTE (D2086): the D2078 fut-off + D2391 hot-EvalCache init lives AFTER the
        // identity block below — the main-engine identity check compares at bundled defaults.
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
    // D2162: --shard inflates DAG novelty counts which walk mode never reads; refuse the
    // silent no-op (walk RNGs are disjoint per --seed, sharding is redundant).
    if walk && crate::flag_str(args, "--shard").is_some() {
        eprintln!("gen: --shard needs the stateful DAG exclusion it shards over; the stateless opening walk (default) is disjoint per --seed already. Pass --no-opening-walk to use --shard, or drop --shard.");
        return ExitCode::FAILURE;
    }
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
    // D2078 + D2180 + D2391: after identity check passes at bundled defaults, pin canonical armD labeling.
    if use_armd {
        if let Err(e) = crate::armlabel::init_label_process("gen") {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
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
    // D2162: OS-held exclusive per-STEM lock for the whole run (auto-releases on crash/kill;
    // a second worker on the same STEM fails immediately instead of interleaving writes).
    let _stem_lock = match acquire_stem_lock(&stem) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let label_tt_bits = crate::flag_u64(args, "--label-tt-bits").unwrap_or(17).clamp(10, 25) as usize;
    let cold_from_ply = crate::flag_u64(args, "--cold-from-ply").unwrap_or(0) as u32;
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
    if use_armd {
        id["label_tt_bits"] = serde_json::json!(label_tt_bits);
        id["label_ecache_bits"] = serde_json::json!(crate::armlabel::LABEL_ECACHE_BITS);
        id["rootq_every"] = serde_json::json!(rootq_every);
        id["cold_from_ply"] = serde_json::json!(cold_from_ply);
        id["fut_sn_on"] = serde_json::json!(titanium::search::fut_sn_on());
    }
    id["shard"] = serde_json::json!(shard.map(|(k, n)| format!("{k}/{n} (2-ply openings by sequence hash, D1041)")));
    id["seed"] = serde_json::json!(seed);
    id["opening_walk"] = serde_json::json!(if walk { "stateless 6..=8 plies, 50/50 clone/jump, d2<=250cp gate" } else { "off (--no-opening-walk): stateful DAG exclusion" });
    if use_armd {
        id["opening_labels"] = serde_json::json!("unseen D4 walk/early plies cold-armD labeled once per distinct D4 key");
    }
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
    let worker_id = AtomicU32::new(0);
    let cnt = Counters::default();
    let proof_out = use_armd.then(|| Mutex::new(ProofOut::new(format!("{stem}.tiproof.tdat"))));
    let rootq_out = (use_armd && rootq_every > 0).then(|| Mutex::new(RootQOut::new(format!("{stem}.rootq.bin"))));
    let seen_openings = SeenOpenings::new(64, 4_000_000);
    let err: Mutex<Option<String>> = Mutex::new(None);
    let t0 = std::time::Instant::now();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let run = || -> Result<(), String> {
                    let wid = worker_id.fetch_add(1, Ordering::Relaxed);
                    let conn = dag.connect()?;
                    // D2162: one warm searcher pair per worker thread for the whole run (TT + eval
                    // cache + killers + history persist across plies AND games; no per-ply/per-game wipe).
                    // No TT generation bump: Tt::step_age is crate-private to the engine (mainpromo
                    // untouched by design); entries age out by depth/empties replacement instead.
                    // D2299/D2303: serialize BOTH searcher constructions under ECACHE_LOCK so
                    // sibling threads never allocate a 2^15 ecache for their play searcher while
                    // another thread flips the process-wide ECACHE_BITS atomic.
                    let (mut searcher, mut label_searcher) = {
                        let _g = ECACHE_LOCK.lock().unwrap();
                        titanium::search::set_ecache_bits(22);
                        let ps = Searcher::with_tt_bits_unconfigured(tt_bits);
                        titanium::search::set_ecache_bits(crate::armlabel::LABEL_ECACHE_BITS);
                        let ls = Searcher::with_tt_bits_unconfigured(label_tt_bits); // D2299 cold TT + D2391 hot ecache
                        titanium::search::set_ecache_bits(22); // restore default before releasing the lock
                        (ps, ls)
                    };
                    searcher.set_nnue(net);
                    label_searcher.set_nnue(net);
                    if use_armd {
                        label_searcher.set_fut_sn_local(false);
                    }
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
                        // D2255: timed pause. Park (flush already done per game) until the timestamp passes;
                        // the gen process deletes the pause file itself and resumes this SAME run.
                        if !paused.load(Ordering::Relaxed) {
                            if let Some(hold) = crate::stopctl::pause_requested(Some(std::path::Path::new(&pause_file).parent().unwrap_or(std::path::Path::new(".")))) {
                                match hold {
                                    crate::stopctl::PauseHold::Until(d) => {
                                        if paused.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                                            eprintln!("gen: PAUSED by {pause_file}: no new games until the timestamp; in-flight games finish and are written (gen resumes itself)");
                                        }
                                        std::thread::sleep(d.min(std::time::Duration::from_secs(30)));
                                        continue;
                                    }
                                    crate::stopctl::PauseHold::Expired(p) => {
                                        let _ = std::fs::remove_file(&p);
                                        paused.store(false, Ordering::Relaxed);
                                        eprintln!("gen: RESUMED - pause file {} expired and was removed; generation continues", p.display());
                                    }
                                }
                            }
                        } else if std::path::Path::new(&stop_file).exists() || crate::stopctl::stop_all_path().exists() {
                            stopped.store(true, Ordering::Relaxed);
                            return Ok(());
                        } else if let Some(crate::stopctl::PauseHold::Expired(p)) = crate::stopctl::pause_requested(Some(std::path::Path::new(&pause_file).parent().unwrap_or(std::path::Path::new(".")))) {
                            let _ = std::fs::remove_file(&p);
                            paused.store(false, Ordering::Relaxed);
                            eprintln!("gen: RESUMED - pause file {} expired and was removed; generation continues", p.display());
                        } else {
                            std::thread::sleep(std::time::Duration::from_secs(5));
                            continue;
                        }
                        let idx = book.as_ref().map_or(0, |l| (book0 + game as usize) % l.len());
                        let start = match book.as_ref() {
                            Some(l) => Board::from_str(&l[idx]).ok_or_else(|| format!("bad book line: {}", l[idx]))?,
                            None => Board::start(),
                        };
                        let mut b = start;
                        let mut h = seq_root(&start);
                        // (warm searchers live at thread scope now, D2162; nothing per game)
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
                        let mut prev_board: Option<Board> = None;
                        let mut strat_plies: u64 = 0;
                        let mut rq_frames: Vec<Vec<u8>> = Vec::new();
                        // D2162 stateless opening walk: k uniform in 6..=8 unlabeled plies from the
                        // start (book or startpos), 50/50 clone-vs-jump class then uniform in class.
                        // Seed stream: --seed ^ worker ^ game (disjoint across boxes with unique --seed,
                        // zero shared state). Reroll the whole game on terminal / |d2| > 250 cp at ply k.
                        let mut wrng = seed ^ ((wid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ ((game as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                        let mut wk = 0u32;
                        if walk {
                            wk = walk_k(&mut wrng);
                            let mut kept = false;
                            for _ in 0..100 {
                                let mut wb = start;
                                let mut wboards: Vec<Board> = Vec::with_capacity(wk as usize);
                                let mut wplayed: Vec<Move> = Vec::new();
                                let mut ok = true;
                                for _ in 0..wk {
                                    wb.legal_moves_dedup_into(&mut ml);
                                    let Some(mv) = walk_pick(&ml, &mut wrng) else { ok = false; break };
                                    wboards.push(wb);
                                    wb = wb.make(mv);
                                    if wb.bz_over() { ok = false; break; }
                                    wplayed.push(mv);
                                }
                                if !ok {
                                    cnt.walk_rerolls.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                // exit gate at ply k: terminal or |depth-2 score| > 250 cp -> reroll
                                let glimits = SearchLimits { time: None, max_nodes: Some(50_000), max_depth: 2 };
                                let gr = searcher.search_bz(&wb, &glimits);
                                if gr.best.is_none() || gr.score.abs() > 250 {
                                    cnt.walk_rerolls.fetch_add(1, Ordering::Relaxed);
                                    continue;
                                }
                                // commit: walk plies are real game plies; label each unseen D4 opening position
                                // once via cold armD (skipping repeated startpos / ply-1 boards as NO_SCORE filler).
                                for (pi, (&wb_step, &mv)) in wboards.iter().zip(&wplayed).enumerate() {
                                    played.push(mv);
                                    plies_bin.push((titanium::ttcodec::move_code(mv), crate::gamedata::NO_SCORE));
                                    if use_armd && seen_openings.claim(crate::gamedata::d4_key(wb_step.occ[0], wb_step.occ[1], wb_step.turn)) {
                                        let (lab, ts) = run_armd_label(&mut label_searcher, nn, &wb_step, pi as u32, game, &cnt, label_dump.as_ref(), proof_out.as_ref());
                                        if ts == crate::gamedata::NO_SCORE {
                                            best_bin.push((0u16, crate::gamedata::NO_SCORE));
                                            cnt.unlabeled_plies.fetch_add(1, Ordering::Relaxed);
                                        } else {
                                            best_bin.push((lab.best.map(titanium::ttcodec::move_code).unwrap_or(0), ts));
                                        }
                                    } else {
                                        best_bin.push((0u16, crate::gamedata::NO_SCORE));
                                        cnt.unlabeled_plies.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                prev_board = wboards.last().copied();
                                b = wb;
                                ply = wk;
                                cnt.walk_games.fetch_add(1, Ordering::Relaxed);
                                kept = true;
                                break;
                            }
                            if !kept {
                                eprintln!("gen: game {game}: 100 walk rerolls, playing from start anyway");
                            }
                        }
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
                            // D2162: walk mode never consults the DAG for move choice (stateless).
                            let mut played_here = if walk { HashMap::new() } else { played_from(h)? };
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
                            // doubles as move source + label; counsel D1/D2). When `--no-opening-walk` skips
                            // plies < label_from_ply, still cold-label each unseen D4 opening board once.
                            let unlabeled = tail || (use_armd && ply < label_from_ply.max(if walk { wk } else { 0 }));
                            let mut lab_best: Option<Move> = None;
                            let mut lab_ts: i16 = crate::gamedata::NO_SCORE;
                            let first: titanium::search::SearchResult;
                            if use_armd && !unlabeled {
                                let (lab, ts) = run_armd_label(&mut label_searcher, nn, &b, ply as u32, game, &cnt, label_dump.as_ref(), proof_out.as_ref());
                                lab_best = lab.best;
                                lab_ts = ts;
                                if rootq_every > 0
                                    && !matches!(lab.use_, crate::armlabel::LabelUse::DropPoison)
                                    && crate::armlabel::passes_rootq_stratification(
                                        &b,
                                        crate::armlabel::ROOTQ_DEFAULT_MIN_EMPTIES,
                                        crate::armlabel::ROOTQ_DEFAULT_MIN_MOVES,
                                    )
                                {
                                    strat_plies += 1;
                                    if (strat_plies - 1) % rootq_every == 0 {
                                        let rq = crate::armlabel::label_root_q(&mut label_searcher, nn, &b);
                                        cnt.armd_nodes.fetch_add(rq.nodes, Ordering::Relaxed);
                                        if rq.poisoned {
                                            cnt.rootq_poison.fetch_add(1, Ordering::Relaxed);
                                        } else {
                                            let parent = prev_board.unwrap_or(b);
                                            rq_frames.push(crate::armlabel::rootq_frame_bytes(&parent, &b, &rq.moves));
                                            cnt.rootq_frames.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                }
                                // R0 tail trigger (counsel D3): two consecutive labeled R0 plies with
                                // the same absolute leader; movers alternate, so equal leader = opposite signs.
                                if let Some(leader) = r0_tail_update(&mut prev_r0, lab.reason, lab.score, b.turn) {
                                    if !tail {
                                        tail = true;
                                        trigger_leader = Some(leader);
                                        cnt.tail_games.fetch_add(1, Ordering::Relaxed);
                                    }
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
                                        let Some(_m0) = f.best else { break };
                                        first = f;
                                    }
                                }
                            } else {
                                if use_armd && !tail && seen_openings.claim(crate::gamedata::d4_key(b.occ[0], b.occ[1], b.turn)) {
                                    let (lab, ts) = run_armd_label(&mut label_searcher, nn, &b, ply as u32, game, &cnt, label_dump.as_ref(), proof_out.as_ref());
                                    lab_best = lab.best;
                                    lab_ts = ts;
                                }
                                let f = searcher.search_bz(&b, &limits);
                                cnt.searches.fetch_add(1, Ordering::Relaxed);
                                let Some(_m0) = f.best else { break };
                                first = f;
                            }
                            let Some(m0) = first.best else { break };
                            let top: Option<(Move, i16)> = Some((m0, safe_gen_score(&first)));
                            cnt.plies.fetch_add(1, Ordering::Relaxed);
                            // D2162: from ply k onward lab.best is always both played and recorded.
                            let (mv, r) = if walk || !played_here.contains_key(&seq_code(&b, m0)) {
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
                            let (tm, ts): (u16, i16) = if use_armd && (!unlabeled || lab_ts != crate::gamedata::NO_SCORE) {
                                (titanium::ttcodec::move_code(lab_best.unwrap_or(mv)), lab_ts)
                            } else if use_armd {
                                // Unlabeled ply (repeat opening / R0 tail / dropped poison): filler keeps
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
                            prev_board = Some(b);
                            b = b.make(mv);
                            ply += 1;
                        }
                        let (bx, bo) = b.bz_counts();
                        let res = if bx > bo { 2u8 } else if bx < bo { 0u8 } else { 1u8 };
                        // R0-tail audit: the leader at the trigger must win; a flip means the
                        // trigger fired on a position that was not actually decided (tighten it).
                        if let Some(leader) = trigger_leader {
                            if bx != bo && (if bx > bo { 0u8 } else { 1u8 }) != leader {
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
                                if let Some(rqo) = &rootq_out {
                                    rqo.lock().unwrap().write_frames(&rq_frames).map_err(|e| format!("write {stem}.rootq.bin: {e}"))?;
                                }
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
    if let Some(po) = &proof_out {
        if let Err(e) = po.lock().unwrap().flush() {
            eprintln!("gen: FAILED flushing tiproof: {e}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(rqo) = &rootq_out {
        if let Err(e) = rqo.lock().unwrap().flush() {
            eprintln!("gen: FAILED flushing rootq: {e}");
            return ExitCode::FAILURE;
        }
    }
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
    if paused.load(Ordering::Relaxed) {
        eprintln!("gen: ending while PAUSED by {pause_file}: no new games started, every game in flight finished and written");
    }
    eprintln!("gen: done {} games -> {stem}.tgam + {stem}.tbst in {:.0}s on {threads} thread(s)", done.load(Ordering::Relaxed), t0.elapsed().as_secs_f64());
    if use_armd {
        let n = g(&cnt.armd_labels).max(1);
        let mut reasons: Vec<(String, u64)> = cnt.armd_reasons.lock().unwrap().iter().map(|(k, v)| (k.to_string(), *v)).collect();
        reasons.sort_by(|a, b| b.1.cmp(&a.1));
        let rs: Vec<String> = reasons.iter().map(|(k, v)| format!("{k}={v}")).collect();
        eprintln!("gen: armD labels {} (mean {:.0} nodes/ply, poison-dropped {}, too-easy-skipped {}, proven-saved {}, rootq-frames {}, rootq-poison {}) | reasons: {}", n, g(&cnt.armd_nodes) as f64 / n as f64, g(&cnt.armd_poison), g(&cnt.armd_skipped), g(&cnt.armd_proven_saved), g(&cnt.rootq_frames), g(&cnt.rootq_poison), rs.join(" "));
        eprintln!("gen: unlabeled plies {} (opening skip + R0 tail); tail games {}, tail flips {}", g(&cnt.unlabeled_plies), g(&cnt.tail_games), g(&cnt.tail_flip));
        eprintln!("gen: opening walk {} kept, {} rerolled (|d2|>250cp or terminal at ply k)", g(&cnt.walk_games), g(&cnt.walk_rerolls));
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod gen_mate_guard_tests {
    use super::*;
    use titanium::search::IterSnap;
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

    #[test]
    fn walk_length_in_6_to_8_and_deterministic() {
        use super::{walk_k, xorshift64};
        let _ = xorshift64;
        let mut r1 = 0x243F_6A88_85A3_08D3u64 ^ 0x9E37_79B9_7F4A_7C15;
        let k1 = walk_k(&mut r1);
        assert!((6..=8).contains(&k1));
        let mut r2 = 0x243F_6A88_85A3_08D3u64 ^ 0x9E37_79B9_7F4A_7C15;
        assert_eq!(walk_k(&mut r2), k1);
    }

    #[test]
    fn walk_pick_splits_classes_and_replays() {
        use super::walk_pick;
        use titanium::{Board, MoveList};
        let b = Board::start();
        let mut ml = MoveList::new();
        b.legal_moves_dedup_into(&mut ml);
        assert!(ml.len() >= 2);
        let (mut nc, mut nj) = (0, 0);
        for s in [1u64, 2, 3, 4, 5, 6] {
            let mut rng = s.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for _ in 0..50 {
                let m = walk_pick(&ml, &mut rng).expect("startpos has moves");
                if m.is_clone() {
                    nc += 1;
                } else {
                    nj += 1;
                }
            }
        }
        assert!(nc > 0 && nj > 0, "both classes must be picked");
        // determinism: same stream replays identically
        let mut ra = 7u64;
        let mut rb = 7u64;
        for _ in 0..20 {
            let (a, c) = (walk_pick(&ml, &mut ra).unwrap(), walk_pick(&ml, &mut rb).unwrap());
            assert_eq!((a.from, a.to), (c.from, c.to));
        }
    }

    #[test]
    fn stem_lock_second_instance_fails_while_held() {
        use super::acquire_stem_lock;
        let dir = std::env::temp_dir().join("ti_gen_lock_test");
        std::fs::create_dir_all(&dir).unwrap();
        let stem = dir.join("x").to_string_lossy().into_owned();
        let held = acquire_stem_lock(&stem).expect("first acquire");
        assert!(acquire_stem_lock(&stem).is_err(), "second instance must fail while held");
        drop(held);
        assert!(acquire_stem_lock(&stem).is_ok(), "must succeed after release");
        std::fs::remove_file(format!("{stem}.lock")).ok();
    }

    #[test]
    fn seen_openings_claims_once_and_respects_d4_symmetry_and_cap() {
        use super::SeenOpenings;
        use crate::gamedata::d4_key;
        use titanium::Board;
        let seen = SeenOpenings::new(4, 8);
        let b = Board::start().make(titanium::Move { from: 0, to: 1 });
        let b_rot = Board::start().make(titanium::Move { from: 48, to: 47 });
        let b_trans = Board::start().make(titanium::Move { from: 0, to: 7 });
        let k0 = d4_key(b.occ[0], b.occ[1], b.turn);
        let k_rot = d4_key(b_rot.occ[0], b_rot.occ[1], b_rot.turn);
        let k_trans = d4_key(b_trans.occ[0], b_trans.occ[1], b_trans.turn);
        assert_eq!(k0, k_rot);
        assert_eq!(k0, k_trans);
        assert!(seen.claim(k0), "first visit must be claimed for labeling");
        assert!(!seen.claim(k_rot), "D4 rotation repeat must not be relabeled");
        assert!(!seen.claim(k_trans), "D4 reflection repeat must not be relabeled");
        let mut claimed = 1usize;
        for x in 1u64..100 {
            if seen.claim(x * 1315423911 + 7) {
                claimed += 1;
            }
        }
        assert!(claimed <= 8, "cap must bound memory usage (got {claimed})");
    }

    #[test]
    fn default_gen_seed_is_nonzero() {
        assert_ne!(super::default_gen_seed(), 0);
    }

    #[test]
    fn proven_mate_rec_keeps_absolute_occ_and_flags() {
        let mut b = titanium::Board::start();
        b = b.make(titanium::Move { from: 0, to: 1 });
        assert_eq!(b.turn, 1);
        let r = super::proven_mate_rec(&b, 199_995);
        assert_eq!(r.occ0, b.occ[0]);
        assert_eq!(r.occ1, b.occ[1]);
        assert_eq!(r.stm, 1);
        assert_eq!(r.outcome, 1.0);
        assert_eq!(r.cp, 199_995.0);
        assert_eq!(r.proof_kind, 6);
        assert_eq!(r.relabel_src, 6);
        assert_eq!(r.teacher_kind, 2);
        let back = crate::mapper::board_of(&r, 0);
        assert_eq!(back.occ, b.occ);
        assert_eq!(back.turn, b.turn);
        let r_loss = super::proven_mate_rec(&b, -199_994);
        assert_eq!(r_loss.outcome, 0.0);
        assert!(crate::genguard::standard().nodes >= 15000);
    }
}
