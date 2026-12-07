//! LAWS A12 (user order D927, 2026-11-16): ONE idiot-proof generator, no legacy generation.
//!
//! Every command that creates games or labels for the dataset (`ti gen`, `ti relabel`) calls
//! [`require_main_engine`] before it plays or searches anything. The check is BEHAVIOURAL: the engine linked into this
//! `ti` binary must search a fixed set of positions node-for-node like the canonical `main` gate exe
//! (`_gate/exes/titanium-<origin/main>.exe`, built from a clean checkout and verified against BUNDLE.txt by
//! `gate::ensure_main_champion`). Any difference in search, pruning, ordering, big net, policy head or SmallNet changes
//! the node counts, so a stale hub binary, a binary linked against an experiment worktree, or a binary from before a
//! promotion is refused. There is no flag to skip the check.
//!
//! The dataset STANDARD is NOT hard-coded (user 2026-11-16: "experiments can become the new better standard"): it is
//! read from `data/STANDARD.txt` at origin/main, so promoting a better experiment = gate it, then change that file in
//! the promotion commit. Until main carries the file, the built-in defaults in `standard()` are used (and said so).

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use titanium::{Board, SearchLimits, Searcher};

/// The standard every default run uses (D932). Keys of data/STANDARD.txt: `nodes`, `tt_bits`, `policy_pat`,
/// `policy_ring`, `policy_see` (one `key value` per line, `#` comments).
#[derive(Clone, Debug)]
pub struct Standard {
    /// nodes per move of self-play and labels (minimum on the standard path; more is allowed)
    pub nodes: u64,
    /// transposition table bits of the played engine
    pub tt_bits: usize,
    /// policy head the engine plays: pattern kind, ring tables, SEE input
    pub policy_pat: String,
    pub policy_ring: bool,
    pub policy_see: String,
    /// where the values came from
    pub source: String,
}

/// Read the standard from origin/main (`data/STANDARD.txt`); built-in defaults (D1439 15k) when no checkout exists.
pub fn standard() -> Standard {
    let mut st = Standard {
        nodes: 15000,
        tt_bits: 22,
        policy_pat: "k3c".into(),
        policy_ring: false,
        policy_see: "none".into(),
        source: "built-in defaults (D1439 15k): origin/main checkout unavailable".into(),
    };
    let txt = Command::new("git")
        .args(["show", "origin/main:data/STANDARD.txt"])
        .current_dir("C:/gitProjects/mainpromo-ataxx")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string());
    if let Some(t) = txt {
        for l in t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let mut it = l.split_whitespace();
            match (it.next(), it.next()) {
                (Some("nodes"), Some(v)) => st.nodes = v.parse().unwrap_or(st.nodes),
                (Some("tt_bits"), Some(v)) => st.tt_bits = v.parse().unwrap_or(st.tt_bits),
                (Some("policy_pat"), Some(v)) => st.policy_pat = v.into(),
                (Some("policy_ring"), Some(v)) => st.policy_ring = v == "1" || v == "true",
                (Some("policy_see"), Some(v)) => st.policy_see = v.into(),
                _ => {}
            }
        }
        st.source = "origin/main:data/STANDARD.txt".into();
    }
    st
}

/// Step-0 item 1 (D2180): pin the EXPLICIT label knob table for ti gen / ti ltc.
///
/// `label_knobs.txt` is a byte copy of `data/nnue/knobs_main.txt` at pin time
/// (sha256 6A740AA8..., see D2180). The engine embeds knobs_main.txt at ITS
/// compile time, so any future match-tuning of that file would otherwise
/// silently drift ti gen / ti ltc label trees. Both armD label paths call this
/// ONCE at startup — after the genguard identity check (which MUST run at
/// bundled defaults), before the first label Searcher is built. Every label
/// search in the process then uses the pinned table. Bit-identical today by
/// construction (pinned spec == bundled values); proven by the D24 canary
/// (429/429) + identical `go depth 9` node counts on the release binary.
/// Match-play paths (serve/gate/probe) NEVER call this: they follow the
/// engine defaults so Gates 1-3 + SPSA tune the live tree.
pub fn pin_label_knobs() -> Result<(), String> {
    let spec = include_str!("label_knobs.txt");
    match titanium::search::set_knobs(spec) {
        Ok(()) => Ok(()),
        // The identity check above already searched in-process, and the engine's
        // `knob_table()` is a get_or_init that installs the bundled table on the
        // first search. So by the time this runs the process-wide table is set.
        // That is fine EXACTLY when the pinned table equals the active one (it is
        // byte-identical to data/nnue/knobs_main.txt today): accept, and refuse
        // only a real mismatch instead of silently labelling with another table.
        Err(e) if e.contains("already set") => {
            let want = titanium::search::parse_knobs(spec)?;
            let have = titanium::search::knob_table();
            if want == have {
                Ok(())
            } else {
                Err(format!("{e} AND the active search table differs from the pinned label table"))
            }
        }
        Err(e) => Err(e),
    }
}
/// depth of the identity searches (fast: well under a second per position)
const CHECK_DEPTH: u8 = 7;
/// number of book positions searched for the identity check
const CHECK_POSITIONS: usize = 12;

/// What the check proved; written into every generation run so a file always says which engine made it.
pub struct EngineId {
    pub main_commit: String,
    pub main_exe_sha: String,
    pub main_version: String,
    pub positions: usize,
    pub nodes: u64,
}

impl EngineId {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "rule": "LAWS A12 / D927: games and labels only from the current main engine",
            "main_commit": self.main_commit,
            "main_exe_sha": self.main_exe_sha,
            "main_version": self.main_version,
            "identity_check": format!("{} book positions at depth {CHECK_DEPTH}: node counts and best moves equal to the main gate exe ({} nodes)", self.positions, self.nodes),
            "standard": format!("{:?}", standard()),
        })
    }
}

/// Flags that would weaken a generator or labeller below the dataset standard. Refused, never documented as options.
pub fn refuse_weakening_flags(cmd: &str, args: &[String], banned: &[&str]) -> Result<(), String> {
    for b in banned {
        if args.iter().any(|a| a == b || a.starts_with(&format!("{b}="))) {
            return Err(format!(
                "{cmd}: {b} is refused on the standard path (LAWS A12, D927): games and labels are made by the current main \
                 engine with its own net, policy head and SmallNet at the standard ({}). To try something else run it as \
                 --experiment NAME (outputs under experiments/); if it wins its gate, make it the standard by changing \
                 data/STANDARD.txt on main.",
                standard().source
            ));
        }
    }
    Ok(())
}

/// Refuse a node budget below the dataset standard.
pub fn check_nodes(cmd: &str, nodes: u64) -> Result<(), String> {
    let st = standard();
    if nodes < st.nodes {
        return Err(format!("{cmd}: --nodes {nodes} is below the standard {} ({}); use --experiment NAME to try fewer", st.nodes, st.source));
    }
    Ok(())
}

/// The fixed positions of the identity check (evenly spaced lines of the default gate book).
fn check_boards(cmd: &str) -> Result<Vec<Board>, String> {
    let root = crate::gate::engine_root()?;
    let book_path = crate::gate::default_book(&root);
    let text = std::fs::read_to_string(&book_path).map_err(|e| format!("{cmd}: book {}: {e}", book_path.display()))?;
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.len() < CHECK_POSITIONS {
        return Err(format!("{cmd}: book {} too small for the identity check", book_path.display()));
    }
    let step = lines.len() / CHECK_POSITIONS;
    (0..CHECK_POSITIONS)
        .map(|i| Board::from_str(lines[i * step]).ok_or_else(|| format!("{cmd}: bad book line {}", i * step)))
        .collect()
}

/// D1041 (user 2026-11-17: game generation on Docker boxes). A Linux box has no main checkout and no gate exe, so the
/// full check cannot run there. `ti gen-fingerprint --out F` runs the FULL check on the PC (this binary vs the main gate
/// exe) and only then records what this binary does on the check positions (node count + best move each) plus the
/// standard it used; `ti gen --main-fingerprint F` on the box re-searches those positions with ITS linked engine and
/// refuses unless every node count and best move is identical. Same behavioural proof, the main exe replaced by its
/// recorded behaviour.
pub fn write_fingerprint(path: &str) -> Result<(), String> {
    let id = require_main_engine("gen-fingerprint")?;
    let st = standard();
    let mut txt = format!(
        "# ti gen fingerprint (D1041): behaviour of main on the identity positions, recorded after the full check passed\nmain_commit {}\nmain_exe_sha {}\nmain_version {}\nnodes {}\ntt_bits {}\ndepth {CHECK_DEPTH}\n",
        id.main_commit, id.main_exe_sha, id.main_version.replace(char::is_whitespace, "_"), st.nodes, st.tt_bits
    );
    for b in check_boards("gen-fingerprint")? {
        let mut se = Searcher::with_tt_bits(st.tt_bits);
        let r = se.search_bz(&b, &SearchLimits { time: None, max_nodes: None, max_depth: CHECK_DEPTH });
        txt.push_str(&format!("pos {} | {} | {}\n", b.to_ataxx_fen(), r.nodes, r.best.map(|m| format!("{m:?}")).unwrap_or_default()));
    }
    std::fs::write(path, txt).map_err(|e| format!("{path}: {e}"))
}

/// The box side of D1041: this binary must reproduce the fingerprint exactly; the standard comes from the file and must
/// equal this binary's own standard (built-in defaults on a box without a main checkout).
pub fn check_fingerprint(cmd: &str, path: &str) -> Result<EngineId, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("{cmd}: fingerprint {path}: {e}"))?;
    let key = |k: &str| txt.lines().find_map(|l| l.strip_prefix(&format!("{k} ")).map(str::trim).map(String::from));
    let need = |k: &str| key(k).ok_or_else(|| format!("{cmd}: fingerprint {path}: no '{k}' line"));
    let (fnodes, ftt): (u64, usize) = (need("nodes")?.parse().map_err(|_| "fingerprint nodes")?, need("tt_bits")?.parse().map_err(|_| "fingerprint tt_bits")?);
    let st = standard();
    if fnodes != st.nodes || ftt != st.tt_bits {
        return Err(format!("{cmd}: REFUSED: fingerprint standard (nodes {fnodes}, tt_bits {ftt}) differs from this binary's ({}, {}; {})", st.nodes, st.tt_bits, st.source));
    }
    let (mut n, mut total) = (0usize, 0u64);
    for l in txt.lines().filter_map(|l| l.strip_prefix("pos ")) {
        let f: Vec<&str> = l.split(" | ").collect();
        let (Some(fen), Some(nodes), Some(best)) = (f.first(), f.get(1), f.get(2)) else { return Err(format!("{cmd}: fingerprint {path}: bad pos line")) };
        let b = Board::from_ataxx_fen(fen).ok_or_else(|| format!("{cmd}: fingerprint {path}: bad FEN {fen}"))?;
        let mut se = Searcher::with_tt_bits(ftt);
        let r = se.search_bz(&b, &SearchLimits { time: None, max_nodes: None, max_depth: CHECK_DEPTH });
        let mine = r.best.map(|m| format!("{m:?}")).unwrap_or_default();
        if nodes.trim().parse::<u64>().ok() != Some(r.nodes) || best.trim() != mine {
            return Err(format!(
                "{cmd}: REFUSED (LAWS A12, D1041): this binary is NOT the main of the fingerprint {} (position {n}: main {nodes} nodes / best {best}, this binary {} nodes / best {mine})",
                need("main_commit")?, r.nodes
            ));
        }
        n += 1;
        total += r.nodes;
    }
    if n < CHECK_POSITIONS {
        return Err(format!("{cmd}: fingerprint {path}: only {n} positions"));
    }
    Ok(EngineId { main_commit: need("main_commit")?, main_exe_sha: need("main_exe_sha")?, main_version: format!("{} (via fingerprint {path}, D1041)", need("main_version")?), positions: n, nodes: total })
}

/// The behavioural identity check described in the module comment.
pub fn require_main_engine(cmd: &str) -> Result<EngineId, String> {
    // always compare against the LATEST main on GitHub (offline: the local origin/main, with a warning)
    let f = Command::new("git").args(["fetch", "-q", "origin"]).current_dir("C:/gitProjects/mainpromo-ataxx").status();
    if !f.map(|s| s.success()).unwrap_or(false) {
        eprintln!("{cmd}: warning: git fetch origin failed; checking against the local origin/main");
    }
    let main = crate::gate::ensure_main_champion().map_err(|e| format!("{cmd}: cannot resolve the main engine: {e}"))?;
    let boards = check_boards(cmd)?;

    let mut child = Command::new(&main.exe)
        .args(["serve", "--bz", "--tt-bits", &standard().tt_bits.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("{cmd}: spawn {}: {e}", main.exe.display()))?;
    let mut stdin = child.stdin.take().ok_or("no stdin")?;
    let mut out = BufReader::new(child.stdout.take().ok_or("no stdout")?);
    let mut send = |l: &str| -> Result<(), String> { writeln!(stdin, "{l}").and_then(|_| stdin.flush()).map_err(|e| e.to_string()) };
    let mut read_until = |prefix: &str| -> Result<Vec<String>, String> {
        let mut seen = Vec::new();
        loop {
            let mut s = String::new();
            if out.read_line(&mut s).map_err(|e| e.to_string())? == 0 {
                return Err(format!("main exe closed while waiting for '{prefix}'"));
            }
            let t = s.trim().to_string();
            let done = t.starts_with(prefix);
            seen.push(t);
            if done {
                return Ok(seen);
            }
        }
    };
    send("uai")?;
    read_until("uaiok")?;
    let mut total = 0u64;
    let mut result = Ok(());
    for (i, b) in boards.iter().enumerate() {
        send("uainewgame")?;
        send("isready")?;
        read_until("readyok")?;
        send(&format!("position fen {}", b.to_ataxx_fen()))?;
        send(&format!("go depth {CHECK_DEPTH}"))?;
        let seen = read_until("bestmove")?;
        let main_nodes = seen
            .iter()
            .rev()
            .filter(|l| l.starts_with("info"))
            .find_map(|l| l.split_whitespace().skip_while(|t| *t != "nodes").nth(1).and_then(|n| n.parse::<u64>().ok()));
        let main_best = seen.last().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("").to_string();

        let mut se = Searcher::with_tt_bits(standard().tt_bits);
        let r = se.search_bz(b, &SearchLimits { time: None, max_nodes: None, max_depth: CHECK_DEPTH });
        let main_mv = b.parse_uai_move(&main_best);
        let mine_best = r.best.map(|m| format!("{m:?}")).unwrap_or_default();
        total += r.nodes;
        if main_nodes != Some(r.nodes) || main_mv != r.best {
            result = Err(format!(
                "{cmd}: REFUSED (LAWS A12, D927): the engine linked into this ti binary is NOT the current main {} \
                 (position {i}: main exe {:?} nodes / best {main_best}, this binary {} nodes / best {mine_best}). \
                 Rebuild ti against a clean checkout of origin/main (hub-tsn4/.cargo/config.toml patch -> mainpromo-ataxx at origin/main).",
                main.commit, main_nodes, r.nodes
            ));
            break;
        }
    }
    let _ = send("quit");
    let _ = child.wait();
    result?;
    Ok(EngineId {
        main_commit: main.commit.clone(),
        main_exe_sha: main.exe_sha.clone(),
        main_version: main.version.clone(),
        positions: CHECK_POSITIONS,
        nodes: total,
    })
}

/// D931 (user): experiments are allowed, but never confusable with the standard path. `--experiment NAME` is the ONLY
/// switch that unlocks overrides; its outputs must live under a folder named `experiments/`.
pub fn experiment(args: &[String]) -> Option<String> {
    crate::flag_str(args, "--experiment").filter(|s| !s.is_empty())
}

/// true when `p` lies under a folder named `experiments` (either slash style)
pub fn is_experimental_path(p: &str) -> bool {
    p.replace('\\', "/").split('/').any(|c| c == "experiments")
}

/// Experiments write only under experiments/; the standard path never writes there and never reads from there.
pub fn check_output(cmd: &str, exp: &Option<String>, out: &str) -> Result<(), String> {
    match (exp, is_experimental_path(out)) {
        (Some(_), true) | (None, false) => Ok(()),
        (Some(n), false) => Err(format!("{cmd}: --experiment {n} writes only under a folder named experiments/ (got {out}) (D931)")),
        (None, true) => Err(format!("{cmd}: {out} is under experiments/: the standard path never writes there; pass --experiment NAME (D931)")),
    }
}

/// The standard path refuses experimental inputs (so a standard dataset cannot silently contain experiment output).
pub fn check_inputs<'a>(cmd: &str, exp: &Option<String>, inputs: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    if exp.is_some() {
        return Ok(());
    }
    for p in inputs {
        if is_experimental_path(p) {
            return Err(format!("{cmd}: input {p} is experimental (under experiments/); the standard path does not read it; pass --experiment NAME (D931)"));
        }
    }
    Ok(())
}

/// Banner every experimental run prints first.
pub fn announce(cmd: &str, exp: &Option<String>) {
    if let Some(n) = exp {
        eprintln!("{cmd}: *** EXPERIMENT '{n}' *** NOT the standard path: overrides allowed, outputs under experiments/ only (D931)");
    }
}

/// User 2026-11-16 ("the hub always pulls the latest main and rebuilds itself if its build is stale before generation
/// or relabelling"): called by the STANDARD path when the identity check fails. Steps: (1) `git fetch origin` in the
/// main checkout and fast-forward it to origin/main (refused if that checkout has tracked changes or cannot ff);
/// (2) rebuild this hub against it (`cargo build` at the workspace root, target_main, BOTH bins ti + ti-worker); (3) re-run the SAME
/// command with the new binary and exit with its code. Never returns on success. A second failure after a rebuild is
/// a hard refusal (env TI_SELF_REBUILT guards the loop).
pub fn rebuild_and_rerun(cmd: &str, why: &str) -> Result<(), String> {
    if std::env::var("TI_SELF_REBUILT").is_ok() {
        return Err(format!("{cmd}: still not the current main after a self-rebuild: {why}"));
    }
    let main_wt = std::path::PathBuf::from("C:/gitProjects/mainpromo-ataxx");
    let git = |args: &[&str]| -> Result<String, String> {
        let o = Command::new("git").args(args).current_dir(&main_wt).output().map_err(|e| e.to_string())?;
        if !o.status.success() {
            return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&o.stderr).trim()));
        }
        Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    eprintln!("{cmd}: this ti binary is not the current main ({why}); updating main and rebuilding ti (user rule 2026-11-16) ...");
    if let Err(e) = git(&["fetch", "-q", "origin"]) {
        eprintln!("{cmd}: warning: git fetch failed ({e}); using the local origin/main");
    }
    // only the engine parts decide what ti links (docs / ledger edits in that checkout do not matter)
    let dirty = git(&["status", "--porcelain", "-uno", "--", "crates", "data/nnue", "Cargo.toml", "Cargo.lock"])?;
    if !dirty.is_empty() {
        return Err(format!("{cmd}: {} has engine changes ({dirty}); it must be a clean origin/main checkout (B0). Refusing.", main_wt.display()));
    }
    if git(&["branch", "--show-current"])? != "main" {
        return Err(format!("{cmd}: {} is not on branch main. Refusing.", main_wt.display()));
    }
    git(&["merge", "--ff-only", "-q", "origin/main"])?;
    // Stage 2 split (D2104): the workspace root is two levels above this crate's
    // manifest dir (crates/ti-worker); target_main lives at the root, and BOTH
    // binaries (ti + ti-worker) are rebuilt so self-update never re-execs stale code.
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let hub_dir = manifest_dir
        .ancestors()
        .nth(2)
        .map(|p| p.to_path_buf())
        .unwrap_or(manifest_dir);
    let exe_rel = "target_main/x86_64-pc-windows-gnu/release";
    let ti_exe = hub_dir.join(exe_rel).join("ti.exe");
    let worker_exe = hub_dir.join(exe_rel).join("ti-worker.exe");
    // Windows: a running exe cannot be overwritten but can be renamed; move aside
    // whichever of our two binaries this process IS.
    let me = std::env::current_exe().ok();
    for exe in [&ti_exe, &worker_exe] {
        let is_me = me.as_ref().and_then(|m| m.canonicalize().ok())
            == exe.canonicalize().ok();
        if is_me && exe.exists() {
            let aside = exe.with_extension(format!("exe.old-{}", std::process::id()));
            std::fs::rename(exe, &aside)
                .map_err(|e| format!("{cmd}: cannot move the running {} aside: {e}", exe.display()))?;
        }
    }
    let path = format!(r"C:\msys64\ucrt64\bin;{}", std::env::var("PATH").unwrap_or_default());
    let st = Command::new("cargo")
        .args(["build", "--release", "--bin", "ti", "--bin", "ti-worker", "--target", "x86_64-pc-windows-gnu", "--target-dir", "target_main"])
        .current_dir(&hub_dir)
        .env("PATH", path)
        .status()
        .map_err(|e| format!("{cmd}: cargo: {e}"))?;
    if !st.success() || !ti_exe.exists() || !worker_exe.exists() {
        return Err(format!("{cmd}: rebuilding ti + ti-worker failed; nothing was generated"));
    }
    eprintln!("{cmd}: rebuilt {} + {} against main {}; re-running the same command", ti_exe.display(), worker_exe.display(), git(&["rev-parse", "--short=8", "HEAD"])?);
    // Re-exec whichever binary this process is (fallback: ti-worker).
    let rerun: &std::path::Path = me.as_ref().map(|m| m.as_path()).unwrap_or(&worker_exe);
    let st = Command::new(rerun).args(std::env::args().skip(1)).env("TI_SELF_REBUILT", "1").status().map_err(|e| e.to_string())?;
    std::process::exit(st.code().unwrap_or(1));
}
