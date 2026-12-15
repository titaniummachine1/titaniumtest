//! D1618 LTC labelling: Titanium at a fixed time per position, stored as a SEPARATE label (never mixed into cp).
//!
//! WHY armD IS THE DEFAULT (DO NOT SIMPLIFY — see crate::armlabel + D1827):
//! fixed-budget labels bake the D1944 late-game compression blind spot into training.
//! `ti ltc` defaults to the shared armD greedy-regret label_position (identical code path
//! as `ti gen`); the legacy serve-based path is kept ONLY for explicit opt-outs below.
//!
//! The prover (zataxx-bz) answers a different question: "is this position a forced win, and in how many plies".
//! Titanium cannot match it for proving (74% of its proofs at 1 s, and none of the ones zataxx misses), but an
//! LTC-tier Titanium search (>=100k nodes / >=250 ms) is the strongest label we can produce for the positions
//! WITHOUT a proof, and it is in the units the net trains on.
//!
//! Output (STEM.tsv, one line per position): the game, ply, both bitboards, the side to move, stones, Titanium's
//! score, depth, nodes, ms, its best move and the move code. Nothing else is written: the merge into a .tdat
//! (cp = LTC, cp5k = STC, relabel_src = LTC) is a separate step, so a bad run cannot touch a dataset.
//!
//!   ti ltc --tgam DIR|a.tgam[,..] --out STEM [--ti EXE] [--ms 1000] [--threads 1] [--min-stones 40] [--limit-games N]

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use titanium::search::MATE;
use titanium::ttcodec::move_code;
use titanium::{Board, Move};

/// The 49-char board string `titanium-cli bestmove` expects: rows top->bottom, `. x o #`, then the side to move.
fn board_str(b: &Board) -> String {
    let mut s = String::with_capacity(64);
    for y in 0..7 {
        for x in 0..7 {
            let sq = y * 7 + x;
            let bit = 1u64 << sq;
            let c = if b.occ[0] & bit != 0 {
                'x'
            } else if b.occ[1] & bit != 0 {
                'o'
            } else {
                '.'
            };
            s.push(c);
        }
        if y > 0 {
            s.push(' ');
        }
    }
    s.push(if b.turn == 0 { ' ' } else { ' ' });
    s.push(if b.turn == 0 { 'b' } else { 'w' });
    s
}

pub(crate) fn uai(m: Move) -> String {
    const F: [char; 7] = ['a', 'b', 'c', 'd', 'e', 'f', 'g'];
    if m.is_pass() {
        return "0000".into();
    }
    let (f0, t0) = ((m.from % 7) as usize, (m.to % 7) as usize);
    let (r0, r1) = (m.from / 7, m.to / 7);
    format!("{}{}{}{}", F[f0], r0 + 1, F[t0], r1 + 1)
}

fn key(b: &Board) -> u64 {
    crate::gamedata::pos_key(b.me(), b.opp(), 0)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let n = |k: &str, d: u64| -> u64 { f(k).and_then(|v| v.parse().ok()).unwrap_or(d) };
    // D2290 (Gemini canary): --cold-labels restores the per-position searcher reset so the
    // canary can score an identical frozen position set warm (D2162 default) and cold
    // (pre-D2162 reference). Same process-wide switch ti gen uses; set before any label call.
    if args.iter().any(|a| a == "--cold-labels") {
        crate::armlabel::COLD_LABELS.store(true, Relaxed);
    }
    // D2299: --cold-from-ply N (N>0) keeps plies < N warm; default 0 = always cold.
    if n("--cold-from-ply", 0) > 0 {
        let v = n("--cold-from-ply", 0);
        crate::armlabel::COLD_FROM_PLY.store(v as u32, Relaxed);
        eprintln!("ltc: warm plies < {}, cold plies >= {} (D2299 fallback)", v, v);
    }
    // D2380/D2391: unified canonical armD root-Q relabeling entry point (`ti ltc --rootq-tdat ...`).
    if f("--rootq-tdat").is_some() {
        return crate::rootq::run(args);
    }
    // D1700: Stage 2 of the hybrid labeler reads an explicit target list (the .zxlabels.tsv DROPS) instead of games
    if f("--targets").is_some() {
        return run_targets(args);
    }
    if crate::genguard::experiment(args).is_none() {
        return Err("ltc: `--tgam` legacy serve mode bypasses armD, D2078 smallnet_child_prune=OFF, and D2299 cold labeling; pass `--targets ...` (standard D24 armD path) or `--experiment NAME`".into());
    }
    let spec = f("--tgam").ok_or(
        "usage: ti ltc --tgam DIR|a.tgam[,..] --out STEM [--ti EXE] [--ms 1000] [--threads 1] [--min-stones 40] [--limit-games N] [--cold-labels]",
    )?;
    let out = f("--out").ok_or("ltc: --out STEM is required")?;
    let ti = f("--ti").unwrap_or_else(|| "C:/gitProjects/mainpromo-ataxx/target/x86_64-pc-windows-gnu/release/titanium-cli.exe".into());
    let ms = n("--ms", 1000).max(20);
    let threads = n("--threads", 1).max(1) as usize;
    let min_stones = n("--min-stones", 40) as u32;
    let limit = n("--limit-games", u64::MAX) as usize;

    // every endgame position of every game, first occurrence only (same candidate rule as ti proof-lines)
    let mut cand: Vec<(usize, usize, Board)> = Vec::new(); // (game, ply, board)
    let mut seen: HashSet<u64> = HashSet::new();
    let mut games = 0usize;
    'files: for t in crate::proofline::list_tgams(&spec)? {
        for g in crate::gamedata::GameReader::open(&t)?.flatten() {
            if games >= limit {
                break 'files;
            }
            let sb = g.start();
            if sb.occ != Board::start().occ || sb.turn != Board::start().turn || sb.blockers != 0 {
                continue;
            }
            let Ok((plies, _)) = g.replay() else { continue };
            games += 1;
            for (i, p) in plies.iter().enumerate() {
                let b = p.board;
                if (b.occ[0] | b.occ[1]).count_ones() < min_stones || b.bz_over() || i >= 401 || !seen.insert(key(&b)) {
                    continue;
                }
                cand.push((games, i, b));
            }
        }
    }
    eprintln!("ltc: {games} games, {} positions (>= {min_stones} stones), titanium {ti}, {ms} ms, {threads} threads -> {out}.tsv", cand.len());

    let file = std::fs::File::create(format!("{out}.tsv")).map_err(|e| format!("{out}.tsv: {e}"))?;
    let w = Mutex::new(std::io::BufWriter::new(file));
    writeln!(
        w.lock().unwrap(),
        "game\tply\tocc0\tocc1\tturn\tstones\tscore\tdepth\tnodes\tms\tmove\tcode"
    )
    .map_err(|e| e.to_string())?;

    let stop_dir = std::path::Path::new(&out).parent().filter(|p| !p.as_os_str().is_empty());
    let stopped = std::sync::atomic::AtomicBool::new(false);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    let errs: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                if crate::stopctl::requested(stop_dir).is_some() {
                    stopped.store(true, Relaxed);
                    return;
                }
                let i = next.fetch_add(1, Relaxed);
                let Some((gi, ply, b)) = cand.get(i) else { return };
                let mut cmd = Command::new(&ti);
                cmd.arg("bestmove").arg(board_str(b)).arg("--time").arg(ms.to_string());
                let o = match cmd.output() {
                    Ok(o) => o,
                    Err(e) => {
                        errs.lock().unwrap().push(format!("{ti}: {e}"));
                        return;
                    }
                };
                let text = String::from_utf8_lossy(&o.stdout);
                let Some(line) = text.lines().find(|l| l.starts_with("bestmove ")) else {
                    errs.lock().unwrap().push(format!("no bestmove for game {gi} ply {ply}: {}", text.trim()));
                    return;
                };
                // bestmove <mv>  score <s>  depth <d>  nodes <n>  <ms> ms
                let t: Vec<&str> = line.split_whitespace().collect();
                let get = |k: &str| t.iter().position(|&x| x == k).and_then(|j| t.get(j + 1)).and_then(|v| v.parse::<i64>().ok());
                let mv = t.get(1).copied().unwrap_or("0000");
                let code = if mv == "pass" { 0 } else { b.parse_uai_move(mv).map(move_code).unwrap_or(0) };
                let stones = (b.occ[0] | b.occ[1]).count_ones();
                let msv = t.iter().position(|&x| x == "ms").and_then(|j| j.checked_sub(1)).and_then(|j| t.get(j)).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
                let rec = format!(
                    "{gi}\t{ply}\t{:016x}\t{:016x}\t{}\t{stones}\t{}\t{}\t{}\t{msv}\t{mv}\t{code}\n",
                    b.me(),
                    b.opp(),
                    b.turn,
                    get("score").unwrap_or(0),
                    get("depth").unwrap_or(0),
                    get("nodes").unwrap_or(0)
                );
                let mut w = w.lock().unwrap();
                if let Err(e) = w.write_all(rec.as_bytes()) {
                    drop(w);
                    errs.lock().unwrap().push(format!("write: {e}"));
                    return;
                }
                drop(w);
                let d = done.fetch_add(1, Relaxed) + 1;
                if d % 500 == 0 {
                    eprintln!("ltc: {d}/{} positions, {:.0}s", cand.len(), t0.elapsed().as_secs_f64());
                }
            });
        }
    });
    let _ = w.lock().unwrap().flush();
    let e = errs.into_inner().unwrap();
    if !e.is_empty() {
        return Err(format!("ltc: {} errors: {}", e.len(), e.join(" | ")));
    }
    if stopped.load(Relaxed) {
        eprintln!(
            "ltc: STOPPED cleanly by STOP/STOP_ALL after {} positions (flushed; {}s)",
            done.load(Relaxed),
            t0.elapsed().as_secs_f64() as u64
        );
        return Ok(());
    }
    eprintln!("ltc: done {} positions in {:.0}s", done.load(Relaxed), t0.elapsed().as_secs_f64());
    Ok(())
}


// ---------------------------------------------------------------- D1700: targets mode (hybrid Stage 2)

/// One parsed UAI `info depth` line.
#[derive(Clone)]
struct Info {
    depth: u32,
    cp: Option<i32>,
    mate: Option<i32>,
    nodes: u64,
    pv: Vec<String>,
}

struct Uai {
    child: std::process::Child,
    inp: std::process::ChildStdin,
    out: std::io::BufReader<std::process::ChildStdout>,
}

impl Uai {
    fn spawn(ti: &str) -> Result<Uai, String> {
        let mut child = Command::new(ti)
            // D2078: maximum-quality labels — the legacy serve labeling path also
            // runs with SmallNet child-bound skip disabled (LMR/NMP still active).
            .args(["serve", "--bz", "--no-smallnet-prune"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("{ti} serve: {e}"))?;
        let inp = child.stdin.take().ok_or("serve: no stdin")?;
        let out = std::io::BufReader::new(child.stdout.take().ok_or("serve: no stdout")?);
        let mut u = Uai { child, inp, out };
        u.send("uai\nisready\n")?;
        for _ in 0..8 {
            let mut l = String::new();
            let n = u.out.read_line(&mut l).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("serve: closed during handshake".into());
            }
            if l.trim() == "readyok" {
                return Ok(u);
            }
        }
        Err("serve: no readyok".into())
    }
    fn send(&mut self, s: &str) -> Result<(), String> {
        self.inp.write_all(s.as_bytes()).and_then(|_| self.inp.flush()).map_err(|e| e.to_string())
    }
    fn search(&mut self, fen: &str, ms: u64, nodes: Option<u64>) -> Result<(Vec<Info>, String, u128), String> {
        let t0 = std::time::Instant::now();
        let go = match nodes {
            Some(n) => format!("position fen {fen}\ngo nodes {n}\n"),
            None => format!("position fen {fen}\ngo movetime {ms}\n"),
        };
        self.send(&go)?;
        let mut infos: Vec<Info> = Vec::new();
        let mut best = String::new();
        loop {
            let mut line = String::new();
            let n = self.out.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("serve: closed during search".into());
            }
            let l = line.trim_end();
            if let Some(rest) = l.strip_prefix("bestmove ") {
                best = rest.split_whitespace().next().unwrap_or("").to_string();
                break;
            }
            if l.starts_with("info string bad position") {
                return Err(format!("{l} (fen {fen})"));
            }
            if l.starts_with("info depth") {
                infos.push(parse_info(l));
            }
        }
        Ok((infos, best, t0.elapsed().as_millis()))
    }
    fn quit(mut self) {
        let _ = self.send("quit\n");
        let _ = self.child.wait();
    }
}

fn parse_info(l: &str) -> Info {
    let t: Vec<&str> = l.split_whitespace().collect();
    let get = |k: &str| t.iter().position(|&x| x == k).and_then(|i| t.get(i + 1)).copied();
    let depth = get("depth").and_then(|v| v.parse().ok()).unwrap_or(0);
    let (mut cp, mut mate) = (None, None);
    match get("score") {
        Some("cp") => cp = get("cp").and_then(|v| v.parse().ok()),
        Some("mate") => mate = get("mate").and_then(|v| v.parse().ok()),
        _ => {}
    }
    let nodes = get("nodes").and_then(|v| v.parse().ok()).unwrap_or(0);
    let pv = t
        .iter()
        .position(|&x| x == "pv")
        .map(|i| t[i + 1..].iter().map(|s| s.to_string()).collect())
        .unwrap_or_default();
    Info { depth, cp, mate, nodes, pv }
}

/// D2112 (tightened GLM option): legacy serve-based labeling is experiment-only,
/// with one exemption — an explicit `--nodes` on a proof hunt (D22: `--pv-out` /
/// `--proof-out` present) keeps working without `--experiment`.
pub(crate) fn legacy_labeller_blocked(
    unsafe_fixed: Option<u64>,
    explicit_nodes: Option<u64>,
    proof_hunt: bool,
    exp: &Option<String>,
) -> bool {
    if exp.is_some() {
        return false;
    }
    if unsafe_fixed.is_some() {
        return true;
    }
    explicit_nodes.is_some() && !proof_hunt
}

pub(crate) fn resolve_targets_rootq_out(
    use_armd: bool,
    explicit_out: Option<String>,
    no_rootq: bool,
    exp: &Option<String>,
    out: &str,
) -> Result<Option<String>, String> {
    if no_rootq && exp.is_none() {
        return Err("ltc: --no-rootq disables root-Q sidecar emission on the standard path (LAWS D24b); pass --experiment NAME".into());
    }
    if no_rootq && explicit_out.is_some() {
        return Err("ltc: cannot pass both --no-rootq and --rootq-out".into());
    }
    if !use_armd {
        if explicit_out.is_some() {
            return Err("ltc: --rootq-out requires canonical armD mode (cannot mix root-Q with legacy fixed-node serve mode)".into());
        }
        return Ok(None);
    }
    if no_rootq {
        Ok(None)
    } else {
        Ok(Some(explicit_out.unwrap_or_else(|| format!("{out}.rootq.bin"))))
    }
}

fn run_targets(args: &[String]) -> Result<(), String> {
    let f = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let n = |k: &str, d: u64| -> u64 { f(k).and_then(|v| v.parse().ok()).unwrap_or(d) };
    let targets = f("--targets").ok_or("--targets FILE.tsv required")?;
    let out = f("--out").ok_or("ltc --targets needs --out STEM")?;
    let pv_out = f("--pv-out");
    let proof_out = f("--proof-out");
    let explicit_rootq_out = f("--rootq-out");
    // Phase 0: --tail is optional (None = no held-out guard; previously this needed
    // a dummy empty file). Val-tail protection still applies whenever --tail is given.
    let tail = f("--tail");
    // Phase 0 legacy-TSV acknowledgment: current queue/root TSVs carry no #ti-schema
    // header, so parsing stays lenient (column positions as documented). Pass
    // --legacy-schema to silence this note; a strict header check arrives with Phase 1.
    let legacy_schema = args.iter().any(|x| x == "--legacy-schema");
    if !legacy_schema {
        eprintln!("ltc: note: no #ti-schema header validation yet; parsing legacy column layout (pass --legacy-schema to silence)");
    }
    // Phase 0 preflight: fail fast on missing inputs / missing out ancestor dir
    // before the multi-GB parse, instead of dying after minutes of startup work.
    // Preflight is zero-write: the out dir itself is created here, on the real
    // execution path, only after preflight passes.
    if let Err(e) = ti_common::ticore::preflight_check(&[std::path::Path::new(&targets)], std::path::Path::new(&out)) {
        return Err(e);
    }
    if let Some(parent) = std::path::Path::new(&out).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("ltc: cannot create out dir {}: {e}", parent.display()))?;
        }
    }
    let ti = f("--ti").unwrap_or_else(|| {
        "C:/gitProjects/mainpromo-ataxx/target/x86_64-pc-windows-gnu/release/titanium-cli.exe".into()
    });
    let ms = n("--ms", 1000).max(20);
    let nodes_lim = f("--nodes").and_then(|v| v.parse::<u64>().ok()).filter(|&x| x > 0);
    let unsafe_fixed = f("--unsafe-fixed-nodes").and_then(|v| v.parse::<u64>().ok()).filter(|&x| x > 0);
    // WHY armD IS THE DEFAULT (DO NOT SIMPLIFY): same shared entry point as ti gen.
    // Legacy serve-based labeling runs ONLY on explicit opt-out: --unsafe-fixed-nodes N,
    // or an explicit --ms / --nodes / --tier / --pv-out (proof hunts and PV-subtree
    // extraction keep their exact legacy behavior).
    let use_armd = unsafe_fixed.is_none()
        && f("--ms").is_none()
        && nodes_lim.is_none()
        && f("--tier").is_none()
        && pv_out.is_none();
    let exp = crate::genguard::experiment(args);
    if legacy_labeller_blocked(unsafe_fixed, nodes_lim, pv_out.is_some() || proof_out.is_some(), &exp) {
        return Err("ltc: legacy serve-based labeling (--unsafe-fixed-nodes, or --nodes without proof-hunt flags) requires --experiment NAME (standard path always uses armD; D22 proof hunts pass --pv-out/--proof-out)".into());
    }
    let rootq_out_path = resolve_targets_rootq_out(
        use_armd,
        explicit_rootq_out,
        args.iter().any(|a| a == "--no-rootq"),
        &exp,
        &out,
    )?;
    if use_armd {
        eprintln!("ltc: label policy = armD greedy-regret (D24 default, shared with ti gen); to use the legacy serve path pass --unsafe-fixed-nodes N (or explicit --ms/--nodes/--tier/--pv-out)");
    } else {
        eprintln!("ltc: legacy serve-based labeling (explicit opt-out, NOT D24; never mix into armD datasets)");
    }
    let stc_only = match f("--tier").as_deref() {
        Some("stc") | Some("STC") => true,
        Some("ltc") | Some("LTC") => false,
        Some("auto") | None => nodes_lim.map_or(false, |nl| nl < 100_000) || (nodes_lim.is_none() && ms < 250),
        Some(other) => return Err(format!("ltc: invalid --tier {other} (expected stc|ltc|auto)")),
    };
    let root_tier = if stc_only { "STC" } else { "LTC" };
    let threads = n("--threads", 1).max(1) as usize;
    let limit = n("--limit", u64::MAX).min(usize::MAX as u64) as usize;
    let excl: HashSet<u64> = match f("--exclude") {
        Some(p) => {
            let mut s = HashSet::new();
            for part in p.split(',').map(str::trim).filter(|x| !x.is_empty()) {
                let txt = std::fs::read_to_string(part).map_err(|e| format!("{part}: {e}"))?;
                for l in txt.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    if let Ok(k) = u64::from_str_radix(l, 16) {
                        s.insert(k);
                    }
                }
            }
            eprintln!("ltc: {} exclusion keys from {p}", s.len());
            s
        }
        None => HashSet::new(),
    };
    let mut tailset: HashSet<u64> = HashSet::new();
    let mut taild4: HashSet<u64> = HashSet::new();
    let mut tail_desc = "none".to_string();
    if let Some(tail) = tail.as_deref() {
        let tailp = if tail.ends_with(".tdat") { tail.to_string() } else { format!("{tail}.tdat") };
        tail_desc = tailp.clone();
        let tb = std::fs::read(&tailp).map_err(|e| format!("{tailp}: {e}"))?;
        if tb.len() % 48 != 0 {
            return Err(format!("{tailp}: size {} is not a multiple of 48", tb.len()));
        }
        tailset = HashSet::with_capacity(tb.len() / 48);
        taild4 = HashSet::with_capacity(tb.len() / 48);
        for c in tb.chunks_exact(48) {
            let o0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
            let o1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
            let stm = c[40];
            let (me, opp) = if stm == 0 { (o0, o1) } else { (o1, o0) };
            tailset.insert(crate::gamedata::pos_key(me, opp, 0));
            taild4.insert(crate::gamedata::d4_key(o0, o1, stm));
        }
    }
    let txt = std::fs::read_to_string(&targets).map_err(|e| format!("{targets}: {e}"))?;
    let mut list: Vec<(u64, u64, u8, u32)> = Vec::new(); // occ0, occ1, turn, ply
    let mut keys: HashSet<u64> = HashSet::new();
    let (mut lines, mut dup, mut skipped_excl, mut skipped_done) = (0u64, 0u64, 0u64, 0u64);
    // D1700 hard rule: idempotent resume — {out}.done.keys holds every target already processed by an earlier
    // (possibly killed) run of this same --out; those targets are skipped before any search.
    let done_path = format!("{out}.done.keys");
    let done_set: HashSet<u64> = match std::fs::read_to_string(&done_path) {
        Ok(t) => t.lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()).collect(),
        Err(_) => HashSet::new(),
    };
    let resume = !done_set.is_empty();
    for line in txt.lines().skip(1) {
        if list.len() >= limit {
            break;
        }
        let c: Vec<&str> = line.split('\t').collect();
        let (o0_s, o1_s, turn_s, ply_s) = if c.len() >= 8 && c[6] == "drop" {
            (c[0], c[1], c[5], c[3])
        } else if c.len() >= 4 && u64::from_str_radix(c[0].trim(), 16).is_ok() {
            (c[0], c[1], c[2], c[3])
        } else {
            continue;
        };
        let (Ok(o0), Ok(o1), Ok(turn)) = (
            u64::from_str_radix(o0_s.trim(), 16),
            u64::from_str_radix(o1_s.trim(), 16),
            turn_s.trim().parse::<u8>(),
        ) else {
            continue;
        };
        lines += 1;
        let k = crate::gamedata::pos_key(o0, o1, 0);
        let dk = crate::gamedata::d4_key(o0, o1, turn);
        if excl.contains(&k) || excl.contains(&dk) {
            skipped_excl += 1;
            continue;
        }
        if done_set.contains(&k) {
            skipped_done += 1;
            continue;
        }
        if !keys.insert(k) {
            dup += 1;
            continue;
        }
        list.push((o0, o1, turn, ply_s.trim().parse().unwrap_or(0)));
    }
    let hits = list
        .iter()
        .filter(|&&(o0, o1, turn, _)| {
            let (me, opp) = if turn == 0 { (o0, o1) } else { (o1, o0) };
            tailset.contains(&crate::gamedata::pos_key(me, opp, 0))
                || taild4.contains(&crate::gamedata::d4_key(me, opp, turn))
        })
        .count();
    if hits > 0 {
        return Err(format!(
            "{hits} of {} target positions are in the held-out tail {tail_desc}; refusing (nothing written)",
            list.len()
        ));
    }
    let budget_desc = match nodes_lim {
        Some(n) => format!("{n} nodes [tier={root_tier}]"),
        None => format!("{ms} ms [tier={root_tier}]"),
    };
    let tail_msg = if tail.is_some() { "0 in the tail" } else { "no tail" };
    eprintln!(
        "ltc: {} drop targets ({} read, {} duplicate, {} excluded as already labelled, {}) | {budget_desc} | {threads} threads -> {out}.tsv",
        list.len(),
        lines,
        dup,
        skipped_excl,
        tail_msg
    );
    let stop_dir = std::path::Path::new(&out).parent().filter(|p| !p.as_os_str().is_empty());
    let stopped = std::sync::atomic::AtomicBool::new(false);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let n_mate = AtomicUsize::new(0);
    let n_unconf = AtomicUsize::new(0);
    let n_cp = AtomicUsize::new(0);
    let n_ltc = AtomicUsize::new(0);
    let n_ltc2 = AtomicUsize::new(0);
    let n_stc = AtomicUsize::new(0);
    // armD path counters (D24): too-easy skips have no legacy bucket; node sum + reason
    // histogram prove the shared entry point behaves identically to ti gen.
    let n_skip = AtomicUsize::new(0);
    let n_rq_frames = AtomicUsize::new(0);
    let n_rq_poison = AtomicUsize::new(0);
    let n_armd_nodes = AtomicU64::new(0);
    let armd_reasons: Mutex<std::collections::HashMap<String, u64>> = Mutex::new(std::collections::HashMap::new());
    let errs: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let last_flush = Mutex::new(std::time::Instant::now());
    // D1700: incremental outputs — a crash or kill loses at most ~500 targets, never a multi-hour run
    const ROOT_HEADER: &[u8] = b"game\tply\tocc0\tocc1\tturn\tstones\tscore\tdepth\tnodes\tms\tmove\tcode\ttier\n";
    // D24: armD root rows carry the label reason + keep decision + the discarded
    // post-spike point (D1948 probe hook, "-" unless an R3 rollback fired). Appended
    // AFTER tier so ti data ltc-merge, which indexes cols 2,3,6,8,12 from the left, reads them unchanged.
    const ARM_ROOT_HEADER: &[u8] = b"game\tply\tocc0\tocc1\tturn\tstones\tscore\tdepth\tnodes\tms\tmove\tcode\ttier\treason\tdecision\trolled_from\n";
    const PV_HEADER: &[u8] = b"root\troot_ply\tply\tocc0\tocc1\tturn\tstones\tscore\trem_depth\ttag\troot_depth\tmove\n";
    let root_path = format!("{out}.tsv");
    let open = |p: &str| -> Result<std::fs::File, String> {
        let r = if resume {
            std::fs::OpenOptions::new().append(true).create(true).open(p)
        } else {
            std::fs::File::create(p)
        };
        r.map_err(|e| format!("{p}: {e}"))
    };
    let root_out = Mutex::new(std::io::BufWriter::new(open(&root_path)?));
    if !resume {
        // armD and legacy rows have different widths (armD appends reason+decision);
        // the path is fixed by flags so a resume always extends the same schema.
        root_out.lock().unwrap().write_all(if use_armd { ARM_ROOT_HEADER } else { ROOT_HEADER }).map_err(|e| e.to_string())?;
    } else {
        // H3 guard (D24): never append 15-col armD rows onto a 13-col legacy file or
        // vice versa — a mixed file silently breaks ltc-merge column indexing and the
        // canary join. The schema is fixed by flags, so any mismatch is a hard abort.
        if let Ok(txt) = std::fs::read_to_string(&root_path) {
            if let Some(first) = txt.lines().next().filter(|l| !l.is_empty()) {
                let file_is_armd = first.split('\t').count() >= 15;
                if file_is_armd != use_armd {
                    return Err(format!("ltc: --out {root_path} holds {} rows but this run labels with {} (refusing to mix 13-col legacy and 15-col armD schemas in one file; resume with matching flags or use a fresh --out)", if file_is_armd { "armD 15-col" } else { "legacy 13-col" }, if use_armd { "armD" } else { "legacy" }));
                }
            }
        }
    }
    let pv_writer: Option<Mutex<std::io::BufWriter<std::fs::File>>> = match &pv_out {
        Some(po) => {
            let p = format!("{po}.tsv");
            let mut w = std::io::BufWriter::new(open(&p)?);
            if !resume {
                w.write_all(PV_HEADER).map_err(|e| e.to_string())?;
            }
            Some(Mutex::new(w))
        }
        None => None,
    };
    let proof_path = proof_out
        .as_ref()
        .map(|po| if po.ends_with(".tdat") { po.clone() } else { format!("{po}.tiproof.tdat") });
    let proof_writer: Option<Mutex<std::io::BufWriter<std::fs::File>>> = match &proof_path {
        Some(p) => Some(Mutex::new(std::io::BufWriter::new(open(p)?))),
        None => None,
    };
    let rootq_writer: Option<Mutex<std::io::BufWriter<std::fs::File>>> = match &rootq_out_path {
        Some(p) => Some(Mutex::new(std::io::BufWriter::with_capacity(1 << 20, open(p)?))),
        None => None,
    };
    let done_out = Mutex::new(std::io::BufWriter::new(
        std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&done_path)
            .map_err(|e| format!("{done_path}: {e}"))?,
    ));
    // LAWS A16: no staging Vec — every finished row is written to its BufWriter immediately; flush <=30 s
    // LAWS A15/A16: results first, done.keys LAST. `sync` = also force page-cache -> SSD (power-loss safe).
    let flush = |sync: bool| -> Result<(), String> {
        {
            let mut w = root_out.lock().unwrap();
            w.flush().map_err(|e| e.to_string())?;
            if sync {
                w.get_ref().sync_data().map_err(|e| e.to_string())?;
            }
        }
        if let Some(w) = &pv_writer {
            let mut w = w.lock().unwrap();
            w.flush().map_err(|e| e.to_string())?;
            if sync {
                w.get_ref().sync_data().map_err(|e| e.to_string())?;
            }
        }
        if let Some(w) = &proof_writer {
            let mut w = w.lock().unwrap();
            w.flush().map_err(|e| e.to_string())?;
            if sync {
                w.get_ref().sync_data().map_err(|e| e.to_string())?;
            }
        }
        if let Some(w) = &rootq_writer {
            let mut w = w.lock().unwrap();
            w.flush().map_err(|e| e.to_string())?;
            if sync {
                w.get_ref().sync_data().map_err(|e| e.to_string())?;
            }
        }
        // done.keys only after the data it certifies is durable: a crash here re-runs a target, never skips one
        {
            let mut w = done_out.lock().unwrap();
            w.flush().map_err(|e| e.to_string())?;
            if sync {
                w.get_ref().sync_data().map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    };
    let flush_step = if nodes_lim.is_some() { 5000 } else { 500 };
    let print_step = if nodes_lim.is_some() { 2000 } else { 100 };
    let maybe_flush = |d: usize| {
        let due = {
            let mut lf = last_flush.lock().unwrap();
            if lf.elapsed().as_secs() >= 30 {
                *lf = std::time::Instant::now();
                true
            } else {
                false
            }
        };
        if due || d % flush_step == 0 {
            if let Err(e) = flush(true) {
                errs.lock().unwrap().push(format!("flush: {e}"));
            }
        }
    };
    let t0 = std::time::Instant::now();
    let nn: &'static titanium::nnue::Nnue = titanium::nnue::Nnue::bundled_static();
    // D2078 + D2180 + D2391: canonical SmallNet child-prune OFF, pinned label knobs, cold-TT + hot-EvalCache.
    if use_armd {
        crate::armlabel::init_label_process("ltc")?;
    }
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                // WHY a dedicated in-process searcher (DO NOT SIMPLIFY): armD labels must come
                // from the SAME code path as ti gen — an external serve binary cannot guarantee
                // bit-identical iteration boundaries (D24 canary requirement).
                let mut label_se = if use_armd {
                    let ltb = n("--label-tt-bits", crate::armlabel::LABEL_TT_BITS as u64).clamp(10, 25) as usize;
                    Some(crate::armlabel::new_label_searcher(Some(nn), ltb))
                } else {
                    None
                };
                let mut u: Option<Uai> = None;
                if !use_armd {
                    match Uai::spawn(&ti) {
                        Ok(x) => {
                            u = Some(x);
                        }
                        Err(e) => {
                            errs.lock().unwrap().push(e);
                            return;
                        }
                    }
                }
                loop {
                    if crate::stopctl::requested(stop_dir).is_some() {
                        stopped.store(true, Relaxed);
                        break;
                    }
                    let i = next.fetch_add(1, Relaxed);
                    let Some(&(o0, o1, turn, ply)) = list.get(i) else { break };
                    let tk = crate::gamedata::pos_key(o0, o1, 0);
                    let me = if turn == 0 { o0 } else { o1 };
                    let opp = if turn == 0 { o1 } else { o0 };
                    if use_armd {
                        // WHY this branch (DO NOT SIMPLIFY — D24 canary requirement): the SAME
                        // shared label_position entry point as ti gen, in-process on a warm TT.
                        // Input contract: TSV o0/o1 are mover-relative (me,opp) — the legacy
                        // convention — while label_position takes ABSOLUTE (black,white) colors,
                        // so convert (no-op for turn==0; color-correct for turn==1, where the
                        // legacy serve path searched the color-swapped isomorphic position).
                        // Identical (absolute,turn) triples in gen and ltc give bit-identical
                        // labels; the canary (fixed batch, per-side breakdown) proves it.
                        // armD labels are ROOT-ONLY: no pv.tsv rows on this path (PV harvesting
                        // stays with the proof pipeline and its own searcher). Proof mates go
                        // to the .tiproof rec in the same 48B layout as legacy; poison and
                        // too-easy rows are certified in done.keys but never trained on.
                        use crate::armlabel::LabelUse;
                        let (abs0, abs1) = if turn == 0 { (o0, o1) } else { (o1, o0) };
                        let se = label_se.as_mut().expect("armD searcher");
                        let lt0 = std::time::Instant::now();
                        let lab = crate::armlabel::label_position_ply(se, nn, abs0, abs1, turn, ply as u32);
                        let ms_taken = lt0.elapsed().as_millis() as u64;
                        n_armd_nodes.fetch_add(lab.nodes, Relaxed);
                        *armd_reasons.lock().unwrap().entry(lab.reason.to_string()).or_insert(0) += 1;
                        let certify = |errs: &Mutex<Vec<String>>, done_out: &Mutex<std::io::BufWriter<std::fs::File>>, tk: u64, done: &AtomicUsize| {
                            if let Err(e) = done_out.lock().unwrap().write_all(format!("{tk:016x}\n").as_bytes()) {
                                errs.lock().unwrap().push(format!("done write: {e}"));
                            }
                            let d = done.fetch_add(1, Relaxed) + 1;
                            maybe_flush(d);
                        };
                        match lab.use_ {
                            LabelUse::ProvenMate => {
                                let mut rec = [0u8; 48];
                                rec[0..8].copy_from_slice(&me.to_le_bytes());
                                rec[8..16].copy_from_slice(&opp.to_le_bytes());
                                rec[16..20].copy_from_slice(&(if lab.score > 0 { 1.0f32 } else { 0.0f32 }).to_le_bytes());
                                rec[20..24].copy_from_slice(&(lab.score as f32).to_le_bytes());
                                rec[24..28].copy_from_slice(&1.0f32.to_le_bytes());
                                rec[40] = turn;
                                rec[42] = 6;
                                rec[43] = 6;
                                if let Some(w) = &proof_writer {
                                    if let Err(e) = w.lock().unwrap().write_all(&rec) {
                                        errs.lock().unwrap().push(format!("proof write: {e}"));
                                    }
                                }
                                n_mate.fetch_add(1, Relaxed);
                                certify(&errs, &done_out, tk, &done);
                                continue;
                            }
                            LabelUse::DropPoison => {
                                n_unconf.fetch_add(1, Relaxed);
                                certify(&errs, &done_out, tk, &done);
                                continue;
                            }
                            LabelUse::SkipTooEasy => {
                                n_skip.fetch_add(1, Relaxed);
                                certify(&errs, &done_out, tk, &done);
                                continue;
                            }
                            LabelUse::Keep => {}
                        }
                        n_cp.fetch_add(1, Relaxed);
                        let (mv_s, code) = match lab.best {
                            Some(m) => (uai(m), move_code(m)),
                            None => ("0000".to_string(), 0),
                        };
                        let stones = (o0 | o1).count_ones();
                        let rf = lab.rolled_from.map(|(rd, rs)| format!("d{rd}:{rs}")).unwrap_or_else(|| "-".to_string());
                        {
                            let line = format!(
                                "{i}\t{ply}\t{o0:016x}\t{o1:016x}\t{turn}\t{stones}\t{}\t{}\t{}\t{ms_taken}\t{mv_s}\t{code}\tARMD\t{}\tkeep\t{rf}\n",
                                lab.score, lab.depth, lab.nodes, lab.reason
                            );
                            if let Err(e) = root_out.lock().unwrap().write_all(line.as_bytes()) {
                                errs.lock().unwrap().push(format!("root write: {e}"));
                            }
                        }
                        if let Some(rw) = &rootq_writer {
                            let b_abs = Board::from_occ(abs0, abs1, 0, turn);
                            // Harvest rootQ natively from `lab.root_scores` (0 extra nodes searched; no position pruning).
                            match crate::armlabel::rootq_from_label(&lab, &b_abs, &b_abs) {
                                Some(frame) => {
                                    if let Err(e) = rw.lock().unwrap().write_all(&frame) {
                                        errs.lock().unwrap().push(format!("rootq write: {e}"));
                                    } else {
                                        n_rq_frames.fetch_add(1, Relaxed);
                                    }
                                }
                                None => {
                                    n_rq_poison.fetch_add(1, Relaxed);
                                }
                            }
                        }
                        if let Err(e) = done_out.lock().unwrap().write_all(format!("{tk:016x}\n").as_bytes()) {
                            errs.lock().unwrap().push(format!("done write: {e}"));
                        }
                        let d = done.fetch_add(1, Relaxed) + 1;
                        if d % print_step == 0 {
                            eprintln!("ltc: {d}/{} targets, {:.0}s", list.len(), t0.elapsed().as_secs_f64());
                        }
                        maybe_flush(d);
                        continue;
                    }
                    let b = Board::from_occ(me, opp, 0, turn);
                    let fen = b.to_ataxx_fen();
                    let (infos, best, ms_taken) = match u.as_mut().expect("serve handle").search(&fen, ms, nodes_lim) {
                        Ok(x) => x,
                        Err(e) => {
                            errs.lock().unwrap().push(format!("target {i}: {e}"));
                            done.fetch_add(1, Relaxed);
                            continue;
                        }
                    };
                    let mut by: std::collections::BTreeMap<u32, Info> = Default::default();
                    for inf in infos {
                        by.insert(inf.depth, inf);
                    }
                    let mut it = by.values().rev();
                    let last = it.next().cloned();
                    let prev = it.next().cloned();
                    let Some(last) = last else {
                        if best == "0000" {
                            if let Err(e) = done_out.lock().unwrap().write_all(format!("{tk:016x}\n").as_bytes()) {
                                errs.lock().unwrap().push(format!("done write: {e}"));
                            }
                            let d = done.fetch_add(1, Relaxed) + 1;
                            maybe_flush(d);
                        } else {
                            errs.lock().unwrap().push(format!("target {i}: no info line (best={best})"));
                            done.fetch_add(1, Relaxed);
                        }
                        continue;
                    };
                    if let Some(m) = last.mate {
                        let confirmed = prev
                            .as_ref()
                            .and_then(|p| p.mate)
                            .map(|pm| pm.signum() == m.signum())
                            .unwrap_or(false);
                        if confirmed {
                            let plies = 2 * m.abs() - 1;
                            let raw = m.signum() * (MATE - plies);
                            let mut rec = [0u8; 48];
                            rec[0..8].copy_from_slice(&me.to_le_bytes());
                            rec[8..16].copy_from_slice(&opp.to_le_bytes());
                            rec[16..20].copy_from_slice(&(if m > 0 { 1.0f32 } else { 0.0f32 }).to_le_bytes());
                            rec[20..24].copy_from_slice(&(raw as f32).to_le_bytes());
                            rec[24..28].copy_from_slice(&1.0f32.to_le_bytes());
                            rec[40] = turn;
                            rec[42] = 6;
                            rec[43] = 6;
                            if let Some(w) = &proof_writer {
                                if let Err(e) = w.lock().unwrap().write_all(&rec) {
                                    errs.lock().unwrap().push(format!("proof write: {e}"));
                                }
                            }
                            n_mate.fetch_add(1, Relaxed);
                        } else {
                            n_unconf.fetch_add(1, Relaxed);
                        }
                        if let Err(e) = done_out.lock().unwrap().write_all(format!("{tk:016x}\n").as_bytes()) {
                            errs.lock().unwrap().push(format!("done write: {e}"));
                        }
                        let d = done.fetch_add(1, Relaxed) + 1;
                        maybe_flush(d);
                        continue;
                    }
                    let Some(cp) = last.cp else {
                        let d = done.fetch_add(1, Relaxed) + 1;
                        maybe_flush(d);
                        continue;
                    };
                    n_cp.fetch_add(1, Relaxed);
                    let mv = last.pv.first().cloned().unwrap_or_else(|| best.clone());
                    let code = b.parse_uai_move(&mv).map(move_code).unwrap_or(0);
                    let stones = (b.occ[0] | b.occ[1]).count_ones();
                    {
                        let line = format!(
                            "{i}\t{ply}\t{o0:016x}\t{o1:016x}\t{turn}\t{stones}\t{cp}\t{}\t{}\t{ms_taken}\t{mv}\t{code}\t{root_tier}\n",
                            last.depth, last.nodes
                        );
                        if let Err(e) = root_out.lock().unwrap().write_all(line.as_bytes()) {
                            errs.lock().unwrap().push(format!("root write: {e}"));
                        }
                    }
                    let depth = last.depth;
                    let mut cb = b;
                    for (kk, tok) in last.pv.iter().enumerate() {
                        let k = (kk + 1) as u32;
                        let Some(m) = cb.parse_uai_move(tok) else { break };
                        cb = cb.make_uai(m);
                        if k > depth {
                            break;
                        }
                        let rem = depth - k;
                        let tag = if stc_only {
                            if rem >= 5 { "STC" } else { continue }
                        } else if k <= 4 && rem >= 8 {
                            "LTC"
                        } else if rem >= 8 {
                            "LTC2"
                        } else if (5..=7).contains(&rem) {
                            "STC"
                        } else {
                            continue;
                        };
                        let val = if k % 2 == 1 { -cp } else { cp };
                        if let Some(w) = &pv_writer {
                            let line = format!(
                                "{i}\t{ply}\t{k}\t{:016x}\t{:016x}\t{}\t{}\t{val}\t{rem}\t{tag}\t{depth}\t{tok}\n",
                                cb.me(),
                                cb.opp(),
                                cb.turn,
                                (cb.occ[0] | cb.occ[1]).count_ones()
                            );
                            if let Err(e) = w.lock().unwrap().write_all(line.as_bytes()) {
                                errs.lock().unwrap().push(format!("pv write: {e}"));
                            }
                        }
                        if tag == "LTC" {
                            n_ltc.fetch_add(1, Relaxed);
                        } else if tag == "LTC2" {
                            n_ltc2.fetch_add(1, Relaxed);
                        } else {
                            n_stc.fetch_add(1, Relaxed);
                        }
                    }
                    if let Err(e) = done_out.lock().unwrap().write_all(format!("{tk:016x}\n").as_bytes()) {
                        errs.lock().unwrap().push(format!("done write: {e}"));
                    }
                    let d = done.fetch_add(1, Relaxed) + 1;
                    if d % print_step == 0 {
                        eprintln!("ltc: {d}/{} targets, {:.0}s", list.len(), t0.elapsed().as_secs_f64());
                    }
                    maybe_flush(d);
                }
                if let Some(x) = u {
                    x.quit();
                }
            });
        }
    });
    flush(true).map_err(|e| format!("flush: {e}"))?;
    let errs = errs.into_inner().unwrap();
    if let Some(p) = &proof_path {
        eprintln!("ltc: {} confirmed mates -> {p}", n_mate.load(Relaxed));
    }
    if stopped.load(Relaxed) {
        eprintln!(
            "ltc: STOPPED cleanly by STOP/STOP_ALL after {} targets (flushed + synced; resume with same --out)",
            done.load(Relaxed)
        );
    }
    eprintln!(
        "ltc: done {} targets in {:.0}s | cp roots {} | confirmed mates {} | unconfirmed mates {} | PV LTC {} LTC2 {} STC {} | errors {}",
        list.len(),
        t0.elapsed().as_secs_f64(),
        n_cp.load(Relaxed),
        n_mate.load(Relaxed),
        n_unconf.load(Relaxed),
        n_ltc.load(Relaxed),
        n_ltc2.load(Relaxed),
        n_stc.load(Relaxed),
        errs.len()
    );
    if use_armd {
        // D24 canary numbers: reason mix (compare vs the ~48.9% R1 reference) + throughput.
        let total = (n_cp.load(Relaxed) + n_mate.load(Relaxed) + n_unconf.load(Relaxed) + n_skip.load(Relaxed)).max(1) as f64;
        let mut rs: Vec<(String, u64)> = armd_reasons.into_inner().unwrap().into_iter().collect();
        rs.sort_by(|a, b| b.1.cmp(&a.1));
        eprintln!(
            "ltc armD: {} kept, {} proven mates, {} poison-dropped, {} too-easy-skipped | mean {:.0} nodes/label | reasons: {}",
            n_cp.load(Relaxed),
            n_mate.load(Relaxed),
            n_unconf.load(Relaxed),
            n_skip.load(Relaxed),
            n_armd_nodes.load(Relaxed) as f64 / total,
            rs.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
        );
        if rootq_writer.is_some() {
            eprintln!("ltc rootQ: {} frames written, {} poison-dropped", n_rq_frames.load(Relaxed), n_rq_poison.load(Relaxed));
        }
    }
    if !errs.is_empty() {
        return Err(format!(
            "ltc: {} errors: {}",
            errs.len(),
            errs.iter().take(5).cloned().collect::<Vec<_>>().join(" | ")
        ));
    }
    Ok(())
}

#[cfg(test)]
mod gating_tests {
    use super::{legacy_labeller_blocked, resolve_targets_rootq_out};
    #[test]
    fn unsafe_fixed_always_needs_experiment() {
        assert!(legacy_labeller_blocked(Some(5000), None, false, &None));
        assert!(legacy_labeller_blocked(Some(5000), None, true, &None));
        assert!(!legacy_labeller_blocked(Some(5000), None, false, &Some("x".into())));
    }
    #[test]
    fn bare_nodes_needs_experiment_without_proof_flags() {
        assert!(legacy_labeller_blocked(None, Some(100_000), false, &None));
        assert!(!legacy_labeller_blocked(None, Some(100_000), false, &Some("x".into())));
    }
    #[test]
    fn nodes_with_proof_flags_passes_without_experiment() {
        // D22 proof hunts: --nodes + --pv-out/--proof-out keep working.
        assert!(!legacy_labeller_blocked(None, Some(100_000), true, &None));
        assert!(!legacy_labeller_blocked(None, None, false, &None));
    }
    #[test]
    fn targets_rootq_out_enforced_on_standard_path() {
        assert_eq!(
            resolve_targets_rootq_out(true, None, false, &None, "stem").unwrap(),
            Some("stem.rootq.bin".into())
        );
        let err = resolve_targets_rootq_out(true, None, true, &None, "stem").unwrap_err();
        assert!(err.contains("--no-rootq"), "got: {err}");
        assert_eq!(
            resolve_targets_rootq_out(true, None, true, &Some("exp".into()), "stem").unwrap(),
            None
        );
        let err_leg = resolve_targets_rootq_out(false, Some("x.rootq.bin".into()), false, &None, "stem").unwrap_err();
        assert!(err_leg.contains("--rootq-out"), "got: {err_leg}");
        assert_eq!(resolve_targets_rootq_out(false, None, false, &None, "stem").unwrap(), None);
    }
}
