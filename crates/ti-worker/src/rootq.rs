//! Root-Q labeler (D2380): for each (parent -> child) transition from a `.tdat` +
//! `.chains`, score every unique resulting move at the CHILD position with frozen
//! t5b4p_routea via serve searches (clones deduped by resulting board), emitting
//! rootq.bin frames: parent occs/turn, child occs/turn, [(packed12 move, Q cp stm-of-child negated to parent POV)].
//! ~12% of chain-start rows also emit full-refresh fallback frames (parent := child).
//! Usage: ti train root-q --tdat <stem> --exe <titanium-cli> --net-args "--network <tnn>"
//!        --out <rootq.bin> [--nodes 1200] [--threads 8] [--max-pos N] [--resume]

use std::collections::HashSet;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use titanium::Board;

/// libataxx FEN matching `titanium::Board::to_ataxx_fen` (parsed by `serve`).
fn board_str(b: &Board) -> String {
    let mut rows = Vec::with_capacity(7);
    for r in 0..7 {
        let mut row = String::with_capacity(7);
        let mut gap = 0u32;
        for f in 0..7 {
            let bit = 1u64 << (r * 7 + f);
            let c = if b.blockers & bit != 0 {
                if gap > 0 { row.push_str(&gap.to_string()); gap = 0; }
                '#'
            } else if b.occ[0] & bit != 0 {
                if gap > 0 { row.push_str(&gap.to_string()); gap = 0; }
                'x'
            } else if b.occ[1] & bit != 0 {
                if gap > 0 { row.push_str(&gap.to_string()); gap = 0; }
                'o'
            } else {
                gap += 1;
                continue;
            };
            row.push(c);
        }
        if gap > 0 {
            row.push_str(&gap.to_string());
        }
        rows.push(row);
    }
    format!("{} {} 0 1", rows.join("/"), if b.turn == 0 { 'x' } else { 'o' })
}

struct Uai {
    child: Child,
    inp: ChildStdin,
    out: BufReader<ChildStdout>,
}

impl Uai {
    fn spawn(exe: &str, extra: &[String]) -> Result<Uai, String> {
        let mut cmd = Command::new(exe);
        cmd.arg("serve").arg("--bz").arg("--no-smallnet-prune");
        for a in extra {
            cmd.arg(a);
        }
        cmd.stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null());
        let mut child = cmd.spawn().map_err(|e| format!("{exe} serve: {e}"))?;
        let inp = child.stdin.take().ok_or("serve: no stdin")?;
        let out = BufReader::new(child.stdout.take().ok_or("serve: no stdout")?);
        let mut u = Uai { child, inp, out };
        u.send("uai\nisready\n")?;
        for _ in 0..16 {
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
    /// Search board `b` at fixed nodes; returns score cp from b's side-to-move POV.
    fn score(&mut self, b: &Board, nodes: u64) -> Result<i32, String> {
        self.send(&format!("position fen {}\ngo nodes {nodes}\n", board_str(b)))?;
        let mut last_cp: Option<i32> = None;
        loop {
            let mut line = String::new();
            let n = self.out.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("serve: closed during search".into());
            }
            let l = line.trim_end();
            if l.starts_with("bestmove ") {
                break;
            }
            if l.starts_with("info depth") {
                let t: Vec<&str> = l.split_whitespace().collect();
                if let Some(i) = t.iter().position(|x| *x == "cp") {
                    last_cp = t.get(i + 1).and_then(|v| v.parse().ok());
                } else if let Some(i) = t.iter().position(|x| *x == "mate") {
                    if let Some(m) = t.get(i + 1).and_then(|v| v.parse::<i32>().ok()) {
                        last_cp = Some(if m > 0 { 29000 - m.min(1000) } else { -29000 - m.max(-1000) });
                    }
                }
            }
        }
        last_cp.ok_or_else(|| "serve: no score in search".to_string())
    }
    fn quit(mut self) {
        let _ = self.send("quit\n");
        let _ = self.child.wait();
    }
}

struct Job {
    p0: u64,
    p1: u64,
    pt: u8,
    c0: u64,
    c1: u64,
    ct: u8,
    fallback: bool,
}

fn frame_bytes(j: &Job, moves: &[(u16, i16)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(40 + moves.len() * 4);
    body.extend_from_slice(&j.p0.to_le_bytes());
    body.extend_from_slice(&j.p1.to_le_bytes());
    body.extend_from_slice(&j.c0.to_le_bytes());
    body.extend_from_slice(&j.c1.to_le_bytes());
    body.push(j.pt);
    body.push(j.ct);
    body.extend_from_slice(&(moves.len() as u16).to_le_bytes());
    for &(m, q) in moves {
        body.extend_from_slice(&m.to_le_bytes());
        body.extend_from_slice(&q.to_le_bytes());
    }
    while body.len() % 4 != 0 {
        body.push(0);
    }
    let mut out = Vec::with_capacity(body.len() + 4);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let tdat_stem = f("--tdat").ok_or("--tdat <stem> required")?;
    let exe = f("--exe").ok_or("--exe <titanium-cli> required")?;
    let out_path = f("--out").ok_or("--out <rootq.bin> required")?;
    let net_args: Vec<String> = f("--net-args").map(|s| s.split_whitespace().map(|x| x.to_string()).collect()).unwrap_or_default();
    let nodes: u64 = crate::flag_u64(args, "--nodes").unwrap_or(1200);
    let threads: usize = crate::flag_u64(args, "--threads").unwrap_or(8) as usize;
    let max_pos: usize = crate::flag_u64(args, "--max-pos").unwrap_or(u64::MAX) as usize;
    let resume = args.iter().any(|a| a == "--resume");
    let tdat_path = if tdat_stem.ends_with(".tdat") { tdat_stem.clone() } else { format!("{tdat_stem}.tdat") };
    let chains_path = format!("{}.chains", tdat_stem.trim_end_matches(".tdat"));
    // load rows (occ0, occ1, stm) streaming
    let mut rd = std::fs::File::open(&tdat_path).map_err(|e| format!("{tdat_path}: {e}"))?;
    let total = (rd.metadata().map_err(|e| e.to_string())?.len() / 48) as usize;
    let (_hdr, chains) = if std::path::Path::new(&chains_path).exists() {
        crate::gamedata::read_chains(&chains_path)?
    } else {
        (0, vec![])
    };
    eprintln!("[rootq] {total} rows, {} chains from {tdat_path}", chains.len());
    // build jobs: transitions within chains + fallback at chain starts (~1/len mix target 12% handled by caller choice of --fallback-every)
    let fallback_every: usize = crate::flag_u64(args, "--fallback-every").unwrap_or(8) as usize;
    let shard_idx: usize = crate::flag_u64(args, "--shard-idx").unwrap_or(0) as usize;
    let shard_count: usize = crate::flag_u64(args, "--shard-count").unwrap_or(1).max(1) as usize;
    let mut jobs: Vec<Job> = Vec::new();
    let mut buf = vec![0u8; 48 * 65536];
    let mut rows: Vec<(u64, u64, u8)> = Vec::with_capacity(total.min(4_000_000));
    {
        let mut left = total;
        let mut f = &mut rd;
        while left > 0 {
            let n = left.min(65536);
            f.read_exact(&mut buf[..n * 48]).map_err(|e| e.to_string())?;
            for c in buf[..n * 48].chunks_exact(48) {
                rows.push((
                    u64::from_le_bytes(c[0..8].try_into().unwrap()),
                    u64::from_le_bytes(c[8..16].try_into().unwrap()),
                    c[40],
                ));
            }
            left -= n;
            if rows.len() >= max_pos + 65536 {
                break;
            }
        }
    }
    let mut push_job = |jobs: &mut Vec<Job>, pi: usize, ci: usize, fallback: bool| {
        let (p0, p1, pt) = if fallback { rows[ci] } else { rows[pi] };
        let (c0, c1, ct) = rows[ci];
        jobs.push(Job { p0, p1, pt, c0, c1, ct, fallback });
    };
    if chains.is_empty() {
        for i in 0..rows.len().min(max_pos) {
            push_job(&mut jobs, i, i, true);
        }
    } else {
        'outer: for (ci, ch) in chains.iter().enumerate() {
            if ci % shard_count != shard_idx {
                continue;
            }
            let start = ch.start as usize;
            let len = ch.len as usize;
            for k in 0..len {
                let idx = start + k;
                if idx >= rows.len() {
                    break 'outer;
                }
                if k == 0 {
                    if jobs.len() % fallback_every.max(1) == 0 {
                        push_job(&mut jobs, idx, idx, true);
                    }
                } else {
                    push_job(&mut jobs, idx - 1, idx, false);
                }
                if jobs.len() >= max_pos {
                    break 'outer;
                }
            }
        }
    }
    // Stratification (D2382): skip trivial endgames / low-branching positions where
    // ordering barely matters; spend the node budget where tree size is decided.
    let min_empties: usize = crate::flag_u64(args, "--min-empties").unwrap_or(10) as usize;
    let min_moves: usize = crate::flag_u64(args, "--min-moves").unwrap_or(12) as usize;
    let before = jobs.len();
    jobs.retain(|j| {
        let empties = 49 - (j.c0 | j.c1).count_ones() as usize;
        if empties < min_empties {
            return false;
        }
        let b = Board::from_occ(j.c0, j.c1, 0, j.ct);
        let mut seen: HashSet<(u64, u64)> = HashSet::new();
        for m in b.legal_moves().iter() {
            if m.is_pass() {
                continue;
            }
            let nc = b.make(m);
            seen.insert((nc.occ[0], nc.occ[1]));
        }
        seen.len() >= min_moves
    });
    eprintln!("[rootq] stratified: {} jobs kept of {before} (empties>={min_empties}, unique moves>={min_moves})", jobs.len());
    eprintln!("[rootq] {} jobs ({} fallback), {} threads, {} nodes/move", jobs.len(), jobs.iter().filter(|j| j.fallback).count(), threads, nodes);
    // resume: collect done child keys
    let mut done_keys: HashSet<(u64, u64, u8)> = HashSet::new();
    if resume {
        if let Ok(mut f) = std::fs::File::open(&out_path) {
            loop {
                let mut lb = [0u8; 4];
                if f.read_exact(&mut lb).is_err() {
                    break;
                }
                let len = u32::from_le_bytes(lb) as usize;
                let mut body = vec![0u8; len];
                if f.read_exact(&mut body).is_err() {
                    break;
                }
                if len >= 34 {
                    let c0 = u64::from_le_bytes(body[16..24].try_into().unwrap());
                    let c1 = u64::from_le_bytes(body[24..32].try_into().unwrap());
                    done_keys.insert((c0, c1, body[33]));
                }
            }
            eprintln!("[rootq] resume: {} frames already done", done_keys.len());
        }
    }
    let out_file = std::fs::OpenOptions::new().create(true).append(true).open(&out_path).map_err(|e| format!("{out_path}: {e}"))?;
    let w = Mutex::new(BufWriter::with_capacity(1 << 20, out_file));
    let next = AtomicUsize::new(0);
    let done_n = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let stop_dir = std::path::Path::new(&out_path).parent().filter(|p| !p.as_os_str().is_empty()).map(|p| p.to_path_buf());
    let errs: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    let stop_path: Option<&std::path::Path> = stop_dir.as_deref();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            let w = &w;
            let next = &next;
            let done_n = &done_n;
            let stopped = &stopped;
            let errs = &errs;
            let done_keys = &done_keys;
            s.spawn(|| {
                let mut uai = match Uai::spawn(&exe, &net_args) {
                    Ok(u) => u,
                    Err(e) => {
                        errs.lock().unwrap().push(e);
                        return;
                    }
                };
                loop {
                    if let Some(d) = stop_path {
                        if crate::stopctl::requested(Some(d)).is_some() {
                            stopped.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(j) = jobs.get(i) else { break };
                    if done_keys.contains(&(j.c0, j.c1, j.ct)) {
                        continue;
                    }
                    let child = Board::from_occ(j.c0, j.c1, 0, j.ct);
                    // Always score legal moves of `child` so `(parent -> child)` dirty context matches Policy3 inference.
                    let fb = child;
                    let mut seen: HashSet<(u64, u64)> = HashSet::new();
                    let mut moves: Vec<(u16, i16)> = Vec::new();
                    let ms = fb.legal_moves();
                    let mut err: Option<String> = None;
                    for m in ms.iter() {
                        if m.is_pass() {
                            continue;
                        }
                        let nc = fb.make(m);
                        if !seen.insert((nc.occ[0], nc.occ[1])) {
                            continue;
                        }
                        match uai.score(&nc, nodes) {
                            Ok(cp_child) => {
                                let q = (-cp_child).clamp(-30000, 30000) as i16;
                                moves.push((crate::data::pack12(m.from as i16, m.to, m.is_clone(), false), q));
                            }
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    if ms.is_empty() || moves.is_empty() && err.is_none() {
                        moves.push((0xFFF, 0));
                    }
                    if let Some(e) = err {
                        errs.lock().unwrap().push(e);
                        break;
                    }
                    let frame = frame_bytes(j, &moves);
                    {
                        let mut g = w.lock().unwrap();
                        let _ = g.write_all(&frame);
                        if done_n.load(Ordering::Relaxed) % 256 == 0 {
                            let _ = g.flush();
                        }
                    }
                    let d = done_n.fetch_add(1, Ordering::Relaxed) + 1;
                    if d % 1000 == 0 {
                        eprintln!("[rootq] {d} positions in {:.0}s", t0.elapsed().as_secs_f64());
                    }
                }
                uai.quit();
            });
        }
    });
    {
        let mut g = w.lock().unwrap();
        let _ = g.flush();
    }
    let errs = errs.into_inner().unwrap();
    if !errs.is_empty() {
        return Err(format!("rootq: {} worker errors: {}", errs.len(), errs[..errs.len().min(3)].join(" | ")));
    }
    eprintln!("[rootq] done {} positions in {:.0}s -> {out_path} (stopped={})", done_n.load(Ordering::Relaxed), t0.elapsed().as_secs_f64(), stopped.load(Ordering::Relaxed));
    Ok(())
}
