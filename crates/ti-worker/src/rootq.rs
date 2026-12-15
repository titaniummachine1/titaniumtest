//! Canonical in-process armD Root-Q labeler (D2380 + D2391): for each stratified
//! `(parent -> child)` transition from `.tdat` + `.chains`, score every unique legal
//! resulting move at `child` via `crate::armlabel::label_root_q` (SmallNet child-prune
//! OFF, pinned label knobs, cold-TT + hot-EvalCache `2^22`), emitting `rootq.bin` frames
//! compatible with `pol3_train::load_rootq_items`. Any `LabelUse::DropPoison` child move
//! drops the entire frame cleanly so poisoned targets never enter Policy3 training.
//!
//! Entry points:
//!   ti ltc   --rootq-tdat <stem> --out <rootq.bin> [--threads 6] [--max-pos N] [--resume]
//!   ti train root-q --tdat <stem> --out <rootq.bin> [--threads 6] [--max-pos N] [--resume]

use std::collections::{HashMap, HashSet};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use titanium::nnue::Nnue;
use titanium::Board;

struct Job {
    parent: Board,
    child: Board,
    fallback: bool,
}

fn read_row_at(rd: &mut BufReader<std::fs::File>, idx: usize) -> Result<(u64, u64, u8), String> {
    rd.seek(SeekFrom::Start((idx as u64) * 48)).map_err(|e| e.to_string())?;
    let mut b = [0u8; 48];
    rd.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok((
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
        b[40],
    ))
}

#[inline]
fn row_to_board(occ0: u64, occ1: u64, turn: u8, conv: u8) -> Board {
    let (a0, a1) = if conv == 0 && turn == 1 { (occ1, occ0) } else { (occ0, occ1) };
    Board::from_occ(a0, a1, 0, turn)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let exp = crate::genguard::experiment(args);
    crate::genguard::announce("root-q", &exp);

    if let Err(e) = crate::genguard::refuse_weakening_flags("root-q", args, &["--exe", "--nodes", "--net-args"]) {
        let _ = e;
        return Err("root-q: flat-node/serve flags (--exe/--nodes/--net-args) are forbidden (LAWS D24b); root-q uses in-process armlabel::label_root_q (armD cold-TT + hot-EvalCache)".into());
    }
    if exp.is_none() {
        crate::genguard::refuse_weakening_flags(
            "root-q",
            args,
            &["--network", "--tt-bits", "--min-empties", "--min-moves"],
        )?;
    }

    let tdat_stem = f("--rootq-tdat")
        .or_else(|| f("--tdat"))
        .ok_or("--tdat <stem> (or --rootq-tdat <stem>) required")?;
    let out_path = f("--out").ok_or("--out <rootq.bin> required")?;
    crate::genguard::check_inputs("root-q", &exp, [tdat_stem.as_str()])?;
    crate::genguard::check_output("root-q", &exp, &out_path)?;

    if let Some(parent) = std::path::Path::new(&out_path).parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("root-q: mkdir {}: {e}", parent.display()))?;
    }

    let default_threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .saturating_sub(2)
        .clamp(1, 6);
    let threads: usize = crate::flag_u64(args, "--threads")
        .unwrap_or(default_threads as u64)
        .max(1) as usize;
    let tt_bits: usize = match &exp {
        Some(_) => crate::flag_u64(args, "--tt-bits")
            .unwrap_or(crate::armlabel::LABEL_TT_BITS as u64)
            .clamp(10, 25) as usize,
        None => crate::armlabel::LABEL_TT_BITS,
    };
    let max_pos: usize = crate::flag_u64(args, "--max-pos").unwrap_or(u64::MAX) as usize;
    let resume = args.iter().any(|a| a == "--resume");
    let fallback_every: usize = crate::flag_u64(args, "--fallback-every").unwrap_or(8).max(1) as usize;
    let shard_idx: usize = crate::flag_u64(args, "--shard-idx").unwrap_or(0) as usize;
    let shard_count: usize = crate::flag_u64(args, "--shard-count").unwrap_or(1).max(1) as usize;
    if shard_idx >= shard_count {
        return Err(format!("root-q: --shard-idx {shard_idx} >= --shard-count {shard_count}"));
    }
    let min_empties: usize = crate::flag_u64(args, "--min-empties")
        .unwrap_or(crate::armlabel::ROOTQ_DEFAULT_MIN_EMPTIES as u64) as usize;
    let min_moves: usize = crate::flag_u64(args, "--min-moves")
        .unwrap_or(crate::armlabel::ROOTQ_DEFAULT_MIN_MOVES as u64) as usize;

    let net_path = if exp.is_some() { f("--network").filter(|p| p != "bundled") } else { None };
    let nn: &'static Nnue = match net_path {
        Some(ref p) => {
            let loaded = Nnue::load(p).map_err(|e| format!("root-q: load network {p}: {e}"))?;
            Box::leak(Box::new(loaded))
        }
        None => Nnue::bundled_static(),
    };

    // Pin canonical armD process defaults (`smallnet_child_prune=OFF` + `label_knobs` + banner).
    crate::armlabel::init_label_process("root-q")?;

    let tdat_path = if tdat_stem.ends_with(".tdat") {
        tdat_stem.clone()
    } else {
        format!("{tdat_stem}.tdat")
    };
    let chains_path = format!("{}.chains", tdat_stem.trim_end_matches(".tdat"));
    let file = std::fs::File::open(&tdat_path).map_err(|e| format!("{tdat_path}: {e}"))?;
    let total = (file.metadata().map_err(|e| e.to_string())?.len() / 48) as usize;
    let (_hdr, chains) = if std::path::Path::new(&chains_path).exists() {
        crate::gamedata::read_chains(&chains_path)?
    } else {
        (0, vec![])
    };
    eprintln!(
        "[rootq] {total} rows, {} chains from {tdat_path} (shard {shard_idx}/{shard_count}, empties>={min_empties}, unique moves>={min_moves}, max_pos={})",
        chains.len(),
        if max_pos == usize::MAX { "all".to_string() } else { max_pos.to_string() }
    );

    // Collect already-done keys BEFORE filtering/capping so `--resume` skips completed children cleanly.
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

    let mut jobs: Vec<Job> = Vec::new();
    let mut inspected = 0usize;
    let mut rd = BufReader::with_capacity(1 << 20, file);

    if chains.is_empty() {
        let mut buf = vec![0u8; 48 * 65536];
        let mut row_idx = 0usize;
        while row_idx < total && jobs.len() < max_pos {
            let take = (total - row_idx).min(65536);
            rd.read_exact(&mut buf[..take * 48]).map_err(|e| e.to_string())?;
            for (offset, c) in buf[..take * 48].chunks_exact(48).enumerate() {
                let gi = row_idx + offset;
                if gi % shard_count != shard_idx {
                    continue;
                }
                let occ0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
                let occ1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
                let turn = c[40];
                let child = row_to_board(occ0, occ1, turn, 1);
                inspected += 1;
                if !done_keys.contains(&(child.occ[0], child.occ[1], child.turn))
                    && crate::armlabel::passes_rootq_stratification(&child, min_empties, min_moves)
                {
                    jobs.push(Job { parent: child, child, fallback: true });
                    if jobs.len() >= max_pos {
                        break;
                    }
                }
            }
            row_idx += take;
        }
    } else {
        let mut chain_buf: Vec<u8> = Vec::new();
        let mut fallback_ctr = 0usize;
        'outer: for (ci, ch) in chains.iter().enumerate() {
            if ci % shard_count != shard_idx {
                continue;
            }
            let start = ch.start as usize;
            let len = ch.len as usize;
            if start >= total || len == 0 {
                continue;
            }
            let avail = len.min(total - start);
            chain_buf.resize(avail * 48, 0);
            rd.seek(SeekFrom::Start((start as u64) * 48)).map_err(|e| e.to_string())?;
            rd.read_exact(&mut chain_buf).map_err(|e| e.to_string())?;
            let row_board = |k: usize| -> Board {
                let c = &chain_buf[k * 48..(k + 1) * 48];
                let occ0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
                let occ1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
                row_to_board(occ0, occ1, c[40], ch.conv)
            };
            let _ = read_row_at; // keep helper suppression-free if unused elsewhere
            for k in 0..avail {
                let fallback = k == 0;
                if fallback {
                    let hit = fallback_ctr % fallback_every == 0;
                    fallback_ctr += 1;
                    if !hit {
                        continue;
                    }
                }
                let child = row_board(k);
                let parent = if fallback { child } else { row_board(k - 1) };
                inspected += 1;
                if done_keys.contains(&(child.occ[0], child.occ[1], child.turn)) {
                    continue;
                }
                if crate::armlabel::passes_rootq_stratification(&child, min_empties, min_moves) {
                    jobs.push(Job { parent, child, fallback });
                    if jobs.len() >= max_pos {
                        break 'outer;
                    }
                }
            }
        }
    }

    eprintln!(
        "[rootq] stratified & queued: {} todo jobs ({} fallback) from {} inspected candidates | {} threads, cold-TT 2^{}, hot-EvalCache 2^{}",
        jobs.len(),
        jobs.iter().filter(|j| j.fallback).count(),
        inspected,
        threads,
        tt_bits,
        crate::armlabel::LABEL_ECACHE_BITS
    );

    let out_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out_path)
        .map_err(|e| format!("{out_path}: {e}"))?;
    let w = Mutex::new(BufWriter::with_capacity(1 << 20, out_file));
    let next = AtomicUsize::new(0);
    let done_n = AtomicUsize::new(0);
    let poison_frames = AtomicUsize::new(0);
    let total_moves = AtomicUsize::new(0);
    let proven_moves = AtomicUsize::new(0);
    let total_nodes = AtomicU64::new(0);
    let stopped = AtomicBool::new(false);
    let last_flush = Mutex::new(std::time::Instant::now());
    let reasons: Mutex<HashMap<&'static str, u64>> = Mutex::new(HashMap::new());
    let stop_dir = std::path::Path::new(&out_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf());
    let t0 = std::time::Instant::now();
    let stop_path: Option<&std::path::Path> = stop_dir.as_deref();

    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            let w = &w;
            let next = &next;
            let done_n = &done_n;
            let poison_frames = &poison_frames;
            let total_moves = &total_moves;
            let proven_moves = &proven_moves;
            let total_nodes = &total_nodes;
            let stopped = &stopped;
            let last_flush = &last_flush;
            let reasons = &reasons;
            s.spawn(|| {
                let mut se = crate::armlabel::new_label_searcher(Some(nn), tt_bits);
                let mut local_reasons: HashMap<&'static str, u64> = HashMap::new();
                loop {
                    if let Some(d) = stop_path {
                        if crate::stopctl::requested(Some(d)).is_some() {
                            stopped.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(j) = jobs.get(i) else { break };
                    let rq = crate::armlabel::label_root_q(&mut se, nn, &j.child);
                    total_nodes.fetch_add(rq.nodes, Ordering::Relaxed);
                    for r in &rq.reasons {
                        *local_reasons.entry(*r).or_insert(0) += 1;
                    }
                    if rq.poisoned {
                        poison_frames.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    total_moves.fetch_add(rq.moves.len(), Ordering::Relaxed);
                    proven_moves.fetch_add(rq.proven_moves, Ordering::Relaxed);
                    let frame = crate::armlabel::rootq_frame_bytes(&j.parent, &j.child, &rq.moves);
                    let written = done_n.fetch_add(1, Ordering::Relaxed) + 1;
                    let due = {
                        let mut lf = last_flush.lock().unwrap();
                        if lf.elapsed().as_secs() >= 30 || written % 64 == 0 {
                            *lf = std::time::Instant::now();
                            true
                        } else {
                            false
                        }
                    };
                    {
                        let mut g = w.lock().unwrap();
                        let _ = g.write_all(&frame);
                        if due {
                            let _ = g.flush();
                            let _ = g.get_ref().sync_data();
                        }
                    }
                    if written % 250 == 0 {
                        let mv_n = total_moves.load(Ordering::Relaxed).max(1) as f64;
                        eprintln!(
                            "[rootq] {written} frames ({} poison dropped, mean {:.0} nodes/mv) in {:.0}s",
                            poison_frames.load(Ordering::Relaxed),
                            total_nodes.load(Ordering::Relaxed) as f64 / mv_n,
                            t0.elapsed().as_secs_f64()
                        );
                    }
                }
                let mut rm = reasons.lock().unwrap();
                for (k, v) in local_reasons {
                    *rm.entry(k).or_insert(0) += v;
                }
            });
        }
    });
    {
        let mut g = w.lock().unwrap();
        let _ = g.flush();
        let _ = g.get_ref().sync_data();
    }
    let kept = done_n.load(Ordering::Relaxed);
    let dropped = poison_frames.load(Ordering::Relaxed);
    let moves_cnt = total_moves.load(Ordering::Relaxed);
    let nodes_cnt = total_nodes.load(Ordering::Relaxed);
    let mut rs: Vec<(&'static str, u64)> = reasons.into_inner().unwrap().into_iter().collect();
    rs.sort_by(|a, b| b.1.cmp(&a.1));
    let reason_str: Vec<String> = rs.iter().take(6).map(|(k, v)| format!("{k}={v}")).collect();
    eprintln!(
        "[rootq] done {kept} frames written ({dropped} poison dropped, {moves_cnt} moves, {} proven moves, mean {:.0} armD nodes/move) in {:.1}s -> {out_path} (stopped={}) | reasons: {}",
        proven_moves.load(Ordering::Relaxed),
        nodes_cnt as f64 / moves_cnt.max(1) as f64,
        t0.elapsed().as_secs_f64(),
        stopped.load(Ordering::Relaxed),
        reason_str.join(" ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read as _;

    /// Identify the original labeler net of rootq_armd_s0of4.bin by exact replication:
    /// the true labeler (same armlabel code path + cold TT) must reproduce stored Qs
    /// bit-for-bit on the first frames. Run: cargo test -p ti-worker rootq_labeler_fingerprint -- --ignored --nocapture
    /// NOTE (D2460): label_root_q now harvests internal root evals (single search);
    /// stored frames predate that change (per-child gold searches), so exact counts
    /// will read low by design — correlation, not exactness, is the meaningful check.
    #[test]
    #[ignore]
    fn rootq_labeler_fingerprint() {
        let _ = crate::armlabel::init_label_process("rootq-fingerprint");
        let mut buf = Vec::new();
        std::fs::File::open(r"C:\gitProjects\titanium-ataxx\data\sn2_pairs\experiments\rootq_armd_s0of4.bin")
            .unwrap()
            .read_to_end(&mut buf)
            .unwrap();
        let mut frames = Vec::new();
        let mut off = 0usize;
        while frames.len() < 3 && off + 4 <= buf.len() {
            let ln = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            let body = &buf[off + 4..off + 4 + ln];
            let c0 = u64::from_le_bytes(body[16..24].try_into().unwrap());
            let c1 = u64::from_le_bytes(body[24..32].try_into().unwrap());
            let ct = body[33];
            let n = u16::from_le_bytes(body[34..36].try_into().unwrap()) as usize;
            let mut mv = Vec::new();
            for k in 0..n {
                let pk = u16::from_le_bytes(body[36 + 4 * k..38 + 4 * k].try_into().unwrap());
                let q = i16::from_le_bytes(body[38 + 4 * k..40 + 4 * k].try_into().unwrap());
                mv.push((pk, q));
            }
            frames.push((Board::from_occ(c0, c1, 0, ct), mv));
            off += 4 + ln;
        }
        let nets: Vec<(&str, &'static titanium::nnue::Nnue)> = vec![
            ("champion_bundled", titanium::nnue::Nnue::bundled_static()),
            (
                "t5b4p",
                Box::leak(Box::new(
                    titanium::nnue::Nnue::load(r"C:\gitProjects\titanium-ataxx\data\nnue\t5b4p_routea.tnn").unwrap(),
                )),
            ),
        ];
        for (label, nn) in nets {
            let mut se = crate::armlabel::new_label_searcher(Some(nn), crate::armlabel::LABEL_TT_BITS);
            let (mut exact, mut total, mut se_sum) = (0usize, 0usize, 0f64);
            let mut diffs: Vec<i32> = Vec::new();
            let (mut argmax_hit, mut argmax_tot) = (0usize, 0usize);
            for (child, stored) in &frames {
                let rq = crate::armlabel::label_root_q(&mut se, nn, child);
                let got: std::collections::HashMap<u16, i16> = rq.moves.iter().copied().collect();
                let best_gold = stored.iter().max_by_key(|(_, q)| *q).map(|(pk, _)| *pk);
                let best_got = rq.moves.iter().max_by_key(|(_, q)| *q).map(|(pk, _)| *pk);
                if best_gold.is_some() {
                    argmax_tot += 1;
                    if best_gold == best_got {
                        argmax_hit += 1;
                    }
                }
                for (pk, q) in stored {
                    total += 1;
                    match got.get(pk) {
                        Some(gq) => {
                            diffs.push((*gq as i32 - *q as i32).abs());
                            if *gq == *q {
                                exact += 1;
                            }
                            se_sum += (*gq as f64 - *q as f64).powi(2);
                        }
                        None => se_sum += (*q as f64).powi(2),
                    }
                }
                eprintln!("  frame turn={} got_n={} stored_n={} poisoned={} nodes={}", child.turn, rq.moves.len(), stored.len(), rq.poisoned, rq.nodes);
            }
            diffs.sort();
            let med = if diffs.is_empty() { -1 } else { diffs[diffs.len() / 2] };
            let p90 = if diffs.is_empty() { -1 } else { diffs[(diffs.len() * 9) / 10] };
            println!("labeler {label}: exact {exact}/{total} rmse={:.1} med_abs_diff={med} p90={p90} argmax {argmax_hit}/{argmax_tot}", (se_sum / total as f64).sqrt());
        }
    }
}
