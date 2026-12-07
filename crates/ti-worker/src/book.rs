//! Opening books: load + check. A gate never runs on an unchecked book (2026-10-30: book50k.txt was ~70%
//! lines from the old one-stone-per-side start and every gate on it measured mostly the wrong game).

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use titanium::Board;

/// Squares of the a7 and g1 2x2 corners (the black start corners of the standard position).
const BLACK_START_CORNERS: [usize; 8] = [0, 1, 7, 8, 40, 41, 47, 48];
/// Lines from the old one-stone start show both black start corners empty this early.
const SIGNATURE_MAX_STONES: usize = 16;
/// Refuse a book when more than this share of lines carries the one-stone-start signature.
pub const MAX_BAD_SHARE: f64 = 0.01;

#[derive(Debug, PartialEq)]
pub struct BookReport {
    pub lines: usize,
    pub one_stone_signature: usize,
    pub duplicates: usize,
}

/// Check raw book text. Err = refuse (malformed line, duplicates, or too many wrong-start lines).
pub fn check(text: &str) -> Result<BookReport, String> {
    let mut seen = std::collections::HashSet::new();
    let mut rep = BookReport { lines: 0, one_stone_signature: 0, duplicates: 0 };
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let board = line.split_whitespace().next().unwrap_or("");
        if board.len() != 49 || Board::from_str(line).is_none() {
            return Err(format!("book line {}: malformed {:?}", n + 1, &line[..line.len().min(60)]));
        }
        rep.lines += 1;
        if !seen.insert(line.to_string()) {
            rep.duplicates += 1;
        }
        let cells = board.as_bytes();
        let stones = cells.iter().filter(|&&c| c == b'x' || c == b'o').count();
        let corners_empty = BLACK_START_CORNERS.iter().all(|&i| cells[i] != b'x' && cells[i] != b'o');
        if stones <= SIGNATURE_MAX_STONES && corners_empty {
            rep.one_stone_signature += 1;
        }
    }
    if rep.lines == 0 {
        return Err("book is empty".into());
    }
    if rep.duplicates > 0 {
        return Err(format!("book has {} duplicate lines", rep.duplicates));
    }
    if rep.one_stone_signature as f64 > MAX_BAD_SHARE * rep.lines as f64 {
        return Err(format!(
            "{}/{} lines look like the old one-stone start (a7 and g1 corners empty at <= {} stones)",
            rep.one_stone_signature, rep.lines, SIGNATURE_MAX_STONES
        ));
    }
    Ok(rep)
}

/// Load a checked book: one board per line (49 cells `.xo#` + side `b`/`w`).
pub fn load(path: &str) -> Result<Vec<Board>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read book {path}: {e}"))?;
    check(&text).map_err(|e| format!("book {path} refused: {e}"))?;
    Ok(text.lines().map(str::trim).filter(|l| !l.is_empty()).map(|l| Board::from_str(l).unwrap()).collect())
}

/// Advance a 64-bit SplitMix state and return a well-mixed pseudo-random `u64`.
pub fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    crate::dag::splitmix(*state)
}

/// Generate a fresh non-zero entropy seed from wall clock nanos and process id.
pub fn fresh_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let pid = std::process::id() as u64;
    crate::dag::splitmix(nanos ^ pid.rotate_left(32) ^ 0x517C_C1B7_2722_0A95).max(1)
}

/// Deterministic Fisher-Yates permutation of `0..len` from `seed`.
pub fn shuffled_order(len: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    let mut rng = seed.max(1);
    for i in (1..len).rev() {
        let j = (next_rand(&mut rng) as usize) % (i + 1);
        order.swap(i, j);
    }
    order
}

/// True when a board matches `book::check`'s legacy 1-stone-start signature (both a7 & g1 2x2 corners empty at <=16 stones).
fn looks_like_one_stone_start(b: &Board) -> bool {
    let stones = (b.piece_cnt[0] + b.piece_cnt[1]) as usize;
    if stones > SIGNATURE_MAX_STONES {
        return false;
    }
    let occ = b.occ[0] | b.occ[1];
    BLACK_START_CORNERS.iter().all(|&i| (occ & (1u64 << i)) == 0)
}

/// Canonical D4 symmetry key (`(cm, co)` mover-first across all 8 dihedral transforms).
fn d4_opening_key(b: &Board) -> (u64, u64) {
    crate::gamedata::d4_canon_me_opp(b.occ[0], b.occ[1], b.turn)
}

/// Sample one diverse Botzone-legal opening from `Board::start()` of `target_ply` moves.
/// Prefers captures/clones slightly to stay realistic while preserving high entropy and zero repeats.
fn sample_opening(rng: &mut u64, target_ply: usize) -> Option<Board> {
    let mut b = Board::start();
    let mut seen_hashes = Vec::with_capacity(target_ply + 1);
    seen_hashes.push(b.hash);
    for _ in 0..target_ply {
        let (over, _, _) = b.bz_status();
        if over || b.game_over() {
            return None;
        }
        let ml = b.legal_moves();
        if ml.len() < 6 {
            return None;
        }
        let stm = b.turn as usize;
        let opp_mask = b.occ[1 - stm];
        let mut cands: Vec<(titanium::Move, u32)> = Vec::with_capacity(ml.len());
        let mut total_w = 0u32;
        for m in ml.iter() {
            let child = b.make(m);
            if seen_hashes.contains(&child.hash) {
                continue;
            }
            let (child_over, _, _) = child.bz_status();
            if child_over || child.game_over() {
                continue;
            }
            let caps = (titanium::board::box1(1u64 << m.to) & opp_mask).count_ones();
            let w = 1 + if m.is_clone() { 2 } else { 0 } + caps.min(3);
            total_w += w;
            cands.push((m, w));
        }
        if cands.is_empty() {
            return None;
        }
        let mut pick = (next_rand(rng) as u32) % total_w;
        let mut chosen = cands[0].0;
        for &(m, w) in &cands {
            if pick < w {
                chosen = m;
                break;
            }
            pick -= w;
        }
        b = b.make(chosen);
        seen_hashes.push(b.hash);
    }
    let (over, _, _) = b.bz_status();
    if over || b.game_over() || b.legal_moves().len() < 8 || looks_like_one_stone_start(&b) {
        return None;
    }
    Some(b)
}

/// Parse `<board> <side> | <score_8k> | <score_1500>` checkpoint line from `<out>.part`.
fn parse_part_line(line: &str) -> Option<(Board, String, i32)> {
    let mut parts = line.split('|');
    let board_str = parts.next()?.trim();
    let sc_str = parts.next()?.trim();
    let b = Board::from_str(board_str)?;
    let sc: i32 = sc_str.parse().ok()?;
    Some((b, board_str.to_string(), sc))
}

/// Generate a balanced, D4-unique opening book evaluated under the verified `main` champion:
/// `ti bookgen --out FILE [--count 2400] [--max-abs 20] [--screen-abs 45] [--max-drift 35] [--screen-nodes 1500] [--nodes 8000] [--min-ply 8] [--max-ply 14] [--threads N] [--seed N] [--exe CMD] [--force]`
pub fn run_bookgen(args: &[String]) -> ExitCode {
    let Some(out_path) = crate::flag_str(args, "--out") else {
        eprintln!(
            "usage: ti bookgen --out <FILE> [--count 2400] [--max-abs 20] [--screen-abs 45] \
             [--max-drift 35] [--screen-nodes 1500] [--nodes 8000] [--min-ply 8] [--max-ply 14] \
             [--threads N] [--seed N] [--exe CMD] [--force]"
        );
        return ExitCode::FAILURE;
    };
    let count = crate::flag_u64(args, "--count").unwrap_or(2400) as usize;
    let max_abs = crate::flag_u64(args, "--max-abs").unwrap_or(20) as i32;
    let screen_abs = crate::flag_u64(args, "--screen-abs").unwrap_or(45) as i32;
    let max_drift = crate::flag_u64(args, "--max-drift").unwrap_or(35) as i32;
    let screen_nodes = crate::flag_u64(args, "--screen-nodes").unwrap_or(1500);
    let nodes = crate::flag_u64(args, "--nodes").unwrap_or(8000);
    let min_ply = crate::flag_u64(args, "--min-ply").unwrap_or(8) as usize;
    let max_ply = crate::flag_u64(args, "--max-ply").unwrap_or(14) as usize;
    let threads = crate::resolve_threads(args);
    let seed = crate::flag_u64(args, "--seed").unwrap_or_else(fresh_seed);
    let force = crate::has_flag(args, "--force");

    if count == 0 || min_ply < 2 || max_ply < min_ply {
        eprintln!("bookgen: invalid --count/--min-ply/--max-ply");
        return ExitCode::FAILURE;
    }
    if Path::new(&out_path).exists() && !force {
        eprintln!("bookgen: {out_path} already exists (pass --force to overwrite)");
        return ExitCode::FAILURE;
    }

    let (exe_cmd, exe_sha) = match crate::flag_str(args, "--exe") {
        Some(cmd) => (cmd.clone(), crate::hash::file_label(cmd.split_whitespace().next().unwrap_or(""))),
        None => match crate::gate::ensure_main_champion() {
            Ok(side) => (format!("{} --tt-bits 14", side.spec()), side.exe_sha),
            Err(e) => {
                eprintln!("bookgen: failed to resolve main champion exe: {e}");
                return ExitCode::FAILURE;
            }
        },
    };

    if let Some(parent) = Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let part_path = format!("{out_path}.part");
    if force && Path::new(&part_path).exists() && !crate::has_flag(args, "--resume") {
        let _ = std::fs::remove_file(&part_path);
    }

    let mut initial: Vec<(String, i32)> = Vec::new();
    let mut seen_init: HashSet<(u64, u64)> = HashSet::new();
    if Path::new(&part_path).exists() {
        let mut dropped_sig = 0usize;
        if let Ok(text) = std::fs::read_to_string(&part_path) {
            for line in text.lines() {
                if let Some((b, s, sc)) = parse_part_line(line) {
                    if looks_like_one_stone_start(&b) {
                        dropped_sig += 1;
                        continue;
                    }
                    if seen_init.insert(d4_opening_key(&b)) {
                        initial.push((s, sc));
                    }
                }
            }
        }
        if dropped_sig > 0 {
            let rewritten: String = initial.iter().map(|(s, sc)| format!("{s} | {sc}\n")).collect();
            let _ = std::fs::write(&part_path, rewritten);
        }
        if !initial.is_empty() {
            println!("[bookgen] resumed {}/{} accepted lines from {part_path} (filtered {dropped_sig} empty-corner lines)", initial.len(), count);
        }
    }

    if let Some(f) = crate::stopctl::requested(Path::new(&out_path).parent()) {
        eprintln!("bookgen: stop file {f} present, aborting");
        return ExitCode::FAILURE;
    }

    println!(
        "bookgen: target={count} plies={min_ply}..={max_ply} screen=({screen_nodes}n,|cp|<={screen_abs}) \
         final=({nodes}n,|cp|<={max_abs},drift<={max_drift}) threads={threads} seed={seed} exe={exe_cmd}"
    );

    let accepted = Mutex::new(initial);
    let seen = Mutex::new(seen_init);
    let part_lock = Mutex::new(());
    let walks = AtomicUsize::new(0);
    let screened = AtomicUsize::new(0);
    let stop_flag = AtomicBool::new(false);
    let ply_span = max_ply - min_ply + 1;
    let out_dir = Path::new(&out_path).parent().map(Path::to_path_buf);
    let t0 = Instant::now();

    std::thread::scope(|sc| {
        for tid in 0..threads {
            let exe_cmd = &exe_cmd;
            let accepted = &accepted;
            let seen = &seen;
            let part_lock = &part_lock;
            let walks = &walks;
            let screened = &screened;
            let stop_flag = &stop_flag;
            let part_path = &part_path;
            let out_dir = &out_dir;
            sc.spawn(move || {
                let mut eng = match crate::UaiEngine::spawn(exe_cmd) {
                    Ok(e) => e,
                    Err(e) => {
                        eprintln!("bookgen worker {tid}: failed to start engine: {e}");
                        stop_flag.store(true, Ordering::Relaxed);
                        return;
                    }
                };
                let mut rng = crate::dag::splitmix(seed ^ ((tid as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
                let mut pending_lines: Vec<(String, i32)> = Vec::with_capacity(32);

                let flush_batch = |batch: &mut Vec<(String, i32)>| {
                    if batch.is_empty() {
                        return;
                    }
                    let taken_count;
                    {
                        let mut acc = accepted.lock().unwrap();
                        let _g = part_lock.lock().unwrap();
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(part_path) {
                            for (line, s8) in batch.drain(..) {
                                if acc.len() >= count {
                                    break;
                                }
                                let _ = writeln!(f, "{line} | {s8}");
                                acc.push((line, s8));
                            }
                            let _ = f.flush();
                        }
                        taken_count = acc.len();
                    }
                    if taken_count >= count {
                        stop_flag.store(true, Ordering::Relaxed);
                    }
                    let _ = taken_count;
                };

                while !stop_flag.load(Ordering::Relaxed) {
                    if tid == 0 && crate::stopctl::requested(out_dir.as_deref()).is_some() {
                        stop_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                    if accepted.lock().unwrap().len() >= count {
                        stop_flag.store(true, Ordering::Relaxed);
                        break;
                    }

                    // Claim a small batch of unique canonical-D4 candidates to minimize mutex contention.
                    let mut batch: Vec<Board> = Vec::with_capacity(16);
                    {
                        let mut tries = 0usize;
                        let mut seen_g = seen.lock().unwrap();
                        while batch.len() < 16 && tries < 256 {
                            tries += 1;
                            let w_idx = walks.fetch_add(1, Ordering::Relaxed);
                            let ply = min_ply + (w_idx % ply_span);
                            if let Some(b) = sample_opening(&mut rng, ply) {
                                let k = d4_opening_key(&b);
                                if seen_g.insert(k) {
                                    batch.push(b);
                                }
                            }
                        }
                    }

                    for b in batch {
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                        screened.fetch_add(1, Ordering::Relaxed);
                        let _ = eng.new_game();
                        let Ok((_, t1)) = eng.search_move(&b, None, Some(screen_nodes)) else { continue };
                        let (None, Some(s1)) = (t1.mate, t1.score) else { continue };
                        if s1.abs() > screen_abs {
                            continue;
                        }
                        let _ = eng.new_game();
                        let Ok((_, t2)) = eng.search_move(&b, None, Some(nodes)) else { continue };
                        let (None, Some(s2)) = (t2.mate, t2.score) else { continue };
                        if s2.abs() <= max_abs && (s2 - s1).abs() <= max_drift {
                            pending_lines.push((b.to_string(), s2));
                            if pending_lines.len() >= 16 {
                                flush_batch(&mut pending_lines);
                                let done_n = accepted.lock().unwrap().len();
                                let scr_n = screened.load(Ordering::Relaxed);
                                let dt = t0.elapsed().as_secs_f64();
                                println!(
                                    "  [{dt:>5.1}s] accepted {done_n:>4}/{count} | screened {scr_n} ({:.1}% keep)",
                                    done_n as f64 * 100.0 / scr_n.max(1) as f64
                                );
                            }
                        }
                    }
                }
                flush_batch(&mut pending_lines);
            });
        }
    });

    let mut final_list = accepted.into_inner().unwrap();
    final_list.truncate(count);
    let stopped = crate::stopctl::requested(out_dir.as_deref()).is_some();
    if final_list.len() < count || stopped {
        eprintln!(
            "bookgen: partial progress saved ({}/{} in {part_path}); re-run to resume cleanly",
            final_list.len(),
            count
        );
        return if stopped { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }

    // Shuffle accepted openings so adjacent lines in the file span varied plies & shapes.
    let order = shuffled_order(final_list.len(), seed);
    let mut text = String::with_capacity(final_list.len() * 54);
    let mut scores_txt = String::with_capacity(final_list.len() * 8);
    let mut sum_abs = 0i64;
    let mut max_abs_seen = 0i32;
    let mut white_stm = 0usize;
    for &idx in &order {
        let (ref bstr, sc) = final_list[idx];
        text.push_str(bstr);
        text.push('\n');
        scores_txt.push_str(&format!("{sc}\n"));
        sum_abs += sc.abs() as i64;
        max_abs_seen = max_abs_seen.max(sc.abs());
        if bstr.ends_with(" w") {
            white_stm += 1;
        }
    }

    if let Err(e) = check(&text) {
        eprintln!("bookgen: self-check failed: {e}");
        return ExitCode::FAILURE;
    }

    let tmp_out = format!("{out_path}.tmp");
    if let Err(e) = std::fs::write(&tmp_out, &text).and_then(|_| std::fs::rename(&tmp_out, &out_path)) {
        eprintln!("bookgen: failed writing {out_path}: {e}");
        return ExitCode::FAILURE;
    }
    let _ = std::fs::write(format!("{out_path}.scores"), &scores_txt);
    let book_sha = crate::hash::file_label(&out_path);
    let mean_abs = sum_abs as f64 / final_list.len() as f64;
    let elapsed = t0.elapsed().as_secs_f64();
    let manifest = format!(
        "{{\n \
         \"exe\": \"{exe_sha}\",\n \
         \"kept\": {},\n \
         \"screened\": {},\n \
         \"max_abs_cp\": {max_abs_seen},\n \
         \"mean_abs_cp\": {mean_abs:.2},\n \
         \"white_to_move\": {white_stm},\n \
         \"black_to_move\": {},\n \
         \"params\": {{\n  \
           \"min_ply\": {min_ply},\n  \
           \"max_ply\": {max_ply},\n  \
           \"screen_nodes\": {screen_nodes},\n  \
           \"screen_abs\": {screen_abs},\n  \
           \"nodes\": {nodes},\n  \
           \"max_abs\": {max_abs},\n  \
           \"max_drift\": {max_drift},\n  \
           \"seed\": {seed}\n \
         }},\n \
         \"book_sha\": \"{book_sha}\",\n \
         \"seconds\": {elapsed:.1}\n\
         }}\n",
        final_list.len(),
        screened.load(Ordering::Relaxed),
        final_list.len() - white_stm,
    );
    let _ = std::fs::write(format!("{out_path}.MANIFEST.json"), manifest);
    let _ = std::fs::remove_file(&part_path);
    println!(
        "bookgen: WROTE {} balanced D4-unique lines -> {out_path} [{book_sha}] \
         (mean |cp|={mean_abs:.2}, max |cp|={max_abs_seen}, w/b={}/{}, {:.1}s)",
        final_list.len(),
        white_stm,
        final_list.len() - white_stm,
        elapsed
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(board: &str, side: &str) -> String {
        format!("{board} {side}\n")
    }

    fn standard_variant(i: usize) -> String {
        let mut c: Vec<u8> = Board::start().to_string().split_whitespace().next().unwrap().bytes().collect();
        c[i] = b'x';
        String::from_utf8(c).unwrap()
    }

    #[test]
    fn standard_lines_pass() {
        let text: String = [8, 9, 10, 15, 16].iter().map(|&i| line(&standard_variant(i), "w")).collect();
        assert_eq!(check(&text).unwrap().lines, 5);
    }

    #[test]
    fn one_stone_start_lines_refused() {
        // old bug start: black a1 (sq 42), white g7 (sq 6), plus one black clone
        let text: String = [35, 36, 43].iter().map(|&i| {
            let mut c = vec![b'.'; 49];
            c[42] = b'x';
            c[6] = b'o';
            c[i] = b'x';
            line(&String::from_utf8(c).unwrap(), "w")
        }).collect();
        assert!(check(&text).unwrap_err().contains("one-stone start"));
    }

    #[test]
    fn duplicates_and_malformed_refused() {
        let l = line(&standard_variant(8), "w");
        assert!(check(&(l.clone() + &l)).unwrap_err().contains("duplicate"));
        assert!(check("xo b\n").unwrap_err().contains("malformed"));
        assert!(check("").is_err());
    }

    #[test]
    fn shuffle_order_is_deterministic_bijection() {
        let a = shuffled_order(2400, 42);
        let b = shuffled_order(2400, 42);
        let c = shuffled_order(2400, 43);
        assert_eq!(a, b);
        assert_ne!(a, c);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..2400).collect::<Vec<_>>());
    }
}
