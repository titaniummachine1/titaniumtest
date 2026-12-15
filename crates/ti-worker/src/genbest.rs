//! `ti data gen-best`: generate the 1-to-1 row-aligned best-move sidecar for a packed
//! .tdat (D2467/D2468, read-only source). Per row: t5b4p armD `label_position` best move
//! (packed12) + static root cp (`eval_with_dis(b, 0)`, the stamp definition), 4 B/row:
//! [best u16 LE][root_cp i16 LE]. best = 0 only for terminal / no-legal-move / poison
//! rows (trainer skips best==0 rows exactly like bytes45-47 unset). Source .tdat is
//! never modified. Resumable via `<out>.done` bitmap; shardable by row stride
//! (idx % shard_count == shard_idx) with --merge to interleave parts back to row order.
//! Honours STOP files via stopctl (out dir + global), flushes progress per batch.
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use titanium::board::Board;
use titanium::nnue::Nnue;

pub fn run(args: &[String]) -> std::process::ExitCode {
    match gen_best(args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("data gen-best: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn gen_best(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    if args.iter().any(|a| a == "--merge") {
        return merge_sidecars(&f);
    }
    let tdat_stem = f("--tdat").ok_or("--tdat <stem> required")?;
    let out_path = f("--out").ok_or("--out <sidecar.bin> required")?;
    let trunk = f("--network").ok_or("--network <t5b4p_routea.tnn> required (labeler net, D2467)")?;
    let threads = crate::flag_u64(args, "--threads").unwrap_or(4).max(1) as usize;
    let shard_idx = crate::flag_u64(args, "--shard-idx").unwrap_or(0) as usize;
    let shard_count = crate::flag_u64(args, "--shard-count").unwrap_or(1).max(1) as usize;
    if shard_idx >= shard_count {
        return Err(format!("--shard-idx {shard_idx} >= --shard-count {shard_count}"));
    }
    let tdat_path = if tdat_stem.ends_with(".tdat") { tdat_stem.clone() } else { format!("{tdat_stem}.tdat") };
    let total_rows = (std::fs::metadata(&tdat_path).map_err(|e| e.to_string())?.len() / 48) as usize;
    let nn: &'static Nnue = Box::leak(Box::new(Nnue::load(&trunk).map_err(|e| format!("load network {trunk}: {e}"))?));
    crate::armlabel::init_label_process("gen-best")?;

    if let Some(parent) = std::path::Path::new(&out_path).parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut outf = std::fs::OpenOptions::new().read(true).write(true).create(true).open(&out_path).map_err(|e| e.to_string())?;
    outf.set_len((total_rows * 4) as u64).map_err(|e| e.to_string())?;
    drop(outf);

    let n_words = (total_rows + 63) / 64;
    let done_words: Arc<Vec<AtomicU64>> = Arc::new((0..n_words).map(|_| AtomicU64::new(0)).collect());
    let done_path = format!("{out_path}.done");
    if let Ok(mut d) = std::fs::File::open(&done_path) {
        let mut buf = vec![0u8; n_words * 8];
        if d.read_exact(&mut buf).is_ok() {
            for (i, w) in buf.chunks_exact(8).enumerate() {
                done_words[i].store(u64::from_le_bytes(w.try_into().unwrap()), Ordering::Relaxed);
            }
        }
    }
    let flush_done = |words: &[AtomicU64]| {
        let mut buf = Vec::with_capacity(words.len() * 8);
        for w in words {
            buf.extend_from_slice(&w.load(Ordering::Relaxed).to_le_bytes());
        }
        let tmp = format!("{done_path}.tmp");
        if std::fs::write(&tmp, &buf).is_ok() {
            let _ = std::fs::rename(&tmp, &done_path);
        }
    };
    let already: usize = done_words.iter().map(|w| w.load(Ordering::Relaxed).count_ones() as usize).sum();
    eprintln!("[gen-best] {total_rows} rows, shard {shard_idx}/{shard_count}, {threads} threads, resume: {already} already done -> {out_path}");

    let stop_dir = std::path::Path::new(&out_path).parent().map(|p| p.to_path_buf());
    const BATCH: usize = 4096;
    let n_batches = total_rows.div_ceil(BATCH);
    let next_batch = Arc::new(AtomicU64::new(0));
    let done_count = Arc::new(AtomicU64::new(already as u64));
    let stopped = Arc::new(AtomicBool::new(false));
    let t0 = std::time::Instant::now();

    std::thread::scope(|s| {
        for _ in 0..threads {
            let next_batch = next_batch.clone();
            let done_words = done_words.clone();
            let done_count = done_count.clone();
            let stopped = stopped.clone();
            let done_path_c = done_path.clone();
            let out_path_c = out_path.clone();
            let tdat_path_c = tdat_path.clone();
            let stop_dir_c = stop_dir.clone();
            let flush_done_c = &flush_done;
            s.spawn(move || {
                let mut se = crate::armlabel::new_label_searcher(Some(nn), crate::armlabel::LABEL_TT_BITS);
                let mut rd = std::fs::File::open(&tdat_path_c).expect("tdat open");
                let mut wr = std::fs::OpenOptions::new().write(true).open(&out_path_c).expect("sidecar open");
                let mut rowbuf = vec![0u8; BATCH * 48];
                let mut my_batches = 0u64;
                loop {
                    if stopped.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Some(sd) = stop_dir_c.as_deref() {
                        if crate::stopctl::requested(Some(sd)).is_some() {
                            stopped.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    let b = next_batch.fetch_add(1, Ordering::Relaxed) as usize;
                    if b >= n_batches {
                        break;
                    }
                    let start = b * BATCH;
                    let count = BATCH.min(total_rows - start);
                    if rd.seek(SeekFrom::Start((start as u64) * 48)).is_err() {
                        continue;
                    }
                    if rd.read_exact(&mut rowbuf[..count * 48]).is_err() {
                        continue;
                    }
                    for j in 0..count {
                        let row = start + j;
                        if row % shard_count != shard_idx {
                            continue;
                        }
                        let word = row / 64;
                        let bit = 1u64 << (row % 64);
                        if done_words[word].load(Ordering::Relaxed) & bit != 0 {
                            continue;
                        }
                        let rec = &rowbuf[j * 48..(j + 1) * 48];
                        let o0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
                        let o1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
                        let turn = rec[40];
                        let board = Board::from_occ(o0, o1, 0, turn);
                        let cp_static = nn.eval_with_dis(&board, 0).0.clamp(-30000, 30000) as i16;
                        let best: u16 = if board.bz_over() || board.legal_moves().iter().all(|m| m.is_pass()) {
                            0
                        } else {
                            let lab = crate::armlabel::label_position(&mut se, nn, o0, o1, turn);
                            match lab.best {
                                Some(m) if !matches!(lab.use_, crate::armlabel::LabelUse::DropPoison) => {
                                    crate::data::pack12(m.from as i16, m.to, m.is_clone(), false)
                                }
                                _ => 0,
                            }
                        };
                        let mut e4 = [0u8; 4];
                        e4[0..2].copy_from_slice(&best.to_le_bytes());
                        e4[2..4].copy_from_slice(&cp_static.to_le_bytes());
                        if wr.seek(SeekFrom::Start((row as u64) * 4)).is_ok() {
                            let _ = wr.write_all(&e4);
                        }
                        done_words[word].fetch_or(bit, Ordering::Relaxed);
                        done_count.fetch_add(1, Ordering::Relaxed);
                    }
                    let _ = wr.flush();
                    my_batches += 1;
                    if my_batches % 32 == 0 {
                        flush_done_c(&done_words);
                        let dc = done_count.load(Ordering::Relaxed);
                        eprintln!(
                            "[gen-best] shard {shard_idx}/{shard_count} {} rows done ({:.0}/s) in {:.0}s stopped={}",
                            dc,
                            dc as f64 / t0.elapsed().as_secs_f64().max(1.0),
                            t0.elapsed().as_secs_f64(),
                            stopped.load(Ordering::Relaxed)
                        );
                    }
                }
                flush_done_c(&done_words);
            });
        }
    });
    flush_done(&done_words);
    let dc = done_count.load(Ordering::Relaxed);
    eprintln!(
        "[gen-best] done shard {shard_idx}/{shard_count}: {dc}/{total_rows} rows marked in {:.0}s ({:.0}/s) stopped={} -> {out_path}",
        t0.elapsed().as_secs_f64(),
        dc as f64 / t0.elapsed().as_secs_f64().max(1.0),
        stopped.load(Ordering::Relaxed)
    );
    Ok(())
}

fn merge_sidecars<F: Fn(&str) -> Option<String>>(f: &F) -> Result<(), String> {
    let parts_str = f("--parts").ok_or("--parts a,b,c required")?;
    let parts: Vec<&str> = parts_str.split(',').filter(|s| !s.is_empty()).collect();
    let out_path = f("--out").ok_or("--out <merged.bin> required")?;
    if parts.is_empty() {
        return Err("--parts empty".into());
    }
    let mut readers: Vec<std::io::BufReader<std::fs::File>> = Vec::new();
    let mut total = 0usize;
    for (i, p) in parts.iter().enumerate() {
        let len = std::fs::metadata(p).map_err(|e| e.to_string())?.len() as usize;
        if len % 4 != 0 {
            return Err(format!("part {p} size {len} not multiple of 4"));
        }
        let rows = len / 4;
        let expect = total / parts.len() + if i < total % parts.len() { 1 } else { 0 };
        let _ = expect;
        total += rows;
        readers.push(std::io::BufReader::new(std::fs::File::open(p).map_err(|e| e.to_string())?));
    }
    // total rows spanned by stride partition: max over parts of (idx*count + shard + 1)
    let count = parts.len();
    let spanned = readers
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let rows_i = 0usize;
            let _ = rows_i;
            i
        })
        .max()
        .unwrap_or(0);
    let _ = spanned;
    // Parts are preallocated to full total_rows entries each (stride zeros for
    // other shards), so the merged row count is one part's entry count.
    let total_rows = std::fs::metadata(parts[0]).map_err(|e| e.to_string())?.len() as usize / 4;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&out_path).map_err(|e| e.to_string())?);
    let mut written = 0usize;
    while written < total_rows {
        let shard = written % count;
        let mut e4 = [0u8; 4];
        // Parts are indexed by GLOBAL row (entry r lives at byte r*4 in its shard part).
        if readers[shard].seek(SeekFrom::Start((written as u64) * 4)).is_err() {
            break;
        }
        match readers[shard].read_exact(&mut e4) {
            Ok(()) => {
                out.write_all(&e4).map_err(|e| e.to_string())?;
                written += 1;
            }
            Err(_) => break,
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    eprintln!("[gen-best] merged {written} rows from {} parts -> {out_path}", parts.len());
    Ok(())
}
