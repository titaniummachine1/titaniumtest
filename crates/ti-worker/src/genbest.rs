//! `ti data gen-best`: generate the 1-to-1 row-aligned best-move sidecar AND
//! companion native `rootQ` frame sidecar (`<out>.rootq.bin`) for a packed
//! `.tdat` (D2467/D2468/LAWS D24b, read-only source).
//! - `.bestmv` (4 B/row): `[best u16 LE][root_cp i16 LE]` from armD `label_position`
//!   (best = 0 only for terminal / no-legal-move / poison rows).
//! - `<out>.rootq.bin`: harvested from the SAME `ArmDLabel.root_scores` (zero extra
//!   search) for every stratified non-poison row, using `<tdat>.chains` for `parent`
//!   when available (self-parent fallback otherwise).
//! Source `.tdat` is never modified. Resumable via `<out>.done` bitmap (flushed &
//! synced after both `.bestmv` and `.rootq.bin` are written); shardable by row
//! stride (`idx % shard_count == shard_idx`) with `--merge` merging both sidecars.
//! Honours STOP files via stopctl (out dir + global).
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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

#[inline]
fn chain_conv_for_prev(chains: &[crate::gamedata::Chain], row: usize) -> Option<u8> {
    if row == 0 || chains.is_empty() {
        return None;
    }
    let idx = chains.partition_point(|c| (c.start as usize) <= row);
    if idx == 0 {
        return None;
    }
    let c = &chains[idx - 1];
    let start = c.start as usize;
    let end = start + c.len as usize;
    if row > start && row < end {
        Some(c.conv)
    } else {
        None
    }
}

#[inline]
fn rec_board_conv(rec: &[u8], conv: u8) -> Board {
    let o0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
    let o1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
    let turn = rec[40];
    let (a0, a1) = if conv == 0 && turn == 1 { (o1, o0) } else { (o0, o1) };
    Board::from_occ(a0, a1, 0, turn)
}

fn gen_best(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let exp = crate::genguard::experiment(args);
    crate::genguard::announce("gen-best", &exp);
    let no_rootq = args.iter().any(|a| a == "--no-rootq");
    if no_rootq && exp.is_none() {
        return Err(
            "gen-best: --no-rootq disables root-Q sidecar emission on the standard path (LAWS D24b); pass --experiment NAME"
                .into(),
        );
    }
    if args.iter().any(|a| a == "--merge") {
        return merge_sidecars(args, &f, &exp, no_rootq);
    }

    crate::genguard::refuse_weakening_flags(
        "gen-best",
        args,
        &["--nodes", "--unsafe-fixed-nodes", "--exe", "--net-args"],
    )?;
    if exp.is_none() {
        crate::genguard::refuse_weakening_flags("gen-best", args, &["--network", "--tt-bits"])?;
    }

    let tdat_stem = f("--tdat").ok_or("--tdat <stem> required")?;
    let out_path = f("--out").ok_or("--out <sidecar.bin> required")?;
    let explicit_rq_out = f("--rootq-out");
    if no_rootq && explicit_rq_out.is_some() {
        return Err("gen-best: cannot pass both --no-rootq and --rootq-out".into());
    }
    let rootq_out_path = if no_rootq {
        None
    } else {
        Some(explicit_rq_out.unwrap_or_else(|| format!("{out_path}.rootq.bin")))
    };

    let tdat_path = if tdat_stem.ends_with(".tdat") {
        tdat_stem.clone()
    } else {
        format!("{tdat_stem}.tdat")
    };
    crate::genguard::check_inputs("gen-best", &exp, [tdat_path.as_str()])?;
    crate::genguard::check_output("gen-best", &exp, &out_path)?;
    if let Some(rq_p) = &rootq_out_path {
        crate::genguard::check_output("gen-best", &exp, rq_p)?;
    }

    let threads = crate::flag_u64(args, "--threads").unwrap_or(4).max(1) as usize;
    let shard_idx = crate::flag_u64(args, "--shard-idx").unwrap_or(0) as usize;
    let shard_count = crate::flag_u64(args, "--shard-count").unwrap_or(1).max(1) as usize;
    if shard_idx >= shard_count {
        return Err(format!("--shard-idx {shard_idx} >= --shard-count {shard_count}"));
    }
    let tt_bits: usize = match &exp {
        Some(_) => crate::flag_u64(args, "--tt-bits")
            .unwrap_or(crate::armlabel::LABEL_TT_BITS as u64)
            .clamp(10, 25) as usize,
        None => crate::armlabel::LABEL_TT_BITS,
    };

    let nn: &'static Nnue = match f("--network") {
        Some(trunk) => Box::leak(Box::new(
            Nnue::load(&trunk).map_err(|e| format!("load network {trunk}: {e}"))?,
        )),
        None => Nnue::bundled_static(),
    };
    let total_rows = (std::fs::metadata(&tdat_path).map_err(|e| e.to_string())?.len() / 48) as usize;
    crate::armlabel::init_label_process("gen-best")?;

    let chains_path = format!("{}.chains", tdat_stem.strip_suffix(".tdat").unwrap_or(&tdat_stem));
    let chains: Arc<Vec<crate::gamedata::Chain>> = if std::path::Path::new(&chains_path).exists() {
        let (_rows, ch) = crate::gamedata::read_chains(&chains_path)?;
        eprintln!("[gen-best] loaded {} chains from {chains_path}", ch.len());
        Arc::new(ch)
    } else {
        Arc::new(Vec::new())
    };

    if let Some(parent) = std::path::Path::new(&out_path).parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let outf = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(&out_path)
        .map_err(|e| e.to_string())?;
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
    let already: usize = done_words.iter().map(|w| w.load(Ordering::Relaxed).count_ones() as usize).sum();

    let rootq_writer: Option<Arc<Mutex<std::io::BufWriter<std::fs::File>>>> = match &rootq_out_path {
        Some(rq_p) => {
            if let Some(parent) = std::path::Path::new(rq_p).parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let f = if already > 0 && std::path::Path::new(rq_p).exists() {
                std::fs::OpenOptions::new().append(true).create(true).open(rq_p)
            } else {
                std::fs::File::create(rq_p)
            }
            .map_err(|e| format!("open {rq_p}: {e}"))?;
            Some(Arc::new(Mutex::new(std::io::BufWriter::with_capacity(1 << 20, f))))
        }
        None => None,
    };
    let out_sync_handle = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&out_path)
        .map_err(|e| e.to_string())?;
    let flush_lock = Mutex::new(());
    let flush_done = |words: &[AtomicU64]| {
        let _g = flush_lock.lock().unwrap();
        // Sync both sidecars BEFORE updating the resume bitmap so a crash never skips unwritten frames.
        let _ = out_sync_handle.sync_data();
        if let Some(rw) = &rootq_writer {
            let mut w = rw.lock().unwrap();
            let _ = w.flush();
            let _ = w.get_ref().sync_data();
        }
        let mut buf = Vec::with_capacity(words.len() * 8);
        for w in words {
            buf.extend_from_slice(&w.load(Ordering::Relaxed).to_le_bytes());
        }
        let tmp = format!("{done_path}.tmp");
        if std::fs::write(&tmp, &buf).is_ok() {
            let _ = std::fs::rename(&tmp, &done_path);
        }
    };
    eprintln!(
        "[gen-best] {total_rows} rows, shard {shard_idx}/{shard_count}, {threads} threads, tt_bits={tt_bits}, resume: {already} already done -> {out_path} (+ rootQ={})",
        rootq_out_path.as_deref().unwrap_or("disabled(--experiment)")
    );

    let stop_dir = std::path::Path::new(&out_path).parent().map(|p| p.to_path_buf());
    const BATCH: usize = 4096;
    let n_batches = total_rows.div_ceil(BATCH);
    let next_batch = Arc::new(AtomicU64::new(0));
    let done_count = Arc::new(AtomicU64::new(already as u64));
    let rootq_frames = Arc::new(AtomicU64::new(0));
    let poison_dropped = Arc::new(AtomicU64::new(0));
    let stopped = Arc::new(AtomicBool::new(false));
    let t0 = std::time::Instant::now();

    std::thread::scope(|s| {
        for _ in 0..threads {
            let next_batch = next_batch.clone();
            let done_words = done_words.clone();
            let done_count = done_count.clone();
            let rootq_frames = rootq_frames.clone();
            let poison_dropped = poison_dropped.clone();
            let stopped = stopped.clone();
            let out_path_c = out_path.clone();
            let tdat_path_c = tdat_path.clone();
            let stop_dir_c = stop_dir.clone();
            let chains_c = chains.clone();
            let rootq_w_c = rootq_writer.clone();
            let flush_done_c = &flush_done;
            s.spawn(move || {
                let mut se = crate::armlabel::new_label_searcher(Some(nn), tt_bits);
                let mut rd = std::fs::File::open(&tdat_path_c).expect("tdat open");
                let mut wr = std::fs::OpenOptions::new().write(true).open(&out_path_c).expect("sidecar open");
                let mut rowbuf = vec![0u8; BATCH * 48];
                let mut prevbuf = [0u8; 48];
                let mut batch_rq: Vec<u8> = Vec::with_capacity(1 << 16);
                let mut batch_done: Vec<(usize, u64)> = Vec::with_capacity(BATCH);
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
                    batch_rq.clear();
                    batch_done.clear();
                    let mut batch_rq_n = 0u64;
                    let mut batch_poison_n = 0u64;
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
                            let poisoned = matches!(lab.use_, crate::armlabel::LabelUse::DropPoison);
                            if poisoned {
                                batch_poison_n += 1;
                            } else if rootq_w_c.is_some() {
                                let parent = if let Some(conv) = chain_conv_for_prev(&chains_c, row) {
                                    if j > 0 {
                                        rec_board_conv(&rowbuf[(j - 1) * 48..j * 48], conv)
                                    } else if rd.seek(SeekFrom::Start(((row - 1) as u64) * 48)).is_ok()
                                        && rd.read_exact(&mut prevbuf).is_ok()
                                    {
                                        rec_board_conv(&prevbuf, conv)
                                    } else {
                                        board
                                    }
                                } else {
                                    board
                                };
                                if let Some(frame) = crate::armlabel::rootq_from_label(&lab, &parent, &board) {
                                    batch_rq.extend_from_slice(&frame);
                                    batch_rq_n += 1;
                                }
                            }
                            match lab.best {
                                Some(m) if !poisoned => crate::data::pack12(m.from as i16, m.to, m.is_clone(), false),
                                _ => 0,
                            }
                        };
                        let mut e4 = [0u8; 4];
                        e4[0..2].copy_from_slice(&best.to_le_bytes());
                        e4[2..4].copy_from_slice(&cp_static.to_le_bytes());
                        if wr.seek(SeekFrom::Start((row as u64) * 4)).is_ok() {
                            let _ = wr.write_all(&e4);
                        }
                        batch_done.push((word, bit));
                    }
                    let _ = wr.flush();
                    if let Some(rw) = &rootq_w_c {
                        if !batch_rq.is_empty() {
                            let _ = rw.lock().unwrap().write_all(&batch_rq);
                        }
                    }
                    for &(word, bit) in &batch_done {
                        done_words[word].fetch_or(bit, Ordering::Relaxed);
                    }
                    done_count.fetch_add(batch_done.len() as u64, Ordering::Relaxed);
                    if batch_rq_n > 0 {
                        rootq_frames.fetch_add(batch_rq_n, Ordering::Relaxed);
                    }
                    if batch_poison_n > 0 {
                        poison_dropped.fetch_add(batch_poison_n, Ordering::Relaxed);
                    }
                    my_batches += 1;
                    if my_batches % 32 == 0 {
                        flush_done_c(&done_words);
                        let dc = done_count.load(Ordering::Relaxed);
                        eprintln!(
                            "[gen-best] shard {shard_idx}/{shard_count} {} rows done ({:.0}/s) | rootQ={} poison={} in {:.0}s stopped={}",
                            dc,
                            dc as f64 / t0.elapsed().as_secs_f64().max(1.0),
                            rootq_frames.load(Ordering::Relaxed),
                            poison_dropped.load(Ordering::Relaxed),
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
        "[gen-best] done shard {shard_idx}/{shard_count}: {dc}/{total_rows} rows marked | rootQ={} poison_dropped={} in {:.0}s ({:.0}/s) stopped={} -> {out_path}",
        rootq_frames.load(Ordering::Relaxed),
        poison_dropped.load(Ordering::Relaxed),
        t0.elapsed().as_secs_f64(),
        dc as f64 / t0.elapsed().as_secs_f64().max(1.0),
        stopped.load(Ordering::Relaxed)
    );
    Ok(())
}

fn merge_sidecars<F: Fn(&str) -> Option<String>>(
    _args: &[String],
    f: &F,
    exp: &Option<String>,
    no_rootq: bool,
) -> Result<(), String> {
    let parts_str = f("--parts").ok_or("--parts a,b,c required")?;
    let parts: Vec<&str> = parts_str.split(',').filter(|s| !s.is_empty()).collect();
    let out_path = f("--out").ok_or("--out <merged.bin> required")?;
    if parts.is_empty() {
        return Err("--parts empty".into());
    }
    crate::genguard::check_inputs("gen-best", exp, parts.iter().copied())?;
    crate::genguard::check_output("gen-best", exp, &out_path)?;
    let rq_out_path = if no_rootq {
        None
    } else {
        let p = f("--rootq-out").unwrap_or_else(|| format!("{out_path}.rootq.bin"));
        crate::genguard::check_output("gen-best", exp, &p)?;
        Some(p)
    };
    let mut readers: Vec<std::io::BufReader<std::fs::File>> = Vec::new();
    for p in &parts {
        let len = std::fs::metadata(p).map_err(|e| e.to_string())?.len() as usize;
        if len % 4 != 0 {
            return Err(format!("part {p} size {len} not multiple of 4"));
        }
        readers.push(std::io::BufReader::new(std::fs::File::open(p).map_err(|e| e.to_string())?));
    }
    let mut rq_parts: Vec<String> = Vec::new();
    if let Some(_) = &rq_out_path {
        let mut missing: Vec<String> = Vec::new();
        for p in &parts {
            let rq_p = format!("{p}.rootq.bin");
            if std::path::Path::new(&rq_p).exists() {
                rq_parts.push(rq_p);
            } else {
                missing.push(rq_p);
            }
        }
        if !missing.is_empty() {
            if exp.is_none() {
                return Err(format!(
                    "gen-best --merge: missing companion root-Q sidecar(s) {} (LAWS D24b); pass --experiment NAME to merge without rootQ",
                    missing.join(", ")
                ));
            }
            eprintln!(
                "[gen-best] warning (--experiment): missing root-Q sidecars {}; skipping absent parts",
                missing.join(", ")
            );
        }
    }

    let count = parts.len();
    // Parts are preallocated to full total_rows entries each (stride zeros for
    // other shards), so the merged row count is one part's entry count.
    let total_rows = std::fs::metadata(parts[0]).map_err(|e| e.to_string())?.len() as usize / 4;
    if let Some(parent) = std::path::Path::new(&out_path).parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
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
    out.get_ref().sync_data().map_err(|e| e.to_string())?;

    let mut rq_bytes = 0u64;
    if let Some(rq_out) = &rq_out_path {
        if !rq_parts.is_empty() || exp.is_none() {
            if let Some(parent) = std::path::Path::new(rq_out).parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut rqo = std::io::BufWriter::with_capacity(
                1 << 20,
                std::fs::File::create(rq_out).map_err(|e| e.to_string())?,
            );
            for rq_p in &rq_parts {
                let mut rqr = std::io::BufReader::with_capacity(
                    1 << 20,
                    std::fs::File::open(rq_p).map_err(|e| e.to_string())?,
                );
                rq_bytes += std::io::copy(&mut rqr, &mut rqo).map_err(|e| e.to_string())?;
            }
            rqo.flush().map_err(|e| e.to_string())?;
            rqo.get_ref().sync_data().map_err(|e| e.to_string())?;
        }
    }
    eprintln!(
        "[gen-best] merged {written} rows from {} parts -> {out_path} (+ {rq_bytes} B rootQ -> {})",
        parts.len(),
        rq_out_path.as_deref().unwrap_or("none")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::gen_best;
    use titanium::board::Board;

    fn make_tdat(path: &std::path::Path, boards: &[Board]) {
        let mut buf = Vec::with_capacity(boards.len() * 48);
        for b in boards {
            let mut rec = [0u8; 48];
            rec[0..8].copy_from_slice(&b.occ[0].to_le_bytes());
            rec[8..16].copy_from_slice(&b.occ[1].to_le_bytes());
            rec[40] = b.turn;
            buf.extend_from_slice(&rec);
        }
        std::fs::write(path, &buf).unwrap();
    }

    fn unique_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("ti_genbest_{tag}_{}_{nanos}", std::process::id()))
    }

    #[test]
    fn standard_path_refuses_no_rootq_and_network() {
        let dir = unique_dir("refuse");
        let _ = std::fs::create_dir_all(&dir);
        let tdat = dir.join("tiny.tdat");
        make_tdat(&tdat, &[Board::start()]);
        let out = dir.join("out.bestmv");

        let e_no_rq = gen_best(&[
            "--tdat".into(),
            tdat.to_string_lossy().into_owned(),
            "--out".into(),
            out.to_string_lossy().into_owned(),
            "--no-rootq".into(),
        ])
        .unwrap_err();
        assert!(e_no_rq.contains("--no-rootq"), "got: {e_no_rq}");

        let e_net = gen_best(&[
            "--tdat".into(),
            tdat.to_string_lossy().into_owned(),
            "--out".into(),
            out.to_string_lossy().into_owned(),
            "--network".into(),
            "fake.tnn".into(),
        ])
        .unwrap_err();
        assert!(e_net.contains("--network"), "got: {e_net}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gen_best_emits_both_sidecars_and_merges() {
        let dir = unique_dir("merge");
        let exp_dir = dir.join("experiments");
        let _ = std::fs::create_dir_all(&exp_dir);
        let tdat = exp_dir.join("sample.tdat");

        // Build 4 boards in a chain starting from start position (>= 8 empties, >= 4 legal moves).
        let mut b0 = Board::start();
        let mut boards = Vec::new();
        for _ in 0..4 {
            boards.push(b0);
            let mv = b0.legal_moves().iter().find(|m| !m.is_pass()).unwrap();
            b0 = b0.make(mv);
        }
        make_tdat(&tdat, &boards);
        let chains = vec![crate::gamedata::Chain { start: 0, len: 4, conv: 1 }];
        crate::gamedata::write_chains(&exp_dir.join("sample.chains").to_string_lossy(), 4, &chains).unwrap();

        let p0 = exp_dir.join("part0.bestmv");
        let p1 = exp_dir.join("part1.bestmv");
        for (idx, p) in [(0usize, &p0), (1usize, &p1)] {
            gen_best(&[
                "--experiment".into(),
                "test_rootq".into(),
                "--tdat".into(),
                tdat.to_string_lossy().into_owned(),
                "--out".into(),
                p.to_string_lossy().into_owned(),
                "--shard-idx".into(),
                idx.to_string(),
                "--shard-count".into(),
                "2".into(),
                "--threads".into(),
                "1".into(),
            ])
            .unwrap();
            let rq_p = format!("{}.rootq.bin", p.to_string_lossy());
            assert!(std::fs::metadata(&rq_p).unwrap().len() > 0, "shard {idx} missing rootq frames");
        }

        let merged = exp_dir.join("merged.bestmv");
        gen_best(&[
            "--experiment".into(),
            "test_rootq".into(),
            "--merge".into(),
            "--parts".into(),
            format!("{},{}", p0.to_string_lossy(), p1.to_string_lossy()),
            "--out".into(),
            merged.to_string_lossy().into_owned(),
        ])
        .unwrap();

        assert_eq!(std::fs::metadata(&merged).unwrap().len(), 4 * 4);
        let merged_rq = format!("{}.rootq.bin", merged.to_string_lossy());
        let rq_bytes = std::fs::read(&merged_rq).unwrap();
        let rq0 = std::fs::read(format!("{}.rootq.bin", p0.to_string_lossy())).unwrap();
        let rq1 = std::fs::read(format!("{}.rootq.bin", p1.to_string_lossy())).unwrap();
        assert_eq!(rq_bytes.len(), rq0.len() + rq1.len());

        // Validate binary frame integrity: 4 `[body_len u32][body]` frames (body >= 36 bytes).
        let mut off = 0usize;
        let mut frames = 0usize;
        while off < rq_bytes.len() {
            assert!(off + 4 <= rq_bytes.len());
            let body_len = u32::from_le_bytes(rq_bytes[off..off + 4].try_into().unwrap()) as usize;
            assert!(body_len >= 36 && off + 4 + body_len <= rq_bytes.len());
            let n_moves = u16::from_le_bytes(rq_bytes[off + 38..off + 40].try_into().unwrap()) as usize;
            assert!(n_moves > 0);
            off += 4 + body_len;
            frames += 1;
        }
        assert_eq!(off, rq_bytes.len());
        assert_eq!(frames, 4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
