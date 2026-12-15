//! Tuple32 eval trainer (friend design D2538): 3x3 BorderD4 tuples -> H-wide
//! accumulator (sum of per-square embeddings) -> scalar output, no buckets.
//! Target: phoenix .tdat cp (stm POV), clamped +-3000cp, scaled /100. Optimiser:
//! Muon (NS5) on the embedding matrix + Schedule-Free AdamW elsewhere (LAWS D5),
//! exported on the averaged iterate. Standard runs refuse subsets (LAWS A13):
//! --max-pos must cover the whole train file (default: all rows).
//!   ti train tuple32 --tdat <train.tdat> --val <val.tdat> --out <dir>
//!                    [--hidden 32] [--bs B] [--lr F] [--muon-lr F] [--max-epochs E]
//!                    [--init-weights <float bin>] [--experiment NAME]

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use bullet_compiler::tensor::TValue;
use bullet_gpu::runtime::Device;
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights},
    optimiser::Optimiser,
    reader::ReadMapLoader,
    run::{DefaultDevice, TrainingSchedule, TrainingSteps, train},
};
use titanium::pat3::{self, BORDER_D4_TOTAL};

#[derive(Clone, Copy)]
pub struct TupItem {
    pub ids: [u16; 49],
    pub y: f32,
}

fn item_from_rec(rec: &[u8]) -> Option<TupItem> {
    let occ0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
    let occ1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
    let cp = f32::from_le_bytes(rec[20..24].try_into().unwrap());
    let stm = rec[40];
    if !cp.is_finite() || occ0 == 0 || occ1 == 0 {
        return None;
    }
    let (me, opp) = if stm == 0 { (occ0, occ1) } else { (occ1, occ0) };
    let mut ids = [0u16; 49];
    pat3::extract_49_border_d4(me, opp, &mut ids);
    Some(TupItem { ids, y: cp.clamp(-3000.0, 3000.0) / 100.0 })
}

#[derive(Clone)]
struct TupReader {
    path: String,
    seed: u64,
    take: usize,
}

impl bullet_trainer::reader::DataReader<TupItem> for TupReader {
    fn read_chunks<F: FnMut(&[TupItem]) -> bool>(&self, skip_count: usize, mut f: F) {
        let mut file = match std::fs::File::open(&self.path) {
            Ok(v) => v,
            Err(_) => return,
        };
        let total = (file.metadata().map(|m| m.len()).unwrap_or(0) / 48) as usize;
        let take = self.take.min(total);
        const BLOCK: usize = 8192;
        let nblocks = take.div_ceil(BLOCK);
        let mut s = (self.seed ^ (skip_count as u64).wrapping_mul(0x9E37_79B9_7C15_4F)) | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut order: Vec<usize> = (0..nblocks).collect();
        let mut buf: Vec<TupItem> = Vec::with_capacity(BLOCK);
        let mut rec = [0u8; 48];
        'pass: loop {
        for i in (1..nblocks).rev() {
            order.swap(i, (next() % (i as u64 + 1)) as usize);
        }
        for &b in &order {
            buf.clear();
            let start = b * BLOCK;
            let cnt = BLOCK.min(take - start);
            if file.seek(SeekFrom::Start((start * 48) as u64)).is_err() {
                return;
            }
            for _ in 0..cnt {
                if file.read_exact(&mut rec).is_err() {
                    break;
                }
                if let Some(it) = item_from_rec(&rec) {
                    buf.push(it);
                }
            }
            if f(&buf) {
                return;
            }
        }
        } // 'pass: reshuffle and cycle forever (trainer stops by schedule)
    }
}

fn load_val(path: &str, max: usize) -> Vec<TupItem> {
    let mut file = match std::fs::File::open(path) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    let mut rec = [0u8; 48];
    while out.len() < max && file.read_exact(&mut rec).is_ok() {
        if let Some(it) = item_from_rec(&rec) {
            out.push(it);
        }
    }
    out
}

fn build_graph(hidden: usize) -> (ModelInputsMapper<TupItem>, ModelDefinition) {
    let inputs = ModelInputs::default()
        .add_dense("ids", (BORDER_D4_TOTAL, 1))
        .add_dense("y", (1, 1));
    let mapper = ModelInputsMapper::build(&inputs, move |r: &TupItem, _step, (ids, y)| {
        ids.fill(0.0);
        for &id in r.ids.iter() {
            ids[id as usize] += 1.0;
        }
        y[0] = r.y;
    });
    let defn = ModelDefinition::build(&inputs, move |b, (ids, y)| {
        let emb = b.new_weights("emb", (hidden, BORDER_D4_TOTAL), InitSettings::Normal { mean: 0.0, stdev: 0.1 });
        let w = b.new_weights("w", (1, hidden), InitSettings::Zeroed);
        let bias = b.new_weights("bias", (1, 1), InitSettings::Zeroed);
        let acc = emb.matmul(ids);
        let out = w.matmul(acc) + bias;
        let loss = out.power_error(y, 2.0).reduce_sum_batch();
        (Some(loss), vec![("out".to_string(), out)])
    });
    (mapper, defn)
}

#[derive(Clone)]
pub struct TupW {
    pub emb: Vec<f32>, // bullet column-major (H x 3321): emb[id*H + d]
    pub w: Vec<f32>,
    pub b: f32,
    pub hidden: usize,
}

fn wget(w: &ModelWeights, id: &str) -> Vec<f32> {
    match &w.get(id).values {
        TValue::F32(v) => v.clone(),
        _ => panic!("weight {id} not f32"),
    }
}

fn extract(w: &ModelWeights, hidden: usize) -> TupW {
    TupW { emb: wget(w, "emb"), w: wget(w, "w"), b: wget(w, "bias")[0], hidden }
}

fn load_graph(w: &mut ModelWeights, s: &TupW) {
    let _ = w.set("emb", TValue::F32(s.emb.clone()));
    let _ = w.set("w", TValue::F32(s.w.clone()));
    let _ = w.set("bias", TValue::F32(vec![s.b]));
}

fn dump_w(s: &TupW) -> Vec<u8> {
    let mut out = Vec::new();
    for v in [&s.emb, &s.w] {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for &x in v.iter() {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out.extend_from_slice(&s.b.to_le_bytes());
    out
}

fn load_w(path: &str, hidden: usize) -> Result<TupW, String> {
    let d = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut p = 0usize;
    let mut take = |p: &mut usize| -> Result<Vec<f32>, String> {
        let n = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap()) as usize;
        *p += 4;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(f32::from_le_bytes(d[*p..*p + 4].try_into().unwrap()));
            *p += 4;
        }
        Ok(v)
    };
    let emb = take(&mut p)?;
    let w = take(&mut p)?;
    let b = f32::from_le_bytes(d[p..p + 4].try_into().unwrap());
    if emb.len() != hidden * BORDER_D4_TOTAL || w.len() != hidden {
        return Err(format!("init weights shape mismatch (emb {}, w {})", emb.len(), w.len()));
    }
    Ok(TupW { emb, w, b, hidden })
}

/// Bullet stores (rows, cols) weights column-major: emb index = id*H + d
/// (same convention as pol2_train PolW). Engine TPOL32 layout is also [id*H+d].
/// Export TPOL32: header + i8 emb in engine layout [id*H+d], w f32, b f32.
fn export_tpol32(s: &TupW) -> Vec<u8> {
    let h = s.hidden;
    let mut mx = 0f32;
    for &v in &s.emb {
        mx = mx.max(v.abs());
    }
    let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"TPOL32");
    out.extend_from_slice(&(h as u32).to_le_bytes());
    out.extend_from_slice(&scale.to_le_bytes());
    for &v in &s.emb {
        out.push((v / scale).round().clamp(-127.0, 127.0) as i8 as u8);
    }
    for &v in &s.w {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&s.b.to_le_bytes());
    out
}

fn val_metrics(s: &TupW, val: &[TupItem]) -> (f64, f64, f64) {
    let h = s.hidden;
    let (mut se, mut ae, mut sign) = (0f64, 0f64, 0usize);
    for it in val {
        let mut acc = vec![0f32; h];
        for &id in it.ids.iter() {
            for d in 0..h {
                acc[d] += s.emb[id as usize * h + d];
            }
        }
        let pred: f32 = acc.iter().zip(s.w.iter()).map(|(a, w)| a * w).sum::<f32>() + s.b;
        let e = (pred - it.y) as f64;
        se += e * e;
        ae += e.abs();
        if (pred > 0.0) == (it.y > 0.0) {
            sign += 1;
        }
    }
    let n = val.len().max(1) as f64;
    (se / n, ae / n * 100.0, sign as f64 / n)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let tdat = f("--tdat").ok_or("--tdat <train.tdat> required")?;
    let val_path = f("--val").ok_or("--val <val.tdat> required")?;
    let out = f("--out").ok_or("--out <dir> required")?;
    let experiment = f("--experiment");
    let hidden: usize = crate::flag_u64(args, "--hidden").unwrap_or(32) as usize;
    if hidden != 32 && hidden != 64 {
        return Err(format!("--hidden must be 32 or 64 (got {hidden})"));
    }
    let max_pos = crate::flag_u64(args, "--max-pos").unwrap_or(u64::MAX) as usize;
    // LAWS A13: standard runs take the whole train file.
    if experiment.is_none() && max_pos < 40_000_000 {
        return Err(format!("standard tuple32 needs --max-pos >= 40000000 (got {max_pos}); pass --experiment NAME for smoke runs"));
    }
    if experiment.is_some() && !out.contains("experiments/") && !out.contains("experiments\\") {
        return Err(format!("--experiment output must be under an experiments/ folder (got {out})"));
    }
    let bs = crate::flag_u64(args, "--bs").unwrap_or(4096) as usize;
    let lr0 = crate::flag_f64(args, "--lr").unwrap_or(2e-3) as f32;
    let muon_lr0 = crate::flag_f64(args, "--muon-lr").unwrap_or(2e-3) as f32;
    let seed = crate::flag_u64(args, "--seed").unwrap_or(7);
    let max_epochs = crate::flag_u64(args, "--max-epochs").unwrap_or(1000) as usize; // LAWS C15: no epoch cap; saturation (flat>=4) stops the run
    // LAWS D38/D39 machine guards: canonical corpus allowlist + no invented epoch caps.
    let _base = std::path::Path::new(&tdat).file_name().and_then(|s| s.to_str()).unwrap_or("");
    if experiment.is_none() && _base != "phoenix_55m_train.tdat" && _base != "train_v20.tdat" {
        return Err(format!("standard tuple32 corpus must be canonical phoenix_55m_train.tdat (LAWS D38; got {_base}); pass --experiment NAME for smoke runs"));
    }
    if experiment.is_none() {
        if let Some(me) = crate::flag_u64(args, "--max-epochs") {
            if me < 1000 {
                return Err(format!("--max-epochs {me} < 1000 refused (LAWS C15/D39: saturation stops training, no invented caps); pass --experiment NAME for smoke runs"));
            }
        }
    }

    let total_rows = (std::fs::metadata(&tdat).map_err(|e| e.to_string())?.len() / 48) as usize;
    let take = max_pos.min(total_rows);
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let val_rows = load_val(&val_path, 600_000);
    println!("[tuple32] train rows {take}/{total_rows} val {} hidden {hidden} experiment={experiment:?}", val_rows.len());

    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let (mapper, defn) = build_graph(hidden);
    let mut weights = ModelWeights::new(&defn, seed);
    if let Some(ip) = f("--init-weights") {
        let w0 = load_w(&ip, hidden)?;
        load_graph(&mut weights, &w0);
        println!("[tuple32] init weights from {ip}");
    }
    { let iw = extract(&weights, hidden); let (m0, a0, s0) = val_metrics(&iw, &val_rows); println!("[tuple32] init val mse {m0:.4} mae {a0:.0}cp sign {s0:.3}"); }
    let reg = crate::gpusf::SfReg::<_>::default();
    let params = crate::gpumuon::MuonSfParams {
        sf: crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() },
        shapes: vec![crate::gpumuon::MuonShape { name: "emb".into(), size: hidden * BORDER_D4_TOTAL, rows: hidden, cols: BORDER_D4_TOTAL, buckets: 1 }],
        muon_lr: muon_lr0,
        lr0,
        mom: 0.95,
    };
    let mut opt = Optimiser::<_, crate::gpumuon::MuonSfAdamW<_>>::new(defn, weights, device, params).map_err(|e| format!("{e:?}"))?;
    let reader = TupReader { path: tdat.clone(), seed, take };
    let loader = ReadMapLoader::new(reader, mapper, 4);
    let epochs_per = ((take + bs - 1) / bs).max(1);
    let schedule = TrainingSchedule {
        steps: TrainingSteps { batch_size: bs, batches_per_superbatch: epochs_per, start_superbatch: 1, end_superbatch: max_epochs },
        log_rate: 2000,
        lr_schedule: Box::new(move |s| crate::gpu::lr_at(s.total_batches(), epochs_per * max_epochs, lr0, lr0 * 0.02, 100)),
        track_grad_norms: false,
    };
    let val_cb = val_rows.clone();
    let out_best = format!("{out}/best_weights.bin");
    let out_best_cb = out_best.clone();
    let out_tpol_cb = format!("{out}/tuple32.tpol32");
    let mut best_mse = f64::MAX;
    let mut flat = 0usize;
    let reg_cb = reg.clone();
    train(&mut opt, schedule, loader, |_, _, _| {}, move |o, step| {
        let cpu = o.cpu_weights().expect("sync weights");
        let avg = crate::gpusf::averaged_weights(&reg_cb, &cpu).expect("sf averaged");
        let w = extract(&avg, hidden);
        let (mse, mae, sgn) = val_metrics(&w, &val_cb);
        println!("[tuple32] sb {} val mse {mse:.4} mae {mae:.0}cp sign {sgn:.3}", step.superbatch());
        if step.superbatch() == 1 && sgn < 0.55 { eprintln!("[tuple32] WARNING sb1 sign {sgn:.3} < 0.55 - layout/target sanity check recommended"); }
        if mse < best_mse - 1e-5 {
            best_mse = mse;
            flat = 0;
            let _ = std::fs::write(&out_best_cb, dump_w(&w));
            let _ = std::fs::write(&out_tpol_cb, export_tpol32(&w));
        } else {
            flat += 1;
            if flat >= 4 {
                eprintln!("[tuple32] EARLY STOP at sb {}: 4 epochs without val gain; best mse {best_mse:.4}", step.superbatch());
                std::process::exit(0);
            }
        }
    })
    .map_err(|e| format!("{e:?}"))?;
    let bestw = load_w(&out_best, hidden)?;
    let (mse, mae, sgn) = val_metrics(&bestw, &val_rows);
    let tpol = export_tpol32(&bestw);
    let p = format!("{out}/tuple32.tpol32");
    std::fs::write(&p, &tpol).map_err(|e| e.to_string())?;
    println!("[tuple32] done val mse {mse:.4} mae {mae:.0}cp sign {sgn:.3}");
    println!("[tuple32] wrote {p} ({} B) sha256 {}", tpol.len(), crate::hash::file_label(&p));
    let prov = format!("arch TPOL32 hidden {hidden} train_rows {take} val_rows {}\nval mse {mse:.5} mae_cp {mae:.1} sign {sgn:.4}\nexperiment {}\n", val_rows.len(), experiment.as_deref().unwrap_or("none"));
    std::fs::write(format!("{p}.prov"), prov).map_err(|e| e.to_string())?;
    Ok(())
}
