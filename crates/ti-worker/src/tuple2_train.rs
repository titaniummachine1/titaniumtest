//! Tuple2x2 eval trainer (D2553/D2554): 36 per-placement 2x2 ternary patterns
//! (81 each, 2916 inputs) -> 32ch accumulator -> SCReLU-pair trunk (32->32)
//! -> scalar cp. Main-net-shaped (T5B3 pattern) at squeezed-bot scale.
//! Target: phoenix .tdat cp (stm POV) clamp +-3000 /100. Optimiser: Muon (NS5)
//! on the embedding + Schedule-Free AdamW elsewhere (LAWS D5), exported on the
//! averaged iterate. Standard runs refuse subsets (LAWS A13).
//!   ti train tuple22 --tdat <train.tdat> --val <val.tdat> --out <dir>
//!                    [--max-pos N] [--bs B] [--lr F] [--muon-lr F] [--max-epochs E]
//!                    [--init-weights <float bin>] [--experiment NAME]
//! Bullet weights are column-major: value(row, col) at vec[col*rows + row].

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

pub const N_ANCH: usize = 36;
pub const N_PAT: usize = 81;
pub const N_IN: usize = N_ANCH * N_PAT; // 2916
pub const ACC_H: usize = 32;
pub const L1_H: usize = 32;
pub const L2_H: usize = 32;

#[derive(Clone, Copy)]
pub struct Tup2Item {
    pub pats: [u8; 36],
    pub y: f32,
}

/// stm-relative 2x2 raw pattern at anchor (ax, ay): cells (ax,ay),(ax+1,ay),
/// (ax,ay+1),(ax+1,ay+1) -> digits empty=0, me=1, opp=2; raw = d0+3*d1+9*d2+27*d3.
fn pats_of(me: u64, opp: u64) -> [u8; 36] {
    let mut out = [0u8; 36];
    let mut a = 0usize;
    for ay in 0..6u64 {
        for ax in 0..6u64 {
            let mut raw = 0u32;
            let mut p3 = 1u32;
            for &(dx, dy) in &[(0u64, 0u64), (1, 0), (0, 1), (1, 1)] {
                let s = (ay + dy) * 7 + (ax + dx);
                let v = if (me >> s) & 1 == 1 { 1 } else if (opp >> s) & 1 == 1 { 2 } else { 0 };
                raw += v * p3;
                p3 *= 3;
            }
            out[a] = raw as u8;
            a += 1;
        }
    }
    out
}

fn item_from_rec(rec: &[u8]) -> Option<Tup2Item> {
    let occ0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
    let occ1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
    let cp = f32::from_le_bytes(rec[20..24].try_into().unwrap());
    let stm = rec[40];
    if !cp.is_finite() || occ0 == 0 || occ1 == 0 {
        return None;
    }
    let (me, opp) = if stm == 0 { (occ0, occ1) } else { (occ1, occ0) };
    Some(Tup2Item { pats: pats_of(me, opp), y: cp.clamp(-3000.0, 3000.0) / 100.0 })
}

#[derive(Clone)]
struct Tup2Reader {
    path: String,
    seed: u64,
    take: usize,
}

impl bullet_trainer::reader::DataReader<Tup2Item> for Tup2Reader {
    fn read_chunks<F: FnMut(&[Tup2Item]) -> bool>(&self, skip_count: usize, mut f: F) {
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
        let mut buf: Vec<Tup2Item> = Vec::with_capacity(BLOCK);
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
        }
    }
}

fn load_val(path: &str, max: usize) -> Vec<Tup2Item> {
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

fn build_graph() -> (ModelInputsMapper<Tup2Item>, ModelDefinition) {
    let inputs = ModelInputs::default().add_dense("ids", (N_IN, 1)).add_dense("y", (1, 1));
    let mapper = ModelInputsMapper::build(&inputs, move |r: &Tup2Item, _step, (ids, y)| {
        ids.fill(0.0);
        for (a, &p) in r.pats.iter().enumerate() {
            ids[a * N_PAT + p as usize] = 1.0;
        }
        y[0] = r.y;
    });
    let defn = ModelDefinition::build(&inputs, move |b, (ids, y)| {
        let emb = b.new_weights("emb", (ACC_H, N_IN), InitSettings::Normal { mean: 0.0, stdev: 0.1 });
        let w1 = b.new_weights("w1", (L1_H, ACC_H), InitSettings::Zeroed);
        let b1 = b.new_weights("b1", (L1_H, 1), InitSettings::Zeroed);
        let w2 = b.new_weights("w2", (L2_H, 2 * L1_H), InitSettings::Zeroed);
        let b2 = b.new_weights("b2", (L2_H, 1), InitSettings::Zeroed);
        let wout = b.new_weights("wout", (1, 2 * L2_H), InitSettings::Zeroed);
        let bout = b.new_weights("bout", (1, 1), InitSettings::Zeroed);
        let acc = emb.matmul(ids);
        let h1pre = w1.matmul(acc) + b1;
        let h1 = h1pre.crelu().concat(h1pre.screlu());
        let h2pre = w2.matmul(h1) + b2;
        let h2 = h2pre.crelu().concat(h2pre.screlu());
        let out = wout.matmul(h2) + bout;
        let loss = out.power_error(y, 2.0).reduce_sum_batch();
        (Some(loss), vec![("out".to_string(), out)])
    });
    (mapper, defn)
}

#[derive(Clone)]
pub struct Tup2W {
    pub emb: Vec<f32>, // bullet col-major (ACC_H x N_IN): vec[id*ACC_H + d]
    pub w1: Vec<f32>,  // col-major (L1_H x ACC_H): vec[j*L1_H + i]
    pub b1: Vec<f32>,
    pub w2: Vec<f32>, // col-major (L2_H x 2*L1_H)
    pub b2: Vec<f32>,
    pub wout: Vec<f32>,
    pub bout: f32,
}

fn wget(w: &ModelWeights, id: &str) -> Vec<f32> {
    match &w.get(id).values {
        TValue::F32(v) => v.clone(),
        _ => panic!("weight {id} not f32"),
    }
}

fn extract(w: &ModelWeights) -> Tup2W {
    Tup2W {
        emb: wget(w, "emb"),
        w1: wget(w, "w1"),
        b1: wget(w, "b1"),
        w2: wget(w, "w2"),
        b2: wget(w, "b2"),
        wout: wget(w, "wout"),
        bout: wget(w, "bout")[0],
    }
}

fn load_graph(w: &mut ModelWeights, s: &Tup2W) {
    let _ = w.set("emb", TValue::F32(s.emb.clone()));
    let _ = w.set("w1", TValue::F32(s.w1.clone()));
    let _ = w.set("b1", TValue::F32(s.b1.clone()));
    let _ = w.set("w2", TValue::F32(s.w2.clone()));
    let _ = w.set("b2", TValue::F32(s.b2.clone()));
    let _ = w.set("wout", TValue::F32(s.wout.clone()));
    let _ = w.set("bout", TValue::F32(vec![s.bout]));
}

fn dump_w(s: &Tup2W) -> Vec<u8> {
    let mut out = Vec::new();
    for v in [&s.emb, &s.w1, &s.b1, &s.w2, &s.b2, &s.wout] {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for &x in v.iter() {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out.extend_from_slice(&s.bout.to_le_bytes());
    out
}

fn load_w(path: &str) -> Result<Tup2W, String> {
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
    let w1 = take(&mut p)?;
    let b1 = take(&mut p)?;
    let w2 = take(&mut p)?;
    let b2 = take(&mut p)?;
    let wout = take(&mut p)?;
    let bout = f32::from_le_bytes(d[p..p + 4].try_into().unwrap());
    if emb.len() != ACC_H * N_IN || w1.len() != L1_H * ACC_H || w2.len() != L2_H * 2 * L1_H {
        return Err("init weights shape mismatch".into());
    }
    Ok(Tup2W { emb, w1, b1, w2, b2, wout, bout })
}

fn crelu(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn forward(s: &Tup2W, pats: &[u8; 36]) -> f32 {
    let mut acc = [0f32; ACC_H];
    for (a, &p) in pats.iter().enumerate() {
        let base = (a * N_PAT + p as usize) * ACC_H;
        for d in 0..ACC_H {
            acc[d] += s.emb[base + d];
        }
    }
    let mut h1 = [0f32; 2 * L1_H];
    for i in 0..L1_H {
        let mut v = s.b1[i];
        for j in 0..ACC_H {
            v += s.w1[j * L1_H + i] * acc[j];
        }
        h1[i] = crelu(v);
        h1[L1_H + i] = crelu(v) * crelu(v);
    }
    let mut h2 = [0f32; 2 * L2_H];
    for i in 0..L2_H {
        let mut v = s.b2[i];
        for j in 0..2 * L1_H {
            v += s.w2[j * L2_H + i] * h1[j];
        }
        h2[i] = crelu(v);
        h2[L2_H + i] = crelu(v) * crelu(v);
    }
    let mut out = s.bout;
    for j in 0..2 * L2_H {
        out += s.wout[j] * h2[j];
    }
    out
}

fn val_metrics(s: &Tup2W, val: &[Tup2Item]) -> (f64, f64, f64) {
    let (mut se, mut ae, mut sign) = (0f64, 0f64, 0usize);
    for it in val {
        let pred = forward(s, &it.pats);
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

/// TPOL22: "TPOL22" + u32 ACC_H + u32 L1_H + u32 L2_H + f32 emb_scale
/// + emb i8 [N_IN*ACC_H] (bullet order, id-major blocks) + f32 trunk vecs.
fn export_tpol22(s: &Tup2W) -> Vec<u8> {
    let mut mx = 0f32;
    for &v in &s.emb {
        mx = mx.max(v.abs());
    }
    let scale = if mx > 0.0 { mx / 127.0 } else { 1.0 };
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"TPOL22");
    out.extend_from_slice(&(ACC_H as u32).to_le_bytes());
    out.extend_from_slice(&(L1_H as u32).to_le_bytes());
    out.extend_from_slice(&(L2_H as u32).to_le_bytes());
    out.extend_from_slice(&scale.to_le_bytes());
    for &v in &s.emb {
        out.push((v / scale).round().clamp(-127.0, 127.0) as i8 as u8);
    }
    for v in [&s.w1, &s.b1, &s.w2, &s.b2, &s.wout] {
        for &x in v.iter() {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out.extend_from_slice(&s.bout.to_le_bytes());
    out
}

/// 4-bit packed variant: [scale4 f32][emb nibbles][trunk f32 LE] -> raw deflate
/// -> 15-bit chars (U+3400..), the squeezed-bot payload form. Roundtrip-decoded
/// and asserted byte-identical before returning (D991 lesson: never ship an
/// unverified pack).
fn pack_tpol22_packed4(s: &Tup2W) -> Result<String, String> {
    use flate2::write::DeflateEncoder;
    use flate2::Compression;
    use std::io::Write as _;
    let mut mx = 0f32;
    for &v in &s.emb {
        mx = mx.max(v.abs());
    }
    let s4 = if mx > 0.0 { mx / 7.0 } else { 1.0 };
    let mut raw: Vec<u8> = Vec::new();
    raw.extend_from_slice(&s4.to_le_bytes());
    let mut i = 0;
    while i < s.emb.len() {
        let lo = (s.emb[i] / s4).round().clamp(-8.0, 7.0) as i32;
        let hi = if i + 1 < s.emb.len() { (s.emb[i + 1] / s4).round().clamp(-8.0, 7.0) as i32 } else { 0 };
        raw.push(((lo & 0xF) | ((hi & 0xF) << 4)) as u8);
        i += 2;
    }
    for v in [&s.w1, &s.b1, &s.w2, &s.b2, &s.wout] {
        for &x in v.iter() {
            raw.extend_from_slice(&x.to_le_bytes());
        }
    }
    raw.extend_from_slice(&s.bout.to_le_bytes());
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&raw).map_err(|e| e.to_string())?;
    let comp = enc.finish().map_err(|e| e.to_string())?;
    let mut chars = String::new();
    let (mut acc, mut nb) = (0u32, 0u32);
    for &b in &comp {
        acc |= (b as u32) << nb;
        nb += 8;
        while nb >= 15 {
            chars.push(char::from_u32(0x3400 + (acc & 0x7FFF)).unwrap());
            acc >>= 15;
            nb -= 15;
        }
    }
    if nb > 0 {
        chars.push(char::from_u32(0x3400 + acc).unwrap());
    }
    let (mut acc2, mut nb2) = (0u32, 0u32);
    let mut dec: Vec<u8> = Vec::new();
    for ch in chars.chars() {
        acc2 |= ((ch as u32) - 0x3400) << nb2;
        nb2 += 15;
        while nb2 >= 8 {
            dec.push((acc2 & 0xFF) as u8);
            acc2 >>= 8;
            nb2 -= 8;
        }
    }
    use flate2::read::DeflateDecoder;
    let mut back: Vec<u8> = Vec::new();
    DeflateDecoder::new(&dec[..]).read_to_end(&mut back).map_err(|e| e.to_string())?;
    if back != raw {
        return Err("packed4 roundtrip MISMATCH (refusing to export)".into());
    }
    Ok(chars)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let tdat = f("--tdat").ok_or("--tdat <train.tdat> required")?;
    let val_path = f("--val").ok_or("--val <val.tdat> required")?;
    let out = f("--out").ok_or("--out <dir> required")?;
    let experiment = f("--experiment");
    let max_pos = crate::flag_u64(args, "--max-pos").unwrap_or(u64::MAX) as usize;
    if experiment.is_none() && max_pos < 40_000_000 {
        return Err(format!("standard tuple22 needs --max-pos >= 40000000 (got {max_pos}); pass --experiment NAME for smoke runs"));
    }
    // LAWS D38/D39 machine guards: canonical corpus allowlist + no invented epoch caps.
    let _base = std::path::Path::new(&tdat).file_name().and_then(|s| s.to_str()).unwrap_or("");
    if experiment.is_none() && _base != "phoenix_55m_train.tdat" && _base != "train_v20.tdat" {
        return Err(format!("standard tuple22 corpus must be canonical phoenix_55m_train.tdat (LAWS D38; got {_base}); pass --experiment NAME for smoke runs"));
    }
    if experiment.is_none() {
        if let Some(me) = crate::flag_u64(args, "--max-epochs") {
            if me < 1000 {
                return Err(format!("--max-epochs {me} < 1000 refused (LAWS C15/D39: saturation stops training, no invented caps); pass --experiment NAME for smoke runs"));
            }
        }
    }
    if experiment.is_some() && !out.contains("experiments/") && !out.contains("experiments\\") {
        return Err(format!("--experiment output must be under an experiments/ folder (got {out})"));
    }
    let bs = crate::flag_u64(args, "--bs").unwrap_or(4096) as usize;
    let lr0 = crate::flag_f64(args, "--lr").unwrap_or(2e-3) as f32;
    let muon_lr0 = crate::flag_f64(args, "--muon-lr").unwrap_or(2e-3) as f32;
    let seed = crate::flag_u64(args, "--seed").unwrap_or(7);
    let max_epochs = crate::flag_u64(args, "--max-epochs").unwrap_or(1000) as usize; // LAWS C15: no epoch cap; saturation (flat>=4) stops the run

    let total_rows = (std::fs::metadata(&tdat).map_err(|e| e.to_string())?.len() / 48) as usize;
    let take = max_pos.min(total_rows);
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let val_rows = load_val(&val_path, 600_000);
    println!("[tuple22] train rows {take}/{total_rows} val {} experiment={experiment:?}", val_rows.len());

    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let (mapper, defn) = build_graph();
    let mut weights = ModelWeights::new(&defn, seed);
    if let Some(ip) = f("--init-weights") {
        let w0 = load_w(&ip)?;
        load_graph(&mut weights, &w0);
        println!("[tuple22] init weights from {ip}");
    }
    { let iw = extract(&weights); let (m0, a0, s0) = val_metrics(&iw, &val_rows); println!("[tuple22] init val mse {m0:.4} mae {a0:.0}cp sign {s0:.3}"); }
    let reg = crate::gpusf::SfReg::<_>::default();
    let params = crate::gpumuon::MuonSfParams {
        sf: crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() },
        shapes: vec![crate::gpumuon::MuonShape { name: "emb".into(), size: ACC_H * N_IN, rows: ACC_H, cols: N_IN, buckets: 1 }],
        muon_lr: muon_lr0,
        lr0,
        mom: 0.95,
    };
    let mut opt = Optimiser::<_, crate::gpumuon::MuonSfAdamW<_>>::new(defn, weights, device, params).map_err(|e| format!("{e:?}"))?;
    let reader = Tup2Reader { path: tdat.clone(), seed, take };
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
    let out_tpol_cb = format!("{out}/tuple22.tpol22");
    let mut best_mse = f64::MAX;
    let mut flat = 0usize;
    let reg_cb = reg.clone();
    train(&mut opt, schedule, loader, |_, _, _| {}, move |o, step| {
        let cpu = o.cpu_weights().expect("sync weights");
        let avg = crate::gpusf::averaged_weights(&reg_cb, &cpu).expect("sf averaged");
        let w = extract(&avg);
        let (mse, mae, sgn) = val_metrics(&w, &val_cb);
        println!("[tuple22] sb {} val mse {mse:.4} mae {mae:.0}cp sign {sgn:.3}", step.superbatch());
        if step.superbatch() == 1 && sgn < 0.55 { eprintln!("[tuple22] WARNING sb1 sign {sgn:.3} < 0.55 - layout/target sanity check recommended"); }
        if mse < best_mse - 1e-5 {
            best_mse = mse;
            flat = 0;
            let _ = std::fs::write(&out_best_cb, dump_w(&w));
            let _ = std::fs::write(&out_tpol_cb, export_tpol22(&w));
        } else {
            flat += 1;
            if flat >= 4 {
                eprintln!("[tuple22] EARLY STOP at sb {}: 4 epochs without val gain; best mse {best_mse:.4}", step.superbatch());
                std::process::exit(0);
            }
        }
    })
    .map_err(|e| format!("{e:?}"))?;
    let bestw = load_w(&out_best)?;
    let (mse, mae, sgn) = val_metrics(&bestw, &val_rows);
    let tpol = export_tpol22(&bestw);
    let p = format!("{out}/tuple22.tpol22");
    std::fs::write(&p, &tpol).map_err(|e| e.to_string())?;
    println!("[tuple22] done val mse {mse:.4} mae {mae:.0}cp sign {sgn:.3}");
    println!("[tuple22] wrote {p} ({} B) sha256 {}", tpol.len(), crate::hash::file_label(&p));
    let packed = pack_tpol22_packed4(&bestw)?;
    let pp = format!("{out}/tuple22.packed4.txt");
    std::fs::write(&pp, &packed).map_err(|e| e.to_string())?;
    println!("[tuple22] wrote {pp} ({} chars, roundtrip OK)", packed.chars().count());
    let prov = format!("arch TPOL22 acc{ACC_H} l1{L1_H} l2{L2_H} train_rows {take} val_rows {}\nval mse {mse:.5} mae_cp {mae:.1} sign {sgn:.4}\nexperiment {}\n", val_rows.len(), experiment.as_deref().unwrap_or("none"));
    std::fs::write(format!("{p}.prov"), prov).map_err(|e| e.to_string())?;
    Ok(())
}
