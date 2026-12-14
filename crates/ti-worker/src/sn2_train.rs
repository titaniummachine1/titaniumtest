//! SmallNet-v2 (TSN4) trainer (D2366/D2371): ZX-64 trunk -> i8 pair hidden (H=20) ->
//! per-bucket triple head (mu, d_hi, d_lo) + 8-scalar global skip, trained on frontier
//! pairs (parent, all legal children, engine-loaded t5b4p cp) with L1 on mu and pinball
//! on stop-grad residuals. Phase 2 = QAT: clip_pass_through_grad + faux_quantise (STE)
//! on dense weights [-127,127] and post-activation values [0,127] (bullet qat.rs).
//! Two invocations (C15 stops via process exit like gpu_tnn5, each phase atomic):
//!   ti train smallnet2 --pairs <frontier.bin> --out <dir> [--max-pairs N] [--bs B]
//!                      [--lr F] [--muon-lr F] [--seed S] [--max-epochs E] [--experiment NAME]
//!   ti train smallnet2 --pairs <frontier.bin> --out <dir> --qat --init-weights <phase1.bin> [...]
//! Phase 1 writes best_weights.bin (f32 masters); --qat writes smallnet2.tsn (+ .prov).

use std::sync::Arc;

use bullet_compiler::tensor::TValue;
use bullet_gpu::runtime::{Device, Gpu};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights},
    optimiser::Optimiser,
    reader::ReadMapLoader,
    run::{DefaultDevice, TrainingSchedule, TrainingSteps, train},
};
use titanium::board::Board;

pub const SN2_NB: usize = 32;
pub const SN2_W: usize = 64;
pub const SN2_H: usize = 20;
pub const SN2_G: usize = 8;
const NWIN: usize = 36;
const NROWS: usize = 2916;
const REC: usize = 72;

#[derive(Clone, Copy)]
pub struct PairRec {
    pub c0: u64,
    pub c1: u64,
    pub cblk: u64,
    pub cturn: u8,
    pub cp: f32,
}

pub fn load_pairs(path: &str, max_n: usize) -> Result<Vec<PairRec>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let total = bytes.len() / REC;
    let stride = (total / max_n.max(1)).max(1);
    let mut out = Vec::with_capacity(max_n.min(total));
    let u = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let mut i = 0usize;
    while i < total {
        let r = &bytes[i * REC..(i + 1) * REC];
        out.push(PairRec {
            c0: u(r, 32),
            c1: u(r, 40),
            cblk: u(r, 48),
            cturn: r[56],
            cp: i32::from_le_bytes(r[60..64].try_into().unwrap()) as f32,
        });
        i += stride;
    }
    Ok(out)
}

/// ZX window ids (stm-relative), mirroring engine `pat4` + 3^4 state code.
fn win_ids(own: u64, opp: u64) -> [i32; NWIN] {
    fn pat4(bb: u64, off: usize) -> usize {
        let x = bb >> off;
        ((x & 3) | ((x >> 5) & 0b1100)) as usize
    }
    let mut ids = [0i32; NWIN];
    for w in 0..NWIN {
        let off = 7 * (w / 6) + (w % 6);
        let (us, them) = (pat4(own, off), pat4(opp, off));
        let mut state = 0usize;
        let mut pw = 1usize;
        for k in 0..4 {
            state += (((us >> k) & 1) + 2 * ((them >> k) & 1)) * pw;
            pw *= 3;
        }
        ids[w] = (w * 81 + state) as i32;
    }
    ids
}

/// globals8 (stm-relative): own, opp, delta, max_gain, dest_fc, dest_fj, dest_ec, dest_ej
/// with GLOBAL_DIV3 divisors — identical picks to engine `tsn4_globals8`.
fn globals8(r: &PairRec) -> [f32; SN2_G] {
    let b = Board::from_occ(r.c0, r.c1, r.cblk, r.cturn);
    let (_, _, gi) = crate::globals30::global_features_int30(&b);
    let div = crate::globals30::GLOBAL_DIV3;
    [gi[0] as f32 / div[0] as f32, gi[1] as f32 / div[1] as f32, gi[2] as f32 / div[2] as f32, gi[5] as f32 / div[5] as f32, gi[26] as f32 / div[26] as f32, gi[27] as f32 / div[27] as f32, gi[28] as f32 / div[28] as f32, gi[29] as f32 / div[29] as f32]
}

fn bucket_of(r: &PairRec) -> usize {
    let empties = 49 - (r.c0 | r.c1 | r.cblk).count_ones() as usize;
    (empties * SN2_NB / 50).min(SN2_NB - 1)
}

#[derive(Clone)]
struct PairReader {
    rows: Arc<Vec<PairRec>>,
    seed: u64,
}

impl bullet_trainer::reader::DataReader<PairRec> for PairReader {
    fn read_chunks<F: FnMut(&[PairRec]) -> bool>(&self, skip_count: usize, mut f: F) {
        let mut s = (self.seed ^ (skip_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let n = self.rows.len();
        let mut idx: Vec<usize> = (0..n).collect();
        loop {
            for i in (1..n).rev() {
                idx.swap(i, (next() % (i as u64 + 1)) as usize);
            }
            let mut buf: Vec<PairRec> = Vec::with_capacity(8192);
            for chunk in idx.chunks(8192) {
                buf.clear();
                buf.extend(chunk.iter().map(|&i| self.rows[i]));
                if !f(&buf) {
                    return;
                }
            }
        }
    }
}

/// Graph builder. `qat`: Some((s_hw, s_head)) enables clip+faux-quant (STE) on dense
/// weights and post-activation pair values (u8 step 1/127) — phase 2 only.
fn build_graph(qat: Option<(f32, f32)>) -> (ModelInputsMapper<PairRec>, ModelDefinition) {
    let inputs = ModelInputs::default()
        .add_sparse("win", (NROWS, 1), NWIN)
        .add_sparse("bucket", (SN2_NB, 1), 1)
        .add_dense("glob", (SN2_G, 1))
        .add_dense("target", (1, 1))
        .add_dense("wt", (1, 1))
        .add_dense("one", (1, 1));
    let mapper = ModelInputsMapper::build(
        &inputs,
        move |r: &PairRec, _step, (((((win, bk), glob), target), wt), one)| {
            let occ = [r.c0, r.c1];
            let own = occ[r.cturn as usize];
            let opp = occ[(r.cturn ^ 1) as usize];
            win.copy_from_slice(&win_ids(own, opp));
            bk[0] = bucket_of(r) as i32;
            glob.copy_from_slice(&globals8(r));
            target[0] = r.cp.clamp(-3000.0, 3000.0) / 400.0;
            wt[0] = 1.0;
            one[0] = 1.0;
        },
    );
    let defn = ModelDefinition::build(&inputs, move |b, (((((win, bucket), glob), target), wt), one)| {
        let ft = b.new_weights("ft", (SN2_W, NROWS), InitSettings::Normal { mean: 0.0, stdev: 0.05 });
        let fb = b.new_weights("fb", (SN2_W, 1), InitSettings::Zeroed);
        let mut hw = b.new_weights("hw", (SN2_H, SN2_W + 1), InitSettings::Normal { mean: 0.0, stdev: 0.1 });
        let mut head = b.new_weights("head", (3 * SN2_NB, 2 * SN2_H + 1), InitSettings::Normal { mean: 0.0, stdev: 0.05 });
        let skip = b.new_weights("headskip", (3 * SN2_NB, SN2_G), InitSettings::Zeroed);
        if let Some((s_hw, s_head)) = qat {
            hw = hw.clip_pass_through_grad(-127.0 * s_hw, 127.0 * s_hw).faux_quantise(1.0 / s_hw, true);
            head = head.clip_pass_through_grad(-127.0 * s_head, 127.0 * s_head).faux_quantise(1.0 / s_head, true);
        }
        let acc = ft.matmul(win) + fb.matmul(one);
        let acc_aug = acc.concat(one);
        let hpre = hw.matmul(acc_aug);
        let qc = hpre.crelu();
        let mut pair = qc.concat(qc.screlu());
        if qat.is_some() {
            pair = pair.faux_quantise(127.0, true);
        }
        let pair_aug = pair.concat(one);
        let y96 = head.matmul(pair_aug) + skip.matmul(glob);
        let y = y96.select(bucket);
        let mu = y.slice_rows(0, 1);
        let dhi = y.slice_rows(1, 2);
        let dlo = y.slice_rows(2, 3);
        let mu_sg = mu.detach();
        let l_mu = ((mu - target).abs() * wt).reduce_sum_batch();
        let e_hi = (target - mu_sg).relu() - dhi.relu();
        let l_hi = ((e_hi.relu() * 0.98 + (e_hi * -1.0).relu() * 0.02) * wt).reduce_sum_batch();
        let e_lo = (mu_sg - target).relu() - dlo.relu();
        let l_lo = ((e_lo.relu() * 0.02 + (e_lo * -1.0).relu() * 0.98) * wt).reduce_sum_batch();
        let loss = l_mu + l_hi + l_lo;
        (Some(loss), vec![("mu".to_string(), mu), ("dhi".to_string(), dhi), ("dlo".to_string(), dlo)])
    });
    (mapper, defn)
}

/// Extracted f32 master weights. Layouts: ft feature-major [id*64+c]; hw col-major
/// (65 cols x 20 rows): hw[c*20+h]; head col-major (41 x 96): head[c*96+o];
/// headskip col-major (8 x 96): headskip[j*96+o]; fb [64].
#[derive(Clone)]
pub struct Sn2W {
    pub ft: Vec<f32>,
    pub fb: Vec<f32>,
    pub hw: Vec<f32>,
    pub head: Vec<f32>,
    pub headskip: Vec<f32>,
}

fn wget(w: &ModelWeights, id: &str) -> Vec<f32> {
    match &w.get(id).values {
        TValue::F32(v) => v.clone(),
        _ => panic!("weight {id} not f32"),
    }
}

fn extract(w: &ModelWeights) -> Sn2W {
    Sn2W { ft: wget(w, "ft"), fb: wget(w, "fb"), hw: wget(w, "hw"), head: wget(w, "head"), headskip: wget(w, "headskip") }
}

fn set_w(w: &mut ModelWeights, id: &str, v: &[f32]) {
    assert!(w.set(id, TValue::F32(v.to_vec())), "weight {id} not in graph");
}

fn load_graph(w: &mut ModelWeights, s: &Sn2W) {
    set_w(w, "ft", &s.ft);
    set_w(w, "fb", &s.fb);
    set_w(w, "hw", &s.hw);
    set_w(w, "head", &s.head);
    set_w(w, "headskip", &s.headskip);
}

pub fn dump_w(w: &Sn2W) -> Vec<u8> {
    let mut out = Vec::new();
    for v in [&w.ft, &w.fb, &w.hw, &w.head, &w.headskip] {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for &x in v.iter() {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out
}

pub fn load_w(path: &str) -> Result<Sn2W, String> {
    let d = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut p = 0usize;
    let mut take = |p: &mut usize| -> Result<Vec<f32>, String> {
        let n = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap()) as usize;
        *p += 4;
        let v = d[*p..*p + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        *p += 4 * n;
        Ok(v)
    };
    Ok(Sn2W { ft: take(&mut p)?, fb: take(&mut p)?, hw: take(&mut p)?, head: take(&mut p)?, headskip: take(&mut p)? })
}

/// CPU f32 forward (phase-1 graph semantics, no quantization).
pub fn forward_f32(w: &Sn2W, r: &PairRec) -> (f32, f32, f32) {
    let occ = [r.c0, r.c1];
    let ids = win_ids(occ[r.cturn as usize], occ[(r.cturn ^ 1) as usize]);
    let mut acc = [0f32; SN2_W];
    for (j, a) in acc.iter_mut().enumerate() {
        *a = w.fb[j];
    }
    for id in ids {
        let row = &w.ft[id as usize * SN2_W..(id as usize + 1) * SN2_W];
        for j in 0..SN2_W {
            acc[j] += row[j];
        }
    }
    let mut pair = [0f32; 2 * SN2_H];
    for h in 0..SN2_H {
        let mut s = w.hw[SN2_W * SN2_H + h];
        for c in 0..SN2_W {
            s += w.hw[c * SN2_H + h] * acc[c];
        }
        let qc = s.clamp(0.0, 1.0);
        pair[h] = qc;
        pair[SN2_H + h] = qc * qc;
    }
    let bk = bucket_of(r);
    let g = globals8(r);
    let mut out = [0f32; 3];
    for k in 0..3 {
        let o = bk * 3 + k;
        let mut s = w.head[(2 * SN2_H) * (3 * SN2_NB) + o];
        for c in 0..2 * SN2_H {
            s += w.head[c * (3 * SN2_NB) + o] * pair[c];
        }
        for j in 0..SN2_G {
            s += w.headskip[j * (3 * SN2_NB) + o] * g[j];
        }
        out[k] = s;
    }
    (out[0], out[1].max(0.0), out[2].max(0.0))
}

/// Per-tensor symmetric scales from masters.
pub fn scales(w: &Sn2W) -> (f32, f32) {
    let mx = |v: &[f32]| v.iter().cloned().fold(0f32, f32::max).abs();
    ((mx(&w.hw) / 127.0).max(1e-6), (mx(&w.head) / 127.0).max(1e-6))
}

/// Engine-exact quantized forward simulation (mirror of `SmallNet2::forward_triple`).
pub fn forward_qsim(w: &Sn2W, r: &PairRec, s_hw: f32, s_head: f32) -> (f32, f32, f32) {
    let occ = [r.c0, r.c1];
    let ids = win_ids(occ[r.cturn as usize], occ[(r.cturn ^ 1) as usize]);
    let mut acc = [0i32; SN2_W];
    for j in 0..SN2_W {
        acc[j] = (w.fb[j] * 255.0).round() as i32;
    }
    for id in ids {
        let row = &w.ft[id as usize * SN2_W..(id as usize + 1) * SN2_W];
        for j in 0..SN2_W {
            acc[j] += (row[j] * 255.0).round() as i32;
        }
    }
    let aq: Vec<i32> = acc.iter().map(|&x| (x.clamp(0, 255) * 127 + 127) / 255).collect();
    let mut pairq = vec![0i32; 2 * SN2_H];
    for h in 0..SN2_H {
        let mut s = (w.hw[SN2_W * SN2_H + h] / s_hw).round().clamp(-127.0, 127.0);
        for c in 0..SN2_W {
            let wq = (w.hw[c * SN2_H + h] / s_hw).round().clamp(-127.0, 127.0);
            s += aq[c] as f32 * wq;
        }
        let qc = (s * s_hw / 127.0).clamp(0.0, 1.0);
        pairq[h] = (qc * 127.0).round() as i32;
        pairq[SN2_H + h] = (qc * qc * 127.0).round() as i32;
    }
    let bk = bucket_of(r);
    let g = globals8(r);
    let mut out = [0f32; 3];
    for k in 0..3 {
        let o = bk * 3 + k;
        let mut s = (w.head[(2 * SN2_H) * (3 * SN2_NB) + o] / s_head).round().clamp(-127.0, 127.0);
        for c in 0..2 * SN2_H {
            let wq = (w.head[c * (3 * SN2_NB) + o] / s_head).round().clamp(-127.0, 127.0);
            s += pairq[c] as f32 * wq;
        }
        let mut v = s * s_head / 127.0;
        for j in 0..SN2_G {
            v += w.headskip[j * (3 * SN2_NB) + o] * g[j];
        }
        out[k] = v;
    }
    (out[0], out[1].max(0.0), out[2].max(0.0))
}

/// (mu logit MSE, viol_lo%, viol_hi%, mean lo slack cp when violated else 0, mean bound width cp)
pub fn validate(w: &Sn2W, rows: &[PairRec], qat: Option<(f32, f32)>) -> (f64, f64, f64, f64, f64) {
    let (mut se, mut vlo, mut vhi, mut slack, mut width) = (0f64, 0u64, 0u64, 0f64, 0f64);
    for r in rows {
        let (mu, dhi, dlo) = match qat {
            Some((a, b)) => forward_qsim(w, r, a, b),
            None => forward_f32(w, r),
        };
        let y = r.cp.clamp(-3000.0, 3000.0) / 400.0;
        se += ((mu - y) as f64).powi(2);
        let (lo, hi) = (400.0 * (mu - dlo) as f64, 400.0 * (mu + dhi) as f64);
        if (r.cp as f64) < lo {
            vlo += 1;
        }
        if (r.cp as f64) > hi {
            vhi += 1;
        }
        slack += (lo - r.cp as f64).max(0.0) as f64;
        width += hi - lo;
    }
    let n = rows.len().max(1) as f64;
    (se / n, 100.0 * vlo as f64 / n, 100.0 * vhi as f64 / n, slack / n, width / n)
}

/// TSN4 export (engine `SmallNet2::parse` layout).
pub fn export_tsn4(w: &Sn2W, k_hi: f32, k_lo: f32) -> Vec<u8> {
    let (s_hw, s_head) = scales(w);
    let mut out = Vec::new();
    out.extend_from_slice(b"TSN4");
    for v in [SN2_NB as u32, SN2_W as u32, SN2_H as u32, SN2_G as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in [s_hw, s_head, k_hi, k_lo] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let q16 = |x: f32| ((x * 255.0).round().clamp(-32766.0, 32766.0) as i16).to_le_bytes();
    for &x in &w.ft {
        out.extend_from_slice(&q16(x));
    }
    for &x in &w.fb {
        out.extend_from_slice(&q16(x));
    }
    let qi8 = |x: f32, s: f32| ((x / s).round().clamp(-127.0, 127.0) as i8) as u8;
    for h in 0..SN2_H {
        for c in 0..SN2_W {
            out.push(qi8(w.hw[c * SN2_H + h], s_hw));
        }
    }
    for h in 0..SN2_H {
        let b = qi8(w.hw[SN2_W * SN2_H + h], s_hw) as i8 as f32 * s_hw;
        out.extend_from_slice(&b.to_le_bytes());
    }
    for o in 0..3 * SN2_NB {
        for c in 0..2 * SN2_H {
            out.push(qi8(w.head[c * (3 * SN2_NB) + o], s_head));
        }
    }
    for &x in &w.headskip {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for o in 0..3 * SN2_NB {
        let b = qi8(w.head[(2 * SN2_H) * (3 * SN2_NB) + o], s_head) as i8 as f32 * s_head;
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

fn muon_shapes() -> Vec<crate::gpumuon::MuonShape> {
    vec![
        crate::gpumuon::MuonShape { name: "hw".into(), size: SN2_H * (SN2_W + 1), rows: SN2_H, cols: SN2_W + 1, buckets: 1 },
        crate::gpumuon::MuonShape { name: "head".into(), size: 3 * SN2_NB * (2 * SN2_H + 1), rows: 3, cols: 2 * SN2_H + 1, buckets: SN2_NB },
    ]
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let pairs_path = f("--pairs").ok_or("--pairs <frontier.bin> required")?;
    let out = f("--out").ok_or("--out <dir> required")?;
    let experiment = f("--experiment");
    let qat_mode = args.iter().any(|a| a == "--qat");
    let max_pairs = crate::flag_u64(args, "--max-pairs").unwrap_or(400_000) as usize;
    let bs = crate::flag_u64(args, "--bs").unwrap_or(4096) as usize;
    let lr0 = crate::flag_f64(args, "--lr").unwrap_or(2e-3) as f32;
    let muon_lr0 = crate::flag_f64(args, "--muon-lr").unwrap_or(2e-3) as f32;
    let seed = crate::flag_u64(args, "--seed").unwrap_or(7);
    let max_epochs = crate::flag_u64(args, "--max-epochs").unwrap_or(if qat_mode { 4 } else { 60 }) as usize;
    // LAWS A13: standard runs take the whole frontier dump (81M records); subsets only as experiments.
    if experiment.is_none() && max_pairs < 10_000_000 {
        return Err(format!("standard smallnet2 needs --max-pairs >= 10000000 (got {max_pairs}); pass --experiment NAME for smoke runs"));
    }
    if experiment.is_some() && !out.contains("experiments/") && !out.contains("experiments\\") {
        return Err(format!("--experiment output must be under an experiments/ folder (got {out})"));
    }
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let all = load_pairs(&pairs_path, max_pairs)?;
    if all.len() < 1000 {
        return Err(format!("only {} pairs", all.len()));
    }
    let (mut train_rows, mut val_rows) = (Vec::new(), Vec::new());
    for (i, r) in all.iter().enumerate() {
        if i % 20 == 0 { val_rows.push(*r) } else { train_rows.push(*r) }
    }
    let n_train = train_rows.len();
    println!("[sn2] {} pairs (train {} val {}) qat={} experiment={:?}", all.len(), n_train, val_rows.len(), qat_mode, experiment);
    let init_w: Option<Sn2W> = if qat_mode {
        let p = f("--init-weights").ok_or("--qat needs --init-weights <phase1.bin>")?;
        Some(load_w(&p)?)
    } else {
        None
    };
    let qat_scales: Option<(f32, f32)> = init_w.as_ref().map(|w| scales(w));
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let (mapper, defn) = build_graph(qat_scales);
    let mut weights = ModelWeights::new(&defn, seed);
    if let Some(w0) = &init_w {
        load_graph(&mut weights, w0);
    }
    let (lr, muon_lr) = if qat_mode { (lr0 * 0.3, muon_lr0 * 0.3) } else { (lr0, muon_lr0) };
    let reg = crate::gpusf::SfReg::<_>::default();
    let params = crate::gpumuon::MuonSfParams {
        sf: crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() },
        shapes: muon_shapes(),
        muon_lr,
        lr0: lr,
        mom: 0.95,
    };
    let mut opt = Optimiser::<_, crate::gpumuon::MuonSfAdamW<_>>::new(defn, weights, device, params).map_err(|e| format!("{e:?}"))?;
    let reader = PairReader { rows: Arc::new(train_rows), seed: if qat_mode { seed ^ 0x51ab } else { seed } };
    let loader = ReadMapLoader::new(reader, mapper, 4);
    let epochs_per = ((n_train + bs - 1) / bs).max(1);
    let total_steps = epochs_per * max_epochs;
    let schedule = TrainingSchedule {
        steps: TrainingSteps { batch_size: bs, batches_per_superbatch: epochs_per, start_superbatch: 1, end_superbatch: max_epochs },
        log_rate: 10000,
        lr_schedule: Box::new(move |s| crate::gpu::lr_at(s.total_batches(), total_steps, lr, lr * 0.02, 100)),
        track_grad_norms: false,
    };
    let (val_cb, out_cb) = (val_rows.clone(), format!("{out}/best_weights.bin"));
    let mut best_mse = f64::MAX;
    let mut flat = 0usize;
    let reg_cb = reg.clone();
    train(&mut opt, schedule, loader, |_, _, _| {}, move |o, step| {
        let cpu = o.cpu_weights().expect("sync weights");
        let avg = crate::gpusf::averaged_weights(&reg_cb, &cpu).expect("sf averaged");
        let w = extract(&avg);
        let (mse, vlo, vhi, slack, width) = validate(&w, &val_cb, qat_scales);
        let tag = if qat_mode { "sn2-qat" } else { "sn2" };
        println!("[{tag}] sb {} val mse {mse:.6} viol lo {vlo:.2}% hi {vhi:.2}% slacklo {slack:.1}cp width {width:.0}cp", step.superbatch());
        if mse + 1e-5 < best_mse {
            best_mse = mse;
            flat = 0;
            let _ = std::fs::write(&out_cb, dump_w(&w));
            let _ = std::fs::write(format!("{out_cb}.mse"), format!("{mse:.8}"));
        } else {
            flat += 1;
            if flat >= 4 {
                eprintln!("[{tag}] EARLY STOP (LAWS C15) at sb {}: 4 epochs without val gain >= 1e-5; best {best_mse:.6}", step.superbatch());
                std::process::exit(0);
            }
        }
    })
    .map_err(|e| format!("{e:?}"))?;
    // finished schedule without C15 stop: ensure best snapshot exists
    let cpu = opt.cpu_weights().expect("sync weights");
    let avg = crate::gpusf::averaged_weights(&reg, &cpu).expect("sf averaged");
    let wfin = extract(&avg);
    let (mse_f, vlo_f, vhi_f, slack_f, width_f) = validate(&wfin, &val_rows, qat_scales);
    println!("[sn2] done val mse {mse_f:.6} viol lo {vlo_f:.2}% hi {vhi_f:.2}% slacklo {slack_f:.1}cp width {width_f:.0}cp (best {best_mse:.6})");
    if best_mse == f64::MAX {
        let _ = std::fs::write(format!("{out}/best_weights.bin"), dump_w(&wfin));
    }
    if qat_mode {
        let bestw = load_w(&format!("{out}/best_weights.bin"))?;
        let (s_hw, s_head) = qat_scales.unwrap();
        let tsn = export_tsn4(&bestw, 1.0, 1.0);
        let tsn_path = format!("{out}/smallnet2.tsn");
        std::fs::write(&tsn_path, &tsn).map_err(|e| e.to_string())?;
        let (mse, vlo, vhi, slack, width) = validate(&bestw, &val_rows, Some((s_hw, s_head)));
        println!("[sn2] wrote {tsn_path} ({} B) sha256 {}", tsn.len(), crate::hash::file_label(&tsn_path));
        let prov = format!(
            "arch TSN4 pairs {} train {} val {}\nqat val mse {mse:.6} viol_lo {vlo:.3} viol_hi {vhi:.3} slack_lo {slack:.2} width {width:.1}\nscales s_hw {s_hw} s_head {s_head}\nk_hi 1.0 k_lo 1.0\nexperiment {}\n",
            all.len(),
            n_train,
            val_rows.len(),
            experiment.as_deref().unwrap_or("none")
        );
        std::fs::write(format!("{tsn_path}.prov"), prov).map_err(|e| e.to_string())?;
    }
    Ok(())
}
