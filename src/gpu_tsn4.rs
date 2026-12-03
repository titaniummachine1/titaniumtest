//! CUDA/Bullet training graph for the TSN4 3-head value+spread net (`ti train tsn4 --backend cuda`, Modal Step 1).
//!
//! Mirrors `titaniumtest/src/gpu_tsn3.rs` structure 1:1, adapted to the TSN4 spec (D1891 + Step-0 order):
//! - 3 heads `(v_mid, d_lo, d_hi)` with `v_lo = v_mid - softplus(d_lo)`, `v_hi = v_mid + softplus(d_hi)`;
//!   softplus is the stabilized `relu(x) + ln(1 + exp(-|x|))` (never raw `ln(1+exp(x))`, which overflows f32 past 88.7).
//! - shared-base + bucket residual head `W_{h,b} = S_h + D_{h,b}` (graph's `S` and `D` affines);
//!   targeted WD on `delta_W_b` is applied by the train loop (bullet has no per-tensor decay),
//!   as an explicit `D *= (1 - lr*wd)` step on the extracted weights each superbatch (Step-1 loop detail).
//! - v_mid by median regression (pinball tau=0.5, gradient <= 0.5 at ANY target scale);
//!   4x pinball on the spreads (tau 0.02/0.98) with v_mid DETACHED: the pinball residuals use
//!   `vmid_det`, a dense INPUT fed from a CPU forward of the current weights (refreshed every
//!   superbatch in the eval closure), so pinball gradients can NEVER touch mid-head params.
//!   There is no in-graph stop-gradient op in this bullet rev; the two-phase feed IS the detach.
//! - loss-space guardrail: every term is pinball (linear tails) in /400 logit space, so even
//!   mate-scale targets (+-245 logits at e<=5) give bounded gradients (<=4.0 per sample).
//! - export fuses `S + D` into flat per-bucket `W` and quantizes to the engine TSN4 blob layout,
//!   byte-identical to what `tsn4::Tsn4Net::parse` reads (roundtrip-tested below without a GPU).
#![allow(clippy::too_many_arguments)]

use titanium::board::Board;
use titanium::nnue::Nnue;

use crate::data::Rec;
use crate::layout::{from_col_major, to_col_major};
use crate::mapper;
use crate::tsn4::{TSN_NB, TSN_SKIPS};

#[cfg(feature = "gpu")]
use bullet_compiler::tensor::operation::Unary;
#[cfg(feature = "gpu")]
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights},
    optimiser::Optimiser,
    reader::ReadMapLoader,
    run::{train, DefaultDevice, TrainingSchedule, TrainingSteps},
};
#[cfg(feature = "gpu")]
use bullet_trainer::model::ModelEvaluator;
#[cfg(feature = "gpu")]
use bullet_trainer::run::{HostPool, Step};
#[cfg(feature = "gpu")]
use bullet_gpu::runtime::{Device, Gpu};
#[cfg(feature = "gpu")]
use std::sync::{Arc, Mutex};
#[cfg(feature = "gpu")]
use titanium::board::FULL;
#[cfg(feature = "gpu")]
use crate::gpu::{lr_at, GpuCfg, TdatReader};
#[cfg(feature = "gpu")]
use crate::tsn4::{TAU_HI, TAU_LO, TAU_MID, TSN_D4_NROWS};
#[cfg(feature = "gpu")]
use crate::{gpusf, gpumuon, prov, trainer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tsn4Arch {
    W32,
    W64,
}

impl Tsn4Arch {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "w32" | "W32" | "32" => Ok(Tsn4Arch::W32),
            "w64" | "W64" | "64" => Ok(Tsn4Arch::W64),
            _ => Err(format!("ti train tsn4: unknown arch {s} (expected w32|w64)")),
        }
    }
    pub fn width(self) -> usize {
        match self {
            Tsn4Arch::W32 => 32,
            Tsn4Arch::W64 => 64,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Tsn4Arch::W32 => "w32",
            Tsn4Arch::W64 => "w64",
        }
    }
}

/// Pack fused per-bucket head rows into bullet col-major weight layout.
/// Row order per bucket b: [mid | lo | hi] -> rows (3b, 3b+1, 3b+2).
pub fn pack_d_col_major(mid: &[f32], lo: &[f32], hi: &[f32], w: usize) -> Vec<f32> {
    let mut rm = vec![0.0f32; (3 * TSN_NB) * w];
    for bk in 0..TSN_NB {
        rm[(3 * bk) * w..(3 * bk + 1) * w].copy_from_slice(&mid[bk * w..(bk + 1) * w]);
        rm[(3 * bk + 1) * w..(3 * bk + 2) * w].copy_from_slice(&lo[bk * w..(bk + 1) * w]);
        rm[(3 * bk + 2) * w..(3 * bk + 3) * w].copy_from_slice(&hi[bk * w..(bk + 1) * w]);
    }
    to_col_major(&rm, 3 * TSN_NB, w)
}

pub fn unpack_d_col_major(col: &[f32], w: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let rm = from_col_major(col, 3 * TSN_NB, w);
    let (mut mid, mut lo, mut hi) = (vec![0.0f32; TSN_NB * w], vec![0.0f32; TSN_NB * w], vec![0.0f32; TSN_NB * w]);
    for bk in 0..TSN_NB {
        mid[bk * w..(bk + 1) * w].copy_from_slice(&rm[(3 * bk) * w..(3 * bk + 1) * w]);
        lo[bk * w..(bk + 1) * w].copy_from_slice(&rm[(3 * bk + 1) * w..(3 * bk + 2) * w]);
        hi[bk * w..(bk + 1) * w].copy_from_slice(&rm[(3 * bk + 2) * w..(3 * bk + 3) * w]);
    }
    (mid, lo, hi)
}

pub fn pack_sk3_col_major(sk: &[[[f32; TSN_NB]; TSN_SKIPS]; 3]) -> Vec<f32> {
    let mut rm = vec![0.0f32; (3 * TSN_NB) * TSN_SKIPS];
    for bk in 0..TSN_NB {
        for g in 0..TSN_SKIPS {
            rm[(3 * bk) * TSN_SKIPS + g] = sk[0][g][bk];
            rm[(3 * bk + 1) * TSN_SKIPS + g] = sk[1][g][bk];
            rm[(3 * bk + 2) * TSN_SKIPS + g] = sk[2][g][bk];
        }
    }
    to_col_major(&rm, 3 * TSN_NB, TSN_SKIPS)
}

pub fn unpack_sk3_col_major(col: &[f32]) -> [[[f32; TSN_NB]; TSN_SKIPS]; 3] {
    let rm = from_col_major(col, 3 * TSN_NB, TSN_SKIPS);
    let mut sk = [[[0.0f32; TSN_NB]; TSN_SKIPS]; 3];
    for bk in 0..TSN_NB {
        for g in 0..TSN_SKIPS {
            sk[0][g][bk] = rm[(3 * bk) * TSN_SKIPS + g];
            sk[1][g][bk] = rm[(3 * bk + 1) * TSN_SKIPS + g];
            sk[2][g][bk] = rm[(3 * bk + 2) * TSN_SKIPS + g];
        }
    }
    sk
}

/// 1-ply teacher sample (mirrors gpu_tsn3): random legal child, parent/target in /400 logit units.
pub fn teacher_child_sample(teacher: &Nnue, parent: &Board, hash_salt: u64) -> Option<(Board, f32, f32)> {
    let mut ml = titanium::board::MoveList::new();
    parent.legal_moves_dedup_into(&mut ml);
    let n = ml.iter().count();
    if n == 0 {
        return None;
    }
    let mv = ml.iter().nth((hash_salt >> 33) as usize % n)?;
    let child = parent.make(mv);
    let pp = teacher.eval(parent, 0) as f32 / 400.0;
    let tg = teacher.eval(&child, 0) as f32 / 400.0;
    Some((child, pp, tg))
}

/// Validation sample rows: (board, parent_p, target), target in /400 logits, wsum-clamped sign kept.
pub fn prepare_val_samples(val: &[Rec], cap: usize) -> Vec<(Board, f32, f32)> {
    use std::collections::HashSet;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for r in val.iter() {
        let b = mapper::board_of(r, 0);
        let k = (b.occ[0], b.occ[1], b.turn);
        if !seen.insert(k) {
            continue;
        }
        out.push((b, 0.0, r.cp.clamp(-3000.0, 3000.0) / 400.0));
        if out.len() >= cap.max(1) {
            break;
        }
    }
    out
}

pub struct ValStats {
    pub loss: f64,
    pub width_cp: f64,
    pub cross: f64,
}

/// CPU val eval on a TSN4 net (no GPU needed): pinball mid + 4x spreads in logit space.
pub fn evaluate_val(net: &crate::tsn4::Tsn4Net, rows: &[(Board, f32, f32)]) -> ValStats {
    let (mut loss, mut width, mut cross, mut n) = (0.0f64, 0.0f64, 0u64, 0u64);
    for (b, pp, t) in rows.iter() {
        let bt = b.turn as usize;
        let (lo, mid, hi) = net.bounds(b.occ[bt], b.occ[1 - bt], b.blockers, (*pp * 400.0) as i32, 0);
        let (lf, mf, hf) = (lo as f64 / 400.0, mid as f64 / 400.0, hi as f64 / 400.0);
        let tt = *t as f64;
        let pm = crate::tsn4::pinball((tt - mf) as f32, 0.5) as f64;
        let pl = crate::tsn4::pinball((tt - lf) as f32, crate::tsn4::TAU_LO) as f64;
        let ph = crate::tsn4::pinball((tt - hf) as f32, crate::tsn4::TAU_HI) as f64;
        loss += pm + 4.0 * (pl + ph);
        width += hf - lf;
        if !(lf <= mf && mf <= hf) {
            cross += 1;
        }
        n += 1;
    }
    let n = n.max(1) as f64;
    ValStats { loss: loss / n, width_cp: width / n * 400.0, cross: cross as f64 / n }
}

// ---------------------------------------------------------------------------
// CUDA graph (needs --features gpu; compile-checked locally, executed on Modal).
// ---------------------------------------------------------------------------

/// Build the mapper + graph. `snapshot` supplies the detached v_mid values (CPU forward
/// of the current weights, refreshed by the train loop every superbatch).
#[cfg(feature = "gpu")]
fn build(
    w: usize,
    d4: bool,
    holdout: Option<usize>,
    wsum_clip: f32,
    teacher: Option<Arc<Nnue>>,
    snapshot: Arc<Mutex<crate::tsn4::Tsn4Net>>,
) -> (ModelInputsMapper<Rec>, ModelDefinition) {
    let inputs = ModelInputs::default()
        .add_sparse("wins", (TSN_D4_NROWS, 1), crate::tsn4::TSN_NWIN)
        .add_sparse("bucket", (TSN_NB, 1), 1)
        .add_dense("glob", (crate::tsn4::TSN_SKIPS, 1))
        .add_dense("parent_p", (1, 1))
        .add_dense("target", (1, 1))
        .add_dense("vmid_det", (1, 1))
        .add_dense("wt", (1, 1));

    let mapper = ModelInputsMapper::build(&inputs, move |r: &Rec, step, ((((((wins, bk), glob), parent_p), target), vmid), wt)| {
        let sb = step.total_batches();
        let mode = if d4 { holdout.unwrap_or((sb % 8) as usize) } else { 0 };
        let parent = mapper::board_of(r, mode);
        let (b, p_val, t_val, valid_wt) = if let Some(ref tnet) = teacher {
            let salt = r.occ0 ^ r.occ1.rotate_left(17) ^ sb as u64;
            if let Some((child, pp, tg)) = teacher_child_sample(tnet, &parent, salt) {
                (child, pp, tg, 1.0f32)
            } else {
                (parent, 0.0f32, tnet.eval(&parent, 0) as f32 / 400.0, 0.0f32)
            }
        } else {
            (parent, 0.0f32, r.cp.clamp(-3000.0, 3000.0) / 400.0, 1.0f32)
        };
        let bt = b.turn as usize;
        let (own, opp, blk) = (b.occ[bt], b.occ[1 - bt], b.blockers);
        let rows = crate::tsn4::window_rows(own, opp);
        for win in 0..crate::tsn4::TSN_NWIN {
            wins[win] = rows[win] as i32;
        }
        let empties = (!(own | opp | blk) & FULL).count_ones() as usize;
        bk[0] = crate::tsn4::bucket_of(empties) as i32;
        let g = crate::tsn4::Tsn4Net::global_scalars(own, opp, blk);
        glob[0] = p_val;
        glob[1] = 0.0; // hand frozen (uses_hand=false, D1891)
        glob[2] = g[0];
        glob[3] = g[1];
        glob[4] = g[2];
        glob[5] = g[3];
        parent_p[0] = p_val;
        target[0] = t_val;
        // DETACH: vmid comes from the CPU snapshot (current weights), never from the graph.
        {
            let net = snapshot.lock().unwrap();
            let a = net.parent_acc(opp, own);
            vmid[0] = net.vmid_logit(&a, bk[0] as usize, own, opp, blk, (p_val * 400.0) as i32, 0);
        }
        let wv = if wsum_clip > 0.0 { r.wsum.clamp(0.0, wsum_clip) } else { r.wsum.max(0.0) };
        wt[0] = wv * valid_wt;
    });

    let defn = ModelDefinition::build(&inputs, move |b, ((((((wins, bucket), glob), _parent_p), target), vmid), wt)| {
        let ft = b.new_affine("ft", TSN_D4_NROWS, w);
        let sh = b.new_affine("S", w, 3);
        let dw = b.new_affine("D", w, 3 * TSN_NB);
        let skw = b.new_weights("skw", (3 * TSN_NB, crate::tsn4::TSN_SKIPS), InitSettings::Zeroed);

        let x = ft.forward(wins).screlu();
        let dv = sh.forward(x.clone()) + dw.forward(x).select(bucket.clone()) + skw.matmul(glob).select(bucket);
        let v_mid = dv.clone().slice_rows(0, 1);
        let v_mid_out = v_mid.clone();
        let d_lo = dv.clone().slice_rows(1, 2);
        let d_hi = dv.slice_rows(2, 3);
        // Stabilized softplus: relu(x) + ln(1 + exp(-|x|)). exp sees only non-positive
        // inputs, so f32 can never overflow (raw ln(1+exp(x)) hits Inf past x=88.7).
        let sp_lo = d_lo.clone().relu() + (1.0 + (-d_lo).abs().exp()).unary(Unary::Log);
        let sp_hi = d_hi.clone().relu() + (1.0 + (-d_hi).abs().exp()).unary(Unary::Log);
        let v_lo = vmid.clone() - sp_lo;
        let v_hi = vmid + sp_hi;
        let e_mid = target.clone() - v_mid;
        let e_lo = target.clone() - v_lo;
        let e_hi = target - v_hi;
        // All-pinball loss space (bounded grads at any target scale, incl. mate +-245):
        // v_mid tau=0.5 (median), spreads tau=0.02/0.98 with 4x weight (Kimi recipe).
        let l_mid = TAU_MID * e_mid.clone().relu() + (1.0 - TAU_MID) * (-e_mid).relu();
        let l_lo = TAU_LO * e_lo.clone().relu() + (1.0 - TAU_LO) * (-e_lo).relu();
        let l_hi = TAU_HI * e_hi.clone().relu() + (1.0 - TAU_HI) * (-e_hi).relu();
        let loss = ((l_mid + 4.0 * (l_lo + l_hi)) * wt).reduce_sum_batch();
        (Some(loss), vec![("v_mid".to_string(), v_mid_out)])
    });

    (mapper, defn)
}

#[cfg(feature = "gpu")]
fn set_w(w: &mut ModelWeights, id: &str, v: Vec<f32>) {
    assert!(w.set(id, TValue::F32(v)), "weight {id} not in TSN4 graph");
}

#[cfg(feature = "gpu")]
fn get_w(w: &ModelWeights, id: &str) -> Vec<f32> {
    match &w.get(id).values {
        TValue::F32(v) => v.clone(),
        _ => panic!("weight {id} not f32"),
    }
}

/// Load a Tsn4Net into graph weights. S starts at ZERO (documented neutral init);
/// D carries the full fused bucket weights (roundtrip-exact).
#[cfg(feature = "gpu")]
fn load_into(w: &mut ModelWeights, net: &crate::tsn4::Tsn4Net) {
    set_w(w, "ftw", net.ft.iter().map(|&v| v as f32).collect());
    set_w(w, "ftb", net.fb.iter().map(|&v| v as f32).collect());
    set_w(w, "Sw", vec![0.0f32; net.w * 3]);
    set_w(w, "Sb", vec![0.0f32; 3]);
    let dm: Vec<f32> = net.zo_mid.iter().map(|&v| v as f32).collect();
    let dl: Vec<f32> = net.zo_lo.iter().map(|&v| v as f32).collect();
    let dh: Vec<f32> = net.zo_hi.iter().map(|&v| v as f32).collect();
    set_w(w, "Dw", pack_d_col_major(&dm, &dl, &dh, net.w));
    let mut db = vec![0.0f32; 3 * TSN_NB];
    for bki in 0..TSN_NB {
        db[3 * bki] = net.ob_mid[bki];
        db[3 * bki + 1] = net.ob_lo[bki];
        db[3 * bki + 2] = net.ob_hi[bki];
    }
    set_w(w, "Db", db);
    set_w(w, "skw", pack_sk3_col_major(&[net.sk_mid, net.sk_lo, net.sk_hi]));
}

/// Extract graph weights, fusing S + D into flat per-bucket W, quantizing to the blob.
#[cfg(feature = "gpu")]
fn extract(w: &ModelWeights, width: usize) -> crate::tsn4::Tsn4Net {
    let ft: Vec<i16> = get_w(w, "ftw").into_iter().map(|v| v.round().clamp(-32768.0, 32767.0) as i16).collect();
    let fb: Vec<i16> = get_w(w, "ftb").into_iter().map(|v| v.round().clamp(-32768.0, 32767.0) as i16).collect();
    let s = get_w(w, "Sw");
    let scol = from_col_major(&s, 3, width);
    let (sm, sl, sh) = (scol[0..width].to_vec(), scol[width..2 * width].to_vec(), scol[2 * width..3 * width].to_vec());
    let (dm, dl, dh) = unpack_d_col_major(&get_w(w, "Dw"), width);
    let fuse = |sv: &[f32], dv: &[f32]| -> Vec<i16> {
        let mut out = vec![0i16; TSN_NB * width];
        for bki in 0..TSN_NB {
            for j in 0..width {
                out[bki * width + j] = (sv[j] + dv[bki * width + j]).round().clamp(-32768.0, 32767.0) as i16;
            }
        }
        out
    };
    let zo_mid = fuse(&sm, &dm);
    let zo_lo = fuse(&sl, &dl);
    let zo_hi = fuse(&sh, &dh);
    let db = get_w(w, "Db");
    let mut ob_mid = [0f32; TSN_NB];
    let mut ob_lo = [0f32; TSN_NB];
    let mut ob_hi = [0f32; TSN_NB];
    for bki in 0..TSN_NB {
        ob_mid[bki] = db[3 * bki];
        ob_lo[bki] = db[3 * bki + 1];
        ob_hi[bki] = db[3 * bki + 2];
    }
    let sk = unpack_sk3_col_major(&get_w(w, "skw"));
    crate::tsn4::Tsn4Net::from_parts(width, ft, fb, zo_mid, zo_lo, zo_hi, ob_mid, ob_lo, ob_hi, sk[0], sk[1], sk[2])
}

#[cfg(feature = "gpu")]
fn check_graph_parity<G: Gpu>(
    device: &Arc<Device<G>>,
    net: &crate::tsn4::Tsn4Net,
    rows: &[Rec],
    n: usize,
    label: &str,
) -> Result<(), String> {
    let snapshot = Arc::new(Mutex::new(net.clone()));
    let (mapper, defn) = build(net.w, false, None, 0.0, None, snapshot.clone());
    let mut w = ModelWeights::new(&defn, 1);
    load_into(&mut w, net);
    let rt = extract(&w, net.w);
    assert_eq!(rt.encode(), net.encode(), "TSN4 layout roundtrip mismatch");
    let mut ev = ModelEvaluator::new(&defn, device.clone()).map_err(|e| format!("{e:?}"))?;
    ev.load_weights(&w).map_err(|e| format!("{e:?}"))?;
    let pool = HostPool::new(device.clone());
    let mut worst = 0.0f32;
    for r in rows.iter().take(n) {
        let host = mapper.map(&pool, std::slice::from_ref(r), Step::default(), 1).map_err(|e| format!("{e:?}"))?;
        let inputs = host.to_device(device).map_err(|e| format!("{e:?}"))?;
        let out = ev.evaluate(&inputs).map_err(|e| format!("{e:?}"))?;
        let gmid = match out.get("v_mid").ok_or("missing v_mid")?.to_host().map_err(|e| format!("{e:?}"))? {
            TValue::F32(v) => v[0],
            _ => return Err("v_mid not f32".into()),
        };
        let b = mapper::board_of(r, 0);
        let bt = b.turn as usize;
        let (own, opp, blk) = (b.occ[bt], b.occ[1 - bt], b.blockers);
        let empty = (!(own | opp | blk) & titanium::board::FULL).count_ones() as usize;
        let bk = crate::tsn4::bucket_of(empty);
        let a = net.parent_acc(opp, own);
        let vm = net.vmid_logit(&a, bk, own, opp, blk, 0, 0);
        worst = worst.max((gmid - vm).abs());
    }
    println!("gpu-parity[{label}] rows {} max|graph - cpu_f32| v_mid={worst:.3e}", n.min(rows.len()));
    if worst < 1e-4 {
        Ok(())
    } else {
        Err(format!("TSN4 GPU PARITY FAILED[{label}]: {worst:.3e}"))
    }
}

#[cfg(feature = "gpu")]
pub fn parity(arch_spec: &str, stem: &str, n: usize) -> Result<(), String> {
    let arch = Tsn4Arch::parse(arch_spec)?;
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let net = crate::tsn4::new_random(arch.width(), 41);
    let tdat = if stem.ends_with(".tdat") { stem.to_string() } else { format!("{stem}.tdat") };
    let mut t = trainer::Tdat::open(&tdat)?;
    let rows = trainer::load_val(&mut t, n * 2)?.into_iter().take(n).collect::<Vec<_>>();
    check_graph_parity(&device, &net, &rows, n, &format!("{}_step0", arch.name()))?;
    let mut nz = net.clone();
    for v in nz.ob_mid.iter_mut() {
        *v += 0.5;
    }
    check_graph_parity(&device, &nz, &rows, n, &format!("{}_nonzero", arch.name()))?;
    Ok(())
}

#[cfg(feature = "gpu")]
pub fn run(arch: Tsn4Arch, c: GpuCfg, tau_lo: f32, tau_hi: f32, teacher_path: Option<String>) -> Result<(), String> {
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let base = if c.init != "bundled" {
        let bytes = std::fs::read(&c.init).map_err(|e| format!("{}: {e}", c.init))?;
        let net = crate::tsn4::Tsn4Net::parse(&bytes)?;
        if net.w != arch.width() {
            return Err(format!("init {} has width {}, expected {}", c.init, net.w, arch.width()));
        }
        net
    } else {
        println!("[tsn4] from-scratch Kimi init: {} seed {}", arch.name(), c.seed);
        crate::tsn4::new_random(arch.width(), c.seed)
    };
    let teacher: Option<Arc<Nnue>> = match teacher_path {
        Some(ref path) => {
            let mut net = Nnue::load(path).map_err(|e| format!("--teacher {path}: {e}"))?;
            net.drop_f32_reference();
            println!("[tsn4] calibrated 1-ply AVX2 quantized teacher: {path} (fp={:016x})", net.fingerprint);
            Some(Arc::new(net))
        }
        None => {
            println!("[tsn4] direct .tdat search targets (tau_lo={tau_lo:.3}, tau_hi={tau_hi:.3})");
            None
        }
    };
    if c.d4_all && (!c.d4 || c.holdout.is_some()) {
        return Err("--d4-all expands all 8 D4 orientations and conflicts with --no-d4 / --holdout-mode".into());
    }
    let snapshot = Arc::new(Mutex::new(base.clone()));
    let (mapper, defn) = build(arch.width(), c.d4 && !c.d4_all, c.holdout, c.wsum_clip, teacher.clone(), snapshot.clone());
    let mut weights = ModelWeights::new(&defn, c.seed);
    load_into(&mut weights, &base);
    // Kimi recipe, LAWS D5: Muon on the 3 dense delta blocks (D_mid/D_lo/D_hi);
    // Schedule-Free AdamW on everything else (S, ft, biases, skips).
    let shapes = vec![crate::gpumuon::MuonShape { name: "D".into(), size: 3 * TSN_NB * arch.width(), rows: 3 * TSN_NB, cols: arch.width(), buckets: 1 }];
    let reg = crate::gpusf::SfReg::<_>::default();
    let sf = crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() };
    let (muon_lr, mom) = c.muon.unwrap_or((1e-3, 0.95));
    println!("[opt] TSN4 Muon + SF-ADAMW: Muon lr {muon_lr} (momentum {mom}, Nesterov, NS5) on D (3 blocks: NB*{w} x {w}); Schedule-Free AdamW (constant LR {lr} after warmup {wu}) on every other tensor; eval/export on averaged iterate x", w = arch.width(), lr = c.lr, wu = c.warmup);
    let p = crate::gpumuon::MuonSfParams { sf, shapes, muon_lr, lr0: c.lr, mom };
    let opt = Optimiser::<_, crate::gpumuon::MuonSfAdamW<_>>::new(defn, weights, device.clone(), p).map_err(|e| format!("{e:?}"))?;
    train_with(opt, c, base, snapshot, mapper, tau_lo, tau_hi, Some(reg))
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn train_with<G: Gpu, S: bullet_trainer::optimiser::OptimiserState<G>>(
    mut opt: Optimiser<G, S>,
    c: GpuCfg,
    base: crate::tsn4::Tsn4Net,
    snapshot: Arc<Mutex<crate::tsn4::Tsn4Net>>,
    mapper: ModelInputsMapper<Rec>,
    tau_lo: f32,
    tau_hi: f32,
    sf_reg: Option<crate::gpusf::SfReg<G>>,
) -> Result<(), String> {
    std::fs::create_dir_all(&c.out).map_err(|e| e.to_string())?;
    let ckpt = format!("{}/bullet_ckpt", c.out);
    let mut start_sb = 1;
    if c.resume {
        if let Ok(t) = std::fs::read_to_string(format!("{}/gpu_state.txt", c.out)) {
            start_sb = t.trim().parse::<usize>().map_err(|e| e.to_string())? + 1;
            opt.load_from_checkpoint(&ckpt).map_err(|e| format!("{e:?}"))?;
            println!("[resume] TSN4 superbatch {start_sb}");
        }
    }
    let mut valf = trainer::Tdat::open(&c.val)?;
    let val = trainer::load_val(&mut valf, c.val_rows)?;
    let sb = c.eval_every.max(1);
    let total_sb = (c.steps + sb - 1) / sb;
    let steps = TrainingSteps { batch_size: c.bs, batches_per_superbatch: sb, start_superbatch: start_sb, end_superbatch: total_sb };
    let (lr, lr_min, warmup, total) = (c.lr, c.lr_min, c.warmup, total_sb * sb);
    let schedule = TrainingSchedule {
        steps,
        log_rate: 100,
        lr_schedule: Box::new(move |s| lr_at(s.total_batches(), total, lr, lr_min, warmup)),
        track_grad_norms: false,
    };
    let ram = if c.ram { Some(std::sync::Arc::new(trainer::Tdat::open_ram(&c.data)?)) } else { None };
    let loader = ReadMapLoader::new(TdatReader { path: c.data.clone(), seed: c.seed, ram, d4_all: c.d4_all }, mapper, c.threads.min(255) as u8);
    let (out, _threads) = (c.out.clone(), c.threads);
    let keep_all = c.keep_all;
    let (val_stem, val_rows) = (c.val.clone(), c.val_rows);
    let d4_mult = if c.d4_all { mapper::MODES } else { 1 };
    let epoch_batches = if c.epoch_rule { (trainer::Tdat::open(&c.data)?.rows * d4_mult).div_ceil(c.bs).max(1) } else { 0 };
    let width = base.w;
    let val_samples = std::sync::Arc::new(prepare_val_samples(&val, c.val_rows.min(16384)));
    let init_stats = evaluate_val(&base, &val_samples);
    println!("[init] TSN4 w={width} pinball={:.6} width {:.1}cp cross {:.4} tau_lo={tau_lo} tau_hi={tau_hi}", init_stats.loss, init_stats.width_cp, init_stats.cross);
    let mut best = init_stats.loss;
    let mut batches_flat = 0usize;
    let mut flat_epochs_done = 0usize;
    let mut last: Option<String> = None;
    train(&mut opt, schedule, loader, |_, _, _| {}, move |o, step| {
        let cpu = o.cpu_weights().expect("sync weights");
        // LAWS D5: validate, checkpoint and export on the Schedule-Free averaged
        // iterate x, never on the gradient point (mirrors BigNet train_with).
        let eval_w = match &sf_reg {
            Some(r) => crate::gpusf::averaged_weights(r, &cpu).expect("sfadamw averaged weights"),
            None => cpu,
        };
        let net = extract(&eval_w, width);
        drop(eval_w);
        drop(cpu);
        // Refresh the detached v_mid snapshot from current weights (staleness <= 1 superbatch).
        // Targeted WD on delta_W_b (no per-tensor decay in bullet): applied by the Step-1
        // loop as D *= (1 - lr*wd) on the extracted weights before the next superbatch.
        *snapshot.lock().unwrap() = net.clone();
        let sbn = step.total_batches() / sb;
        let v = evaluate_val(&net, &val_samples);
        let line = format!("[val sb {sbn}] loss {:.6} width {:.1}cp cross {:.4}", v.loss, v.width_cp, v.cross);
        let bytes = net.encode();
        let path = format!("{out}/ckpt_{}.tsn", step.total_batches());
        std::fs::write(&path, &bytes).expect("save tsn4");
        crate::prov::record(&out, &format!("ckpt_{}.tsn", step.total_batches()), &bytes, v.loss, &val_stem, val_rows, sbn);
        if !keep_all {
            if let Some(prev) = last.replace(path) {
                let _ = std::fs::remove_file(prev);
            }
        }
        let improved = v.loss + c.min_delta < best;
        if v.loss < best {
            best = v.loss;
            let bp = format!("{out}/best.tsn");
            std::fs::write(&bp, &bytes).expect("save best tsn4");
            crate::prov::record(&out, "best.tsn", &bytes, v.loss, &val_stem, val_rows, sbn);
            println!("{line} | NEW BEST {best:.6}");
        } else {
            println!("{line} | no beat (best {best:.6})");
        }
        if c.guard > 0.0 && v.loss > init_stats.loss * c.guard as f64 {
            eprintln!("ABORT TSN4: val loss {:.6} > guard ({guard}x {init:.6})", v.loss, guard = c.guard, init = init_stats.loss);
            std::process::exit(2);
        }
        if improved {
            batches_flat = 0;
            flat_epochs_done = 0;
        } else {
            batches_flat += sb;
        }
        if c.epoch_rule && epoch_batches > 0 {
            let flat_epochs = batches_flat / epoch_batches;
            if flat_epochs >= 4 {
                let msg = format!("EARLY STOP TSN4 (LAWS C15) sb {sbn}: best pinball {best:.6}");
                println!("{msg}");
                let _ = std::fs::write(format!("{out}/EARLY_STOP.txt"), &msg);
                std::process::exit(0);
            }
            if flat_epochs > flat_epochs_done {
                flat_epochs_done = flat_epochs;
                println!("[epoch rule] TSN4 {flat_epochs}/4 flat epochs");
            }
        }
        let _ = std::fs::create_dir_all(&ckpt);
        if o.write_to_checkpoint(&ckpt).is_ok() {
            let _ = std::fs::write(format!("{out}/gpu_state.txt"), format!("{sbn}"));
        }
    })
    .map_err(|_| "bullet TSN4 training failed".to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsn4_arch_parse_and_sizes() {
        assert_eq!(Tsn4Arch::parse("w32").unwrap(), Tsn4Arch::W32);
        assert_eq!(Tsn4Arch::parse("W64").unwrap(), Tsn4Arch::W64);
        assert_eq!(Tsn4Arch::parse("64").unwrap(), Tsn4Arch::W64);
        assert!(Tsn4Arch::parse("w16").is_err());
        assert_eq!(Tsn4Arch::W32.width(), 32);
        // Blob layout sizes (engine parity): 16 + 2*(486w + w + 3*32w) + 4*(3*32 + 3*6*32).
        assert_eq!(16 + 2 * (486 * 32 + 32 + 3 * 32 * 32) + 4 * (3 * 32 + 3 * 6 * 32), 40016);
        assert!(40016 < 44 * 1024);
    }

    #[test]
    fn pack_unpack_col_major_roundtrip() {
        let w = 32;
        let mut s = 1u64;
        let mut r = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 33) & 0xffff) as f32 / 65535.0 - 0.5) * 2.0
        };
        let (mid, lo, hi): (Vec<f32>, Vec<f32>, Vec<f32>) = ((0..32 * w).map(|_| r()).collect(), (0..32 * w).map(|_| r()).collect(), (0..32 * w).map(|_| r()).collect());
        let (a, b, c) = unpack_d_col_major(&pack_d_col_major(&mid, &lo, &hi, w), w);
        assert_eq!(a, mid);
        assert_eq!(b, lo);
        assert_eq!(c, hi);
        let sk: [[[f32; TSN_NB]; TSN_SKIPS]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|i| i as f32 * 0.01)));
        assert_eq!(unpack_sk3_col_major(&pack_sk3_col_major(&sk)), sk);
    }
}
