//! CUDA/Bullet training graph + GPU parity for TNN5 (`T5A1` and `T5B1`).

use std::sync::Arc;

use bullet_compiler::tensor::TValue;
use bullet_gpu::runtime::{Device, Gpu};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights},
    optimiser::{Optimiser, ranger::{Ranger, RangerParams}},
    reader::ReadMapLoader,
    run::{DefaultDevice, TrainingSchedule, TrainingSteps, train},
};
use titanium::board::{Board, SQUARES};
use titanium::nnfeat::{self, DELTA_BINS, GLOBAL_K};
use titanium::nnue::Nnue;
use titanium::pat3::{self, BORDER_D4_TOTAL, D4_RADII, POOL_REGIONS};
use titanium::tnn5::Tnn5;

use crate::data::Rec;
use crate::gpu::{GpuCfg, TdatReader, lr_at};
use crate::layout::{from_col_major, to_col_major};
use crate::mapper;
use crate::targets::{blend_teacher_prob, target_train_rw, val_target_row};
use crate::tnn5_train::{self, T5A_L1, T5A_WIDTH, T5B_L1, T5B_L2, T5B_WIDTH, T5B32_WIDTH, T5B64_WIDTH, T5_BUCKETS, Tnn5Arch, Tnn5Net};
use crate::trainer::{self, Tdat};

fn mode_for(d4: bool, holdout: Option<usize>, r: &Rec, step_batches: usize) -> usize {
    if d4 {
        let h = (r.occ0 ^ r.occ1.rotate_left(23))
            .wrapping_add(step_batches as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        match holdout {
            Some(k) => {
                let m = ((h >> 40) % 7) as usize;
                if m >= k { m + 1 } else { m }
            }
            None => ((h >> 40) & 7) as usize,
        }
    } else {
        0
    }
}

fn row_weight(r: &Rec, wsum_clip: f32, lw: Option<crate::targets::Rw>) -> f32 {
    let stones = (r.occ0 | r.occ1).count_ones();
    if stones < 5 || stones >= 49 {
        return 0.0;
    }
    let wv = if wsum_clip > 0.0 {
        r.wsum.clamp(0.0, wsum_clip)
    } else {
        r.wsum.max(0.0)
    };
    match lw {
        Some(a) => wv * a[crate::targets::rw_bucket(r)],
        None => wv,
    }
}

fn build_t5a(
    d4: bool,
    holdout: Option<usize>,
    wsum_clip: f32,
    proof_blend: f32,
    rw: Option<crate::targets::Rw>,
    lw: Option<crate::targets::Rw>,
    teacher: Option<Arc<Nnue>>,
    teacher_weight: f32,
) -> (ModelInputsMapper<Rec>, ModelDefinition) {
    let nb = T5_BUCKETS;
    let inputs = ModelInputs::default()
        .add_sparse("pats", (BORDER_D4_TOTAL, 1), SQUARES)
        .add_sparse("bucket", (nb, 1), 1)
        .add_dense("target", (1, 1))
        .add_dense("wt", (1, 1))
        .add_sparse("db_us", (DELTA_BINS, 1), 1)
        .add_sparse("bk_db", (nb * DELTA_BINS, 1), 1)
        .add_dense("glob", (GLOBAL_K, 1));

    let mapper = ModelInputsMapper::build(&inputs, move |r: &Rec, step, ((((((pats, bk), target), wt), db_us), bk_db), glob)| {
        let mode = mode_for(d4, holdout, r, step.total_batches());
        let b = mapper::board_of(r, mode);
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        for (dst, &id) in pats.iter_mut().zip(&idx) {
            *dst = id as i32;
        }
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * nb / 50).min(nb - 1);
        bk[0] = bucket as i32;
        let dt = target_train_rw(r, proof_blend, rw);
        let ty = if dt.proven < 0 && teacher_weight > 0.0 {
            teacher.as_ref().map(|tn| tn.forward_with_dis(&b, 0.0).0)
        } else {
            None
        };
        target[0] = blend_teacher_prob(dt, ty, teacher_weight);
        wt[0] = row_weight(r, wsum_clip, lw);
        let (dus, _, gv) = nnfeat::global_features(&b);
        db_us[0] = dus as i32;
        bk_db[0] = (bucket * DELTA_BINS + dus) as i32;
        glob.copy_from_slice(&gv);
    });

    let defn = ModelDefinition::build(&inputs, move |b, ((((((pats, bucket), target), wt), db_us), bk_db), glob)| {
        let lut = b.new_affine("lut", BORDER_D4_TOTAL, T5A_WIDTH);
        let dtab = b.new_weights("dtab", (T5A_WIDTH, DELTA_BINS), InitSettings::Zeroed);
        let a1 = b.new_affine("l1", T5A_WIDTH, nb * T5A_L1);
        let l1gw = b.new_weights("l1gw", (nb * T5A_L1, GLOBAL_K), InitSettings::Zeroed);
        let filmg = b.new_weights("filmg", (T5A_L1, nb * DELTA_BINS), InitSettings::Zeroed);
        let filmb = b.new_weights("filmb", (T5A_L1, nb * DELTA_BINS), InitSettings::Zeroed);
        let ao = b.new_affine("out", T5A_L1, nb);

        let x = (lut.forward(pats) + dtab.matmul(db_us)).crelu();
        let h1_raw = (a1.forward(x) + l1gw.matmul(glob)).select(bucket).crelu();
        let h1 = h1_raw + h1_raw * filmg.matmul(bk_db) + filmb.matmul(bk_db);
        let y = ao.forward(h1).select(bucket);
        let loss = (y.sigmoid().power_error(target, 2.5) * wt).reduce_sum_batch();
        (Some(loss), vec![("output".to_string(), y)])
    });

    (mapper, defn)
}

fn build_t5b(
    w: usize,
    pair: bool,
    gk: usize,
    dw_pair: bool,
    d4: bool,
    holdout: Option<usize>,
    wsum_clip: f32,
    proof_blend: f32,
    rw: Option<crate::targets::Rw>,
    lw: Option<crate::targets::Rw>,
    teacher: Option<Arc<Nnue>>,
    teacher_weight: f32,
) -> (ModelInputsMapper<Rec>, ModelDefinition) {
    let nb = T5_BUCKETS;
    let pdim = POOL_REGIONS * w;
    let pdim_eff = if dw_pair { 2 * pdim } else { pdim };
    let inputs = ModelInputs::default()
        .add_sparse("pats", (BORDER_D4_TOTAL, 1), SQUARES)
        .add_sparse("bucket", (nb, 1), 1)
        .add_dense("target", (1, 1))
        .add_dense("wt", (1, 1))
        .add_sparse("db_us", (DELTA_BINS, 1), 1)
        .add_sparse("bk_db", (nb * DELTA_BINS, 1), 1)
        .add_dense("glob", (gk, 1));

    let mapper = ModelInputsMapper::build(&inputs, move |r: &Rec, step, ((((((pats, bk), target), wt), db_us), bk_db), glob)| {
        let mode = mode_for(d4, holdout, r, step.total_batches());
        let b = mapper::board_of(r, mode);
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        for (dst, &id) in pats.iter_mut().zip(&idx) {
            *dst = id as i32;
        }
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * nb / 50).min(nb - 1);
        bk[0] = bucket as i32;
        let dt = target_train_rw(r, proof_blend, rw);
        let ty = if dt.proven < 0 && teacher_weight > 0.0 {
            teacher.as_ref().map(|tn| tn.forward_with_dis(&b, 0.0).0)
        } else {
            None
        };
        target[0] = blend_teacher_prob(dt, ty, teacher_weight);
        wt[0] = row_weight(r, wsum_clip, lw);
        if pair {
            let (dus, _, gv) = crate::globals30::global_features30(&b);
            db_us[0] = dus as i32;
            bk_db[0] = (bucket * DELTA_BINS + dus) as i32;
            glob.copy_from_slice(&gv);
        } else {
            let (dus, _, gv) = nnfeat::global_features(&b);
            db_us[0] = dus as i32;
            bk_db[0] = (bucket * DELTA_BINS + dus) as i32;
            glob.copy_from_slice(&gv);
        }
    });

    let defn = ModelDefinition::build(&inputs, move |b, ((((((pats, bucket), target), wt), db_us), bk_db), glob)| {
        let lutw = b.new_weights("lutw", (w, BORDER_D4_TOTAL), InitSettings::Zeroed);
        let dw = b.new_weights("dw", (w, D4_RADII), InitSettings::Zeroed);
        let dwb = b.new_weights("dwb", (w, 1), InitSettings::Zeroed);
        let dtab = b.new_weights("dtab", (pdim_eff, DELTA_BINS), InitSettings::Zeroed);
        let a1 = b.new_affine("l1", pdim_eff, nb * T5B_L1);
        let l1gw = b.new_weights("l1gw", (nb * T5B_L1, gk), InitSettings::Zeroed);
        let filmg = b.new_weights("filmg", (T5B_L1, nb * DELTA_BINS), InitSettings::Zeroed);
        let filmb = b.new_weights("filmb", (T5B_L1, nb * DELTA_BINS), InitSettings::Zeroed);
        let l2_in_w = if pair { 2 * T5B_L1 } else { T5B_L1 };
        let a2 = b.new_affine("l2", l2_in_w, nb * T5B_L2);
        let ao = b.new_affine("out", if pair { 2 * (T5B_L1 + T5B_L2) } else { T5B_L1 + T5B_L2 }, nb);

        // 1 fused forward/backward kernel for BorderD4 gather + 5x5 D4DW5 conv + CReLU + region pool.
        let pooled = if dw_pair { lutw.t5b_front_pair(dw, dwb, pats) } else { lutw.t5b_front(dw, dwb, pats) };
        let p_in = (pooled + dtab.matmul(db_us)).crelu();
        let h1_raw = (a1.forward(p_in) + l1gw.matmul(glob)).select(bucket).crelu();
        let h1 = h1_raw + h1_raw * filmg.matmul(bk_db) + filmb.matmul(bk_db);
        let y = if pair {
            // p1 = [clamp(h1) || clamp(h1)^2]; p2 = [h2 || h2^2] (h2 already clamped).
            let p1 = h1.crelu().concat(h1.screlu());
            let h2 = a2.forward(p1).select(bucket).crelu();
            let p2 = h2.concat(h2.screlu());
            ao.forward(p1.concat(p2)).select(bucket)
        } else {
            let h2 = a2.forward(h1.crelu()).select(bucket).crelu();
            ao.forward(h1.concat(h2)).select(bucket)
        };
        let loss = (y.sigmoid().power_error(target, 2.5) * wt).reduce_sum_batch();
        (Some(loss), vec![("output".to_string(), y)])
    });

    (mapper, defn)
}

fn build(
    arch: Tnn5Arch,
    d4: bool,
    holdout: Option<usize>,
    wsum_clip: f32,
    proof_blend: f32,
    rw: Option<crate::targets::Rw>,
    lw: Option<crate::targets::Rw>,
    teacher: Option<Arc<Nnue>>,
    teacher_weight: f32,
) -> (ModelInputsMapper<Rec>, ModelDefinition) {
    match arch {
        Tnn5Arch::T5A => build_t5a(d4, holdout, wsum_clip, proof_blend, rw, lw, teacher, teacher_weight),
        Tnn5Arch::T5B => build_t5b(T5B_WIDTH, false, GLOBAL_K, false, d4, holdout, wsum_clip, proof_blend, rw, lw, teacher, teacher_weight),
        Tnn5Arch::T5B32 => build_t5b(T5B32_WIDTH, false, GLOBAL_K, false, d4, holdout, wsum_clip, proof_blend, rw, lw, teacher, teacher_weight),
        Tnn5Arch::T5B64 => build_t5b(T5B64_WIDTH, false, GLOBAL_K, false, d4, holdout, wsum_clip, proof_blend, rw, lw, teacher, teacher_weight),
        Tnn5Arch::T5B3P => build_t5b(T5B32_WIDTH, true, crate::globals30::GLOBAL_K3, false, d4, holdout, wsum_clip, proof_blend, rw, lw, teacher, teacher_weight),
        Tnn5Arch::T5B4P => build_t5b(T5B32_WIDTH, true, crate::globals30::GLOBAL_K3, true, d4, holdout, wsum_clip, proof_blend, rw, lw, teacher, teacher_weight),
    }
}

fn set(w: &mut ModelWeights, id: &str, v: Vec<f32>) {
    assert!(w.set(id, TValue::F32(v)), "weight {id} not in graph");
}

fn get(w: &ModelWeights, id: &str) -> Vec<f32> {
    match &w.get(id).values {
        TValue::F32(v) => v.clone(),
        _ => panic!("weight {id} not f32"),
    }
}

fn load_into(w: &mut ModelWeights, net: &Tnn5Net) {
    let (nb, l1) = (net.buckets, net.l1);
    set(w, "lutw", net.lut.clone());
    set(w, "dtab", net.dtab.clone());
    set(w, "l1w", to_col_major(&net.l1_w, nb * l1, net.l1_in()));
    set(w, "l1b", net.l1_b.clone());
    set(w, "l1gw", to_col_major(&net.l1_gw, nb * l1, net.globals));
    set(w, "filmg", net.film_g.clone());
    set(w, "filmb", net.film_b.clone());
    set(w, "outw", to_col_major(&net.out_w, nb, net.out_in()));
    set(w, "outb", net.out_b.clone());
    match net.arch {
        Tnn5Arch::T5A => {
            set(w, "lutb", net.lut_b.clone());
        }
        Tnn5Arch::T5B | Tnn5Arch::T5B32 | Tnn5Arch::T5B64 | Tnn5Arch::T5B3P | Tnn5Arch::T5B4P => {
            set(w, "dw", net.dw.clone());
            set(w, "dwb", net.dw_b.clone());
            set(w, "l2w", to_col_major(&net.l2_w, nb * net.l2, if net.pair { 2 * l1 } else { l1 }));
            set(w, "l2b", net.l2_b.clone());
        }
    }
}

fn extract(w: &ModelWeights, base: &Tnn5Net) -> Tnn5Net {
    let mut n = base.clone();
    let (nb, l1) = (n.buckets, n.l1);
    n.lut = get(w, "lutw");
    n.dtab = get(w, "dtab");
    n.l1_w = from_col_major(&get(w, "l1w"), nb * l1, n.l1_in());
    n.l1_b = get(w, "l1b");
    n.l1_gw = from_col_major(&get(w, "l1gw"), nb * l1, n.globals);
    n.film_g = get(w, "filmg");
    n.film_b = get(w, "filmb");
    n.out_w = from_col_major(&get(w, "outw"), nb, n.out_in());
    n.out_b = get(w, "outb");
    match n.arch {
        Tnn5Arch::T5A => {
            n.lut_b = get(w, "lutb");
        }
        Tnn5Arch::T5B | Tnn5Arch::T5B32 | Tnn5Arch::T5B64 | Tnn5Arch::T5B3P | Tnn5Arch::T5B4P => {
            n.dw = get(w, "dw");
            n.dw_b = get(w, "dwb");
            n.l2_w = from_col_major(&get(w, "l2w"), nb * n.l2, if n.pair { 2 * l1 } else { l1 });
            n.l2_b = get(w, "l2b");
        }
    }
    n
}

fn check_graph_parity<G: Gpu>(
    device: &Arc<Device<G>>,
    net: &Tnn5Net,
    rows: &[Rec],
    n: usize,
    label: &str,
) -> Result<(), String> {
    use bullet_trainer::model::ModelEvaluator;
    use bullet_trainer::run::{HostPool, Step};
    let (mapper, defn) = build(net.arch, false, None, 0.0, 1.0, None, None, None, 0.0);
    let mut w = ModelWeights::new(&defn, 1);
    load_into(&mut w, net);
    let rt = extract(&w, net);
    assert_eq!(rt.to_bytes(), net.to_bytes(), "layout roundtrip mismatch");
    let eng = Some(Tnn5::parse(&net.to_bytes()).map_err(|e| format!("engine parse: {e}"))?);
    let mut ev = ModelEvaluator::new(&defn, device.clone()).map_err(|e| format!("{e:?}"))?;
    ev.load_weights(&w).map_err(|e| format!("{e:?}"))?;
    let pool = HostPool::new(device.clone());
    let (mut worst, mut worst_eng, mut sum) = (0f32, 0f32, 0f64);
    for r in rows.iter().take(n) {
        let host = mapper
            .map(&pool, std::slice::from_ref(r), Step::default(), 1)
            .map_err(|e| format!("{e:?}"))?;
        let inputs = host.to_device(device).map_err(|e| format!("{e:?}"))?;
        let out = ev.evaluate(&inputs).map_err(|e| format!("{e:?}"))?;
        let y = match out.get("output").ok_or("no output")?.to_host().map_err(|e| format!("{e:?}"))? {
            TValue::F32(v) => v[0],
            _ => return Err("output not f32".into()),
        };
        let b = mapper::board_of(r, 0);
        let yh = net.forward_y(&b);
        if let Some(ref e) = eng {
            worst_eng = worst_eng.max((yh - e.forward_f32(&b)).abs());
        }
        worst = worst.max((y - yh).abs());
        sum += (y - yh).abs() as f64;
    }
    let cnt = n.min(rows.len()).max(1);
    println!(
        "gpu-parity[{label}] rows {cnt} max|graph - hub| {worst:.3e} mean {:.3e} max|engine_f32 - hub| {worst_eng:.3e}",
        sum / cnt as f64
    );
    if worst < 1e-4 && worst_eng < 1e-4 {
        Ok(())
    } else {
        Err(format!("GPU PARITY FAILED[{label}]: graph={worst:.3e} eng={worst_eng:.3e}"))
    }
}

pub fn parity(arch_spec: &str, stem: &str, n: usize) -> Result<(), String> {
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let mut t = Tdat::open(stem)?;
    let rows = trainer::load_val(&mut t, n)?;
    let arches: Vec<Tnn5Arch> = if arch_spec.eq_ignore_ascii_case("both") {
        vec![Tnn5Arch::T5A, Tnn5Arch::T5B]
    } else if arch_spec.eq_ignore_ascii_case("all") {
        vec![Tnn5Arch::T5A, Tnn5Arch::T5B, Tnn5Arch::T5B32, Tnn5Arch::T5B64]
    } else {
        vec![Tnn5Arch::parse(arch_spec)?]
    };
    for arch in arches {
        let step0 = Tnn5Net::new(arch, 7);
        check_graph_parity(&device, &step0, &rows, n, &format!("{}_step0", arch.name()))?;
        let mut p = Tnn5Net::new(arch, 13);
        for (i, v) in p.lut.iter_mut().enumerate() {
            *v += ((i % 7) as f32 - 3.0) * 0.015;
        }
        for (i, v) in p.dw.iter_mut().enumerate() {
            *v = ((i % 5) as f32 - 2.0) * 0.07;
        }
        for (i, v) in p.dw_b.iter_mut().enumerate() {
            *v += (i % 4) as f32 * 0.03;
        }
        for (i, v) in p.dtab.iter_mut().enumerate() {
            *v = ((i % 13) as f32 - 6.0) * 0.02;
        }
        for (i, v) in p.l1_gw.iter_mut().enumerate() {
            *v = ((i % 7) as f32 - 3.0) * 0.05;
        }
        for (i, v) in p.film_g.iter_mut().enumerate() {
            *v = ((i % 5) as f32 - 2.0) * 0.04;
        }
        for (i, v) in p.film_b.iter_mut().enumerate() {
            *v = ((i % 3) as f32 - 1.0) * 0.03;
        }
        check_graph_parity(&device, &p, &rows, n, &format!("{}_nonzero", arch.name()))?;
    }
    Ok(())
}

pub fn run(arch: Tnn5Arch, c: GpuCfg) -> Result<(), String> {
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let base = if c.init != "bundled" {
        let b = std::fs::read(&c.init).map_err(|e| format!("{}: {e}", c.init))?;
        let net = Tnn5Net::from_bytes(&b)?;
        if net.arch != arch {
            return Err(format!("init {} is {:?}, expected {:?}", c.init, net.arch, arch));
        }
        net
    } else {
        println!("[tnn5] from-scratch init: arch {} seed {}", arch.name(), c.seed);
        Tnn5Net::new(arch, c.seed)
    };
    if c.d4_all && (!c.d4 || c.holdout.is_some()) {
        return Err("--d4-all expands all 8 D4 orientations and conflicts with --no-d4 / --holdout-mode".into());
    }
    if c.d4_all {
        println!("[d4-all] FULL 8x SCRAMBLED D4 QUEUE (TNN5 {})", arch.name());
    } else if c.d4 && c.holdout.is_none() {
        println!("[d4-invariant] 1x BlockPerm pass without replacement (TNN5 {} is D4-invariant; skipping redundant 8x D4 duplicates)", arch.name());
    }
    let teacher: Option<Arc<Nnue>> = match c.teacher.as_deref() {
        Some(path) => {
            let mut nn = Nnue::load(path).map_err(|e| format!("--teacher {path}: {e}"))?;
            nn.drop_f32_reference();
            println!(
                "[distill] teacher {path} (fp={:016x}) weight {:.3} (proven rows stay exact)",
                nn.fingerprint,
                c.teacher_weight
            );
            Some(Arc::new(nn))
        }
        None => None,
    };
    let (mapper, defn) = build(arch, c.holdout.is_some() && c.d4, c.holdout, c.wsum_clip, c.proof_blend, c.result_weight, c.loss_weight, teacher.clone(), c.teacher_weight);
    let mut weights = ModelWeights::new(&defn, c.seed);
    load_into(&mut weights, &base);
    if let Some((muon_lr, mom)) = c.muon {
        let (nb, l1, din) = (base.buckets, base.l1, base.l1_in());
        let mut shapes = vec![crate::gpumuon::MuonShape {
            name: "l1w".into(),
            size: nb * l1 * din,
            rows: l1,
            cols: din,
            buckets: nb,
        }];
        if arch.is_b() {
            // Pair nets (T5B3P) have l2 fan-in 2*l1 — Muon NS dims must match.
            let l2_in = if base.pair { 2 * l1 } else { l1 };
            shapes.push(crate::gpumuon::MuonShape {
                name: "l2w".into(),
                size: nb * base.l2 * l2_in,
                rows: base.l2,
                cols: l2_in,
                buckets: nb,
            });
        }
        for s in &shapes {
            let same: Vec<String> = weights
                .iter()
                .filter(|(_, v)| v.values.size() == s.size)
                .map(|(id, _)| id.clone())
                .collect();
            if same != vec![s.name.clone()] {
                return Err(format!("--opt muon: tensor size {} of {} not unique ({same:?})", s.size, s.name));
            }
        }
        let reg = crate::gpusf::SfReg::<_>::default();
        let sf = crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() };
        println!(
            "[opt] TNN5 {} MUON + SF-ADAMW: muon_lr {muon_lr} mom {mom} blocks={} | sf_lr {} warmup {}",
            arch.name(),
            shapes.len(),
            c.lr,
            c.warmup
        );
        let p = crate::gpumuon::MuonSfParams { sf, shapes, muon_lr, lr0: c.lr, mom };
        let opt = Optimiser::<_, crate::gpumuon::MuonSfAdamW<_>>::new(defn, weights, device, p)
            .map_err(|e| format!("{e:?}"))?;
        return train_with(opt, c, base, mapper, Some(reg), teacher);
    }
    if c.sf {
        let reg = crate::gpusf::SfReg::<_>::default();
        let p = crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() };
        let opt = Optimiser::<_, crate::gpusf::SfAdamW<_>>::new(defn, weights, device, p)
            .map_err(|e| format!("{e:?}"))?;
        return train_with(opt, c, base, mapper, Some(reg), teacher);
    }
    let params = RangerParams { decay: 0.0, beta1: 0.9, beta2: 0.999, min_weight: -1.98, max_weight: 1.98, alpha: 0.5, k: 6 };
    let opt = Optimiser::<_, Ranger<_>>::new(defn, weights, device, params).map_err(|e| format!("{e:?}"))?;
    train_with(opt, c, base, mapper, None, teacher)
}

/// SN3 13-bucket index (mirror engine sn3_bucket; invalid-blocker aware via Board).
fn sn4_bucket13(b: &titanium::board::Board) -> i32 {
    let stones = b.occ[0] | b.occ[1];
    let playable = !b.blockers & ((1u64 << 49) - 1);
    let unreached = (playable & !stones) & !titanium::board::box1(titanium::board::box1(stones));
    let u = usize::from(unreached != 0);
    let e = b.empty().count_ones() as usize;
    (match e {
        38.. => u,
        30..=37 => 2 + u,
        23..=29 => 4 + u,
        17..=22 => 6 + u,
        13..=16 => 8,
        10..=12 => 9,
        7..=9 => 10,
        4..=6 => 11,
        _ => 12,
    }) as i32
}

/// SN4 joint graph (D2470/D2471): T5B4P BigNet head verbatim + SmallNet head reading
/// the same LUT sums (sum_me/sum_opp via sparse affine gather, no kernel change v1).
/// Combined loss in-graph: L_big + lam_item * L_small, lam emitted by the mapper
/// (ramp by step fraction x per-bucket weights). PCGrad custom loop is phase 2.
fn build_sn4(
    w: usize,
    pair: bool,
    gk: usize,
    dw_pair: bool,
    d4: bool,
    holdout: Option<usize>,
    wsum_clip: f32,
    proof_blend: f32,
    rw: Option<crate::targets::Rw>,
    lw: Option<crate::targets::Rw>,
    teacher: Option<Arc<Nnue>>,
    teacher_weight: f32,
    lam_max: f32,
    total_steps: usize,
    loss_mode: u8, // 0=combined, 1=big only, 2=small only (PCGrad two-backward, D2479)
) -> (ModelInputsMapper<Rec>, ModelDefinition) {
    let nb = T5_BUCKETS;
    let pdim = POOL_REGIONS * w;
    let pdim_eff = if dw_pair { 2 * pdim } else { pdim };
    let inputs = ModelInputs::default()
        .add_sparse("pats", (BORDER_D4_TOTAL, 1), SQUARES)
        .add_sparse("pats_opp", (BORDER_D4_TOTAL, 1), SQUARES)
        .add_sparse("bucket", (nb, 1), 1)
        .add_sparse("bk13", (crate::sn3_train::SN3_NB, 1), 1)
        .add_dense("target", (1, 1))
        .add_dense("wt", (1, 1))
        .add_sparse("db_us", (DELTA_BINS, 1), 1)
        .add_sparse("bk_db", (nb * DELTA_BINS, 1), 1)
        .add_dense("glob", (gk, 1))
        .add_dense("lam", (1, 1))
        .add_dense("sctarget", (1, 1))
        .add_dense("one", (1, 1));

    let mapper = ModelInputsMapper::build(&inputs, move |r: &Rec, step, (((((((((((pats, pats_opp), bk), bk13), target), wt), db_us), bk_db), glob), lam), sctarget), one)| {
        let mode = mode_for(d4, holdout, r, step.total_batches());
        let b = mapper::board_of(r, mode);
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        for (dst, &id) in pats.iter_mut().zip(&idx) {
            *dst = id as i32;
        }
        let mut idxo = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.opp(), b.me(), &mut idxo);
        for (dst, &id) in pats_opp.iter_mut().zip(&idxo) {
            *dst = id as i32;
        }
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * nb / 50).min(nb - 1);
        bk[0] = bucket as i32;
        bk13[0] = sn4_bucket13(&b);
        let bk13v = bk13[0] as usize;
        let dt = target_train_rw(r, proof_blend, rw);
        let ty = if dt.proven < 0 && teacher_weight > 0.0 {
            teacher.as_ref().map(|tn| tn.forward_with_dis(&b, 0.0).0)
        } else {
            None
        };
        target[0] = blend_teacher_prob(dt, ty, teacher_weight);
        wt[0] = row_weight(r, wsum_clip, lw);
        sctarget[0] = (r.cp.clamp(-3000.0, 3000.0) / 400.0) as f32;
        one[0] = 1.0;
        // lambda ramp: 0 until 15% of steps, linear to 1.0 at 30%, then full; per-bucket weights.
        let frac = if total_steps > 0 { step.total_batches() as f32 / total_steps as f32 } else { 1.0 };
        let ramp = if frac < 0.15 {
            0.0
        } else if frac < 0.30 {
            (frac - 0.15) / 0.15
        } else {
            1.0
        };
        let wb = match bk13v {
            0..=3 => 0.5,
            4..=9 => 1.25,
            _ => 0.6,
        };
        lam[0] = lam_max * wb * ramp;
        if pair {
            let (dus, _, gv) = crate::globals30::global_features30(&b);
            db_us[0] = dus as i32;
            bk_db[0] = (bucket * DELTA_BINS + dus) as i32;
            glob.copy_from_slice(&gv);
        } else {
            let (dus, _, gv) = nnfeat::global_features(&b);
            db_us[0] = dus as i32;
            bk_db[0] = (bucket * DELTA_BINS + dus) as i32;
            glob.copy_from_slice(&gv);
        }
        // bk sparse input set above from the computed bucket index.
    });

    let defn = ModelDefinition::build(&inputs, move |b, (((((((((((pats, pats_opp), bucket), bk13), target), wt), db_us), bk_db), glob), lam), sctarget), one)| {
        let lutw = b.new_weights("lutw", (w, BORDER_D4_TOTAL), InitSettings::Zeroed);
        let dw = b.new_weights("dw", (w, D4_RADII), InitSettings::Zeroed);
        let dwb = b.new_weights("dwb", (w, 1), InitSettings::Zeroed);
        let dtab = b.new_weights("dtab", (pdim_eff, DELTA_BINS), InitSettings::Zeroed);
        let a1 = b.new_affine("l1", pdim_eff, nb * T5B_L1);
        let l1gw = b.new_weights("l1gw", (nb * T5B_L1, gk), InitSettings::Zeroed);
        let filmg = b.new_weights("filmg", (T5B_L1, nb * DELTA_BINS), InitSettings::Zeroed);
        let filmb = b.new_weights("filmb", (T5B_L1, nb * DELTA_BINS), InitSettings::Zeroed);
        let l2_in_w = if pair { 2 * T5B_L1 } else { T5B_L1 };
        let a2 = b.new_affine("l2", l2_in_w, nb * T5B_L2);
        let ao = b.new_affine("out", if pair { 2 * (T5B_L1 + T5B_L2) } else { T5B_L1 + T5B_L2 }, nb);

        let pooled = if dw_pair { lutw.t5b_front_pair(dw, dwb, pats) } else { lutw.t5b_front(dw, dwb, pats) };
        let p_in = (pooled + dtab.matmul(db_us)).crelu();
        let h1_raw = (a1.forward(p_in) + l1gw.matmul(glob)).select(bucket).crelu();
        let h1 = h1_raw + h1_raw * filmg.matmul(bk_db) + filmb.matmul(bk_db);
        let y = if pair {
            let p1 = h1.crelu().concat(h1.screlu());
            let h2 = a2.forward(p1).select(bucket).crelu();
            let p2 = h2.concat(h2.screlu());
            ao.forward(p1.concat(p2)).select(bucket)
        } else {
            let h2 = a2.forward(h1.crelu()).select(bucket).crelu();
            ao.forward(h1.concat(h2)).select(bucket)
        };
        let loss_big = (y.sigmoid().power_error(target, 2.5) * wt).reduce_sum_batch();

        // SmallNet head on shared LUT sums (dual perspective, same lutw matrix).
        let sum_me = lutw.matmul(pats);
        let sum_opp = lutw.matmul(pats_opp);
        let sn_in = sum_me.concat(sum_opp);
        let sn_hw = b.new_weights("sn_hw", (crate::sn3_train::SN3_H, 2 * w + 1), InitSettings::Normal { mean: 0.0, stdev: 0.1 });
        let sn_pre = sn_hw.matmul(sn_in.concat(one));
        let sn_qc = sn_pre.crelu();
        let sn_pair = sn_qc.concat(sn_qc.screlu());
        let sn_head = b.new_weights("sn_head", (4 * crate::sn3_train::SN3_NB, 2 * crate::sn3_train::SN3_H + 1), InitSettings::Normal { mean: 0.0, stdev: 0.05 });
        let sn_skip = b.new_weights("sn_skip", (4 * crate::sn3_train::SN3_NB, gk), InitSettings::Zeroed);
        let y52 = sn_head.matmul(sn_pair.concat(one)) + sn_skip.matmul(glob);
        let ys = y52.select(bk13);
        let mu_s = ys.slice_rows(0, 1);
        let dhi_s = ys.slice_rows(1, 2);
        let dlo_s = ys.slice_rows(2, 3);
        let dis_s = ys.slice_rows(3, 4);
        let mu_sg = mu_s.detach();
        let e_hi = (sctarget - mu_sg).relu() - dhi_s.relu();
        let l_hi = e_hi.relu() * 0.98 + (e_hi * -1.0).relu() * 0.02;
        let e_lo = (mu_sg - sctarget).relu() - dlo_s.relu();
        let l_lo = e_lo.relu() * 0.98 + (e_lo * -1.0).relu() * 0.02;
        let l_mu = (mu_s - sctarget).abs();
        let l_dis = (dis_s - (sctarget - mu_sg).abs()).abs();
        let small_per_item = l_mu + l_hi + l_lo + l_dis;
        let loss_small = ((small_per_item * lam) * wt).reduce_sum_batch();
        let loss = match loss_mode {
            1 => loss_big,
            2 => loss_small,
            _ => loss_big + loss_small,
        };
        (Some(loss), vec![("output".to_string(), y), ("smallout".to_string(), ys)])
    });

    (mapper, defn)
}

pub fn run_sn4(c: GpuCfg, lam_max: f32, pcgrad: bool, mask16: bool) -> Result<(), String> {
    if pcgrad {
        return run_sn4_pcgrad(c, lam_max, mask16);
    }
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let base = if c.init != "bundled" {
        let b = std::fs::read(&c.init).map_err(|e| format!("{}: {e}", c.init))?;
        let net = Tnn5Net::from_bytes(&b)?;
        if net.arch != Tnn5Arch::T5B4P {
            return Err(format!("--init {} is {:?}, expected T5B4P for SN4", c.init, net.arch));
        }
        net
    } else {
        println!("[sn4] from-scratch init: arch T5B4P seed {}", c.seed);
        Tnn5Net::new(Tnn5Arch::T5B4P, c.seed)
    };
    let teacher: Option<Arc<Nnue>> = match c.teacher.as_deref() {
        Some(path) => {
            let mut nn = Nnue::load(path).map_err(|e| format!("--teacher {path}: {e}"))?;
            nn.drop_f32_reference();
            println!("[distill] teacher {path} (fp={:016x}) weight {:.3}", nn.fingerprint, c.teacher_weight);
            Some(Arc::new(nn))
        }
        None => None,
    };
    let total_steps = if c.steps > (1 << 30) {
        // epoch-rule mode: c.steps is a sentinel; estimate ~20 epochs of batches for the lambda ramp.
        (crate::trainer::Tdat::open(&c.data).map(|t| t.rows).unwrap_or(1_000_000) * 55 * 8 / c.bs.max(1)) * 20
    } else {
        c.steps.max(1)
    };
    let (mapper, defn) = build_sn4(T5B32_WIDTH, true, crate::globals30::GLOBAL_K3, true, c.holdout.is_some() && c.d4, c.holdout, c.wsum_clip, c.proof_blend, c.result_weight, c.loss_weight, teacher.clone(), c.teacher_weight, lam_max, total_steps, 0);
    let mut weights = ModelWeights::new(&defn, c.seed);
    load_into(&mut weights, &base);
    if let Some((muon_lr, mom)) = c.muon {
        let (nb, l1, din) = (base.buckets, base.l1, base.l1_in());
        let l2_in = if base.pair { 2 * l1 } else { l1 };
        let shapes = vec![
            crate::gpumuon::MuonShape { name: "l1w".into(), size: nb * l1 * din, rows: l1, cols: din, buckets: nb },
            crate::gpumuon::MuonShape { name: "l2w".into(), size: nb * base.l2 * l2_in, rows: base.l2, cols: l2_in, buckets: nb },
            crate::gpumuon::MuonShape { name: "sn_hw".into(), size: crate::sn3_train::SN3_H * (2 * T5B32_WIDTH + 1), rows: crate::sn3_train::SN3_H, cols: 2 * T5B32_WIDTH + 1, buckets: 1 },
            crate::gpumuon::MuonShape { name: "sn_head".into(), size: 4 * crate::sn3_train::SN3_NB * (2 * crate::sn3_train::SN3_H + 1), rows: 4, cols: 2 * crate::sn3_train::SN3_H + 1, buckets: crate::sn3_train::SN3_NB },
        ];
        for s in &shapes {
            let same: Vec<String> = weights.iter().filter(|(_, v)| v.values.size() == s.size).map(|(id, _)| id.clone()).collect();
            if same != vec![s.name.clone()] {
                return Err(format!("--opt muon: tensor size {} of {} not unique ({same:?})", s.size, s.name));
            }
        }
        let reg = crate::gpusf::SfReg::<_>::default();
        let sf = crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() };
        println!("[opt] SN4 MUON + SF-ADAMW: muon_lr {muon_lr} mom {mom} blocks={} | sf_lr {} warmup {} lam_max {lam_max}", shapes.len(), c.lr, c.warmup);
        let p = crate::gpumuon::MuonSfParams { sf, shapes, muon_lr, lr0: c.lr, mom };
        let opt = Optimiser::<_, crate::gpumuon::MuonSfAdamW<_>>::new(defn, weights, device, p).map_err(|e| format!("{e:?}"))?;
        return train_with(opt, c, base, mapper, Some(reg), teacher);
    }
    if c.sf {
        let reg = crate::gpusf::SfReg::<_>::default();
        let p = crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() };
        let opt = Optimiser::<_, crate::gpusf::SfAdamW<_>>::new(defn, weights, device, p).map_err(|e| format!("{e:?}"))?;
        return train_with(opt, c, base, mapper, Some(reg), teacher);
    }
    let params = RangerParams { decay: 0.0, beta1: 0.9, beta2: 0.999, min_weight: -1.98, max_weight: 1.98, alpha: 0.5, k: 6 };
    let opt = Optimiser::<_, Ranger<_>>::new(defn, weights, device, params).map_err(|e| format!("{e:?}"))?;
    train_with(opt, c, base, mapper, None, teacher)
}

/// SN4 asymmetric LUT gradient projection (Gemini Q3, D2470): merge SmallNet grads
/// into BigNet grads in-place. Per LUT row: if dot(g_sn, g_big) < 0, subtract the
/// parallel component (g_sn,proj = g_sn - (dot/norm2)*g_big) so SmallNet never
/// reverses a BigNet feature direction; BigNet grads are never projected.
/// mask16 (16+16 partition arm): SmallNet contributes nothing on channels 0..16
/// (merged grad there is exactly g_big). Buffers are row-major [rows][cols].
pub fn sn4_project_and_merge(g_big: &mut [f32], g_sn: &[f32], rows: usize, cols: usize, mask16: bool) {
    debug_assert_eq!(g_big.len(), rows * cols);
    debug_assert_eq!(g_sn.len(), rows * cols);
    for r in 0..rows {
        let base = r * cols;
        let mut dot = 0f32;
        let mut norm2 = 0f32;
        for c in 0..cols {
            let gb = g_big[base + c];
            let gs = if mask16 && c < 16 { 0.0 } else { g_sn[base + c] };
            dot += gb * gs;
            norm2 += gb * gb;
        }
        let alpha = if dot < 0.0 { dot / (norm2 + 1e-12) } else { 0.0 };
        for c in 0..cols {
            if mask16 && c < 16 {
                continue;
            }
            let gs = g_sn[base + c];
            g_big[base + c] += gs - alpha * g_big[base + c];
        }
    }
}

#[cfg(test)]
mod sn4_tests {
    use super::sn4_project_and_merge;

    #[test]
    fn projection_no_conflict_passthrough() {
        // g_sn aligned with g_big (dot > 0): merged = g_big + g_sn verbatim.
        let mut gb = vec![1.0f32, 2.0, 3.0, 4.0];
        let gs = vec![0.5f32, 1.0, 1.5, 2.0];
        sn4_project_and_merge(&mut gb, &gs, 1, 4, false);
        assert_eq!(gb, vec![1.5, 3.0, 4.5, 6.0]);
    }

    #[test]
    fn projection_conflict_orthogonalizes() {
        // g_sn = -g_big (dot < 0): projected g_sn must be orthogonal to g_big.
        let mut gb = vec![1.0f32, 2.0, 3.0, 4.0];
        let gs = vec![-1.0f32, -2.0, -3.0, -4.0];
        let gb0 = gb.clone();
        sn4_project_and_merge(&mut gb, &gs, 1, 4, false);
        // merged - gb0 is the projected g_sn; its dot with gb0 must vanish.
        let proj: Vec<f32> = gb.iter().zip(&gb0).map(|(m, b)| m - b).collect();
        let dot: f32 = proj.iter().zip(&gb0).map(|(p, b)| p * b).sum();
        assert!(dot.abs() < 1e-5, "projected dot should be ~0, got {dot}");
    }

    #[test]
    fn projection_mask16_protects_channels() {
        // 32 cols, mask16: merged cols 0..16 stay exactly g_big even under conflict.
        let cols = 32;
        let mut gb: Vec<f32> = (0..cols).map(|c| (c as f32) * 0.25 + 0.5).collect();
        let gb0 = gb.clone();
        let gs: Vec<f32> = gb0.iter().map(|b| -b).collect();
        sn4_project_and_merge(&mut gb, &gs, 1, cols, true);
        for c in 0..16 {
            assert_eq!(gb[c], gb0[c], "protected channel {c} must be untouched");
        }
        // Global invariant: merged grad preserves BigNet direction norm exactly
        // (dot(merged, g_big) == ||g_big||^2), even under masking+conflict.
        let dot_all: f32 = gb.iter().zip(&gb0).map(|(m, b)| m * b).sum();
        let norm2: f32 = gb0.iter().map(|b| b * b).sum();
        assert!((dot_all - norm2).abs() < 1e-3, "merged dot {dot_all} must equal norm2 {norm2}");
    }
}

/// Gate-0 SmallNet metrics (Gemini Q1): mean bound width (cp), lo/hi violation %
/// on val rows, CPU forward from averaged weights (col-major weight layout like sn3 export).
fn sn4_gate0_metrics(avg: &ModelWeights, net: &Tnn5Net, val: &[Rec], cap: usize) -> (f64, f64, f64) {
    let hw = get(avg, "sn_hw");
    let head = get(avg, "sn_head");
    let skip = get(avg, "sn_skip");
    let w = T5B32_WIDTH;
    let h = crate::sn3_train::SN3_H;
    let nb13 = crate::sn3_train::SN3_NB;
    let (mut wsum, mut vlo, mut vhi, mut n) = (0f64, 0usize, 0usize, 0usize);
    for r in val.iter().take(cap) {
        let b = mapper::board_of(r, 0);
        let mut ids_m = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut ids_m);
        let mut ids_o = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.opp(), b.me(), &mut ids_o);
        let mut sum = vec![0f32; 2 * w];
        for &id in &ids_m {
            for c in 0..w {
                sum[c] += net.lut[id as usize * w + c];
            }
        }
        for &id in &ids_o {
            for c in 0..w {
                sum[w + c] += net.lut[id as usize * w + c];
            }
        }
        let mut pre = vec![0f32; h];
        for j in 0..(2 * w) {
            for oo in 0..h {
                pre[oo] += hw[j * h + oo] * sum[j];
            }
        }
        for oo in 0..h {
            pre[oo] += hw[(2 * w) * h + oo];
        }
        let qc: Vec<f32> = pre.iter().map(|x| x.clamp(0.0, 1.0)).collect();
        let mut pair: Vec<f32> = qc.iter().cloned().chain(qc.iter().map(|x| x * x)).collect();
        pair.push(1.0);
        let (_, _, gv) = crate::globals30::global_features30(&b);
        let bk = sn4_bucket13(&b) as usize;
        let mut y = [0f32; 4];
        for o in 0..4 {
            let row = bk * 4 + o;
            let mut v = 0f32;
            for j in 0..pair.len() {
                v += head[j * (4 * nb13) + row] * pair[j];
            }
            for (g, &gvv) in gv.iter().enumerate() {
                v += skip[g * (4 * nb13) + row] * gvv;
            }
            y[o] = v;
        }
        let mu = y[0] * 400.0;
        let up = mu + y[1].max(0.0) * 400.0;
        let lo = mu - y[2].max(0.0) * 400.0;
        let yy = r.cp.clamp(-3000.0, 3000.0);
        wsum += (up - lo) as f64;
        if yy < lo {
            vlo += 1;
        }
        if yy > up {
            vhi += 1;
        }
        n += 1;
    }
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    (wsum / n as f64, 100.0 * vlo as f64 / n as f64, 100.0 * vhi as f64 / n as f64)
}

/// SN4 PCGrad custom loop (D2479/D2480): two backwards (big/small loss roots over the
/// shared LUT), asymmetric row-wise projection of LUT grads on CPU (425KB x2 per step,
/// negligible at ~35 steps/s), merged single optimiser update. Muon+SF only v1.
pub fn run_sn4_pcgrad(c: GpuCfg, lam_max: f32, mask16: bool) -> Result<(), String> {
    use bullet_gpu::buffer::{Buffer, SyncOnValue};
    use bullet_gpu::function::Function;
    use bullet_trainer::model::TensorMap;
    use bullet_trainer::run::{DataLoader, HostPool, Step};
    use std::collections::BTreeMap;
    use std::sync::mpsc;
    if c.resume {
        return Err("sn4 pcgrad resume not implemented v1 (restart from scratch)".into());
    }
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let base = if c.init != "bundled" {
        let b = std::fs::read(&c.init).map_err(|e| format!("{}: {e}", c.init))?;
        let net = Tnn5Net::from_bytes(&b)?;
        if net.arch != Tnn5Arch::T5B4P {
            return Err(format!("--init {} is {:?}, expected T5B4P for SN4", c.init, net.arch));
        }
        net
    } else {
        Tnn5Net::new(Tnn5Arch::T5B4P, c.seed)
    };
    let teacher: Option<Arc<Nnue>> = match c.teacher.as_deref() {
        Some(path) => {
            let mut nn = Nnue::load(path).map_err(|e| format!("--teacher {path}: {e}"))?;
            nn.drop_f32_reference();
            Some(Arc::new(nn))
        }
        None => None,
    };
    let total_steps = if c.steps > (1 << 30) {
        (crate::trainer::Tdat::open(&c.data).map(|t| t.rows).unwrap_or(1_000_000) * 55 * 8 / c.bs.max(1)) * 20
    } else {
        c.steps.max(1)
    };
    let (mapper, defn_big) = build_sn4(T5B32_WIDTH, true, crate::globals30::GLOBAL_K3, true, c.holdout.is_some() && c.d4, c.holdout, c.wsum_clip, c.proof_blend, c.result_weight, c.loss_weight, teacher.clone(), c.teacher_weight, lam_max, total_steps, 1);
    let (_m2, defn_small) = build_sn4(T5B32_WIDTH, true, crate::globals30::GLOBAL_K3, true, c.holdout.is_some() && c.d4, c.holdout, c.wsum_clip, c.proof_blend, c.result_weight, c.loss_weight, teacher.clone(), c.teacher_weight, lam_max, total_steps, 2);
    let mut weights = ModelWeights::new(&defn_big, c.seed);
    load_into(&mut weights, &base);
    let reg = crate::gpusf::SfReg::<_>::default();
    if let Some((muon_lr, mom)) = c.muon {
        let (nb, l1, din) = (base.buckets, base.l1, base.l1_in());
        let l2_in = if base.pair { 2 * l1 } else { l1 };
        let shapes = vec![
            crate::gpumuon::MuonShape { name: "l1w".into(), size: nb * l1 * din, rows: l1, cols: din, buckets: nb },
            crate::gpumuon::MuonShape { name: "l2w".into(), size: nb * base.l2 * l2_in, rows: base.l2, cols: l2_in, buckets: nb },
            crate::gpumuon::MuonShape { name: "sn_hw".into(), size: crate::sn3_train::SN3_H * (2 * T5B32_WIDTH + 1), rows: crate::sn3_train::SN3_H, cols: 2 * T5B32_WIDTH + 1, buckets: 1 },
            crate::gpumuon::MuonShape { name: "sn_head".into(), size: 4 * crate::sn3_train::SN3_NB * (2 * crate::sn3_train::SN3_H + 1), rows: 4, cols: 2 * crate::sn3_train::SN3_H + 1, buckets: crate::sn3_train::SN3_NB },
        ];
        for s in &shapes {
            let same: Vec<String> = weights.iter().filter(|(_, v)| v.values.size() == s.size).map(|(id, _)| id.clone()).collect();
            if same != vec![s.name.clone()] {
                return Err(format!("--opt muon: tensor size {} of {} not unique ({same:?})", s.size, s.name));
            }
        }
        let sf = crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() };
        let p = crate::gpumuon::MuonSfParams { sf, shapes, muon_lr, lr0: c.lr, mom };
        let opt = Optimiser::<_, crate::gpumuon::MuonSfAdamW<_>>::new(defn_big, weights, device.clone(), p).map_err(|e| format!("{e:?}"))?;
        return sn4_pcgrad_loop(opt, c, base, mapper, reg, teacher, defn_small, device, lam_max, mask16);
    }
    if c.sf {
        let p = crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() };
        let opt = Optimiser::<_, crate::gpusf::SfAdamW<_>>::new(defn_big, weights, device.clone(), p).map_err(|e| format!("{e:?}"))?;
        return sn4_pcgrad_loop(opt, c, base, mapper, reg, teacher, defn_small, device, lam_max, mask16);
    }
    Err("--sn4-pcgrad v1 requires --opt muon (or sfadamw)".into())
}

fn sn4_pcgrad_loop<G: Gpu, S: bullet_trainer::optimiser::OptimiserState<G>>(
    mut opt: Optimiser<G, S>,
    c: GpuCfg,
    base: Tnn5Net,
    mapper: ModelInputsMapper<Rec>,
    reg: crate::gpusf::SfReg<G>,
    teacher: Option<Arc<Nnue>>,
    defn_small: ModelDefinition,
    device: Arc<Device<G>>,
    lam_max: f32,
    mask16: bool,
) -> Result<(), String> {
    use bullet_gpu::buffer::{Buffer, SyncOnValue};
    use bullet_gpu::function::Function;
    use bullet_trainer::model::TensorMap;
    use bullet_trainer::run::{DataLoader, HostPool, Step};
    use std::collections::BTreeMap;
    use std::sync::mpsc;
    // Lower both backwards (distinct grad buffer allocations, shared weight buffers).
    let frozen = std::collections::BTreeSet::new();
    let (fdef_big, map_big, _) = opt.definition().lower_backward(&frozen, c.bs, false, false).map_err(|e| format!("{e:?}"))?;
    let (fdef_small, map_small, _) = defn_small.lower_backward(&frozen, c.bs, false, false).map_err(|e| format!("{e:?}"))?;
    let mut bwd_big = Function::new(device.clone(), fdef_big.ir().clone()).map_err(|e| format!("{e:?}"))?;
    bwd_big.prealloc().map_err(|e| format!("{e:?}"))?;
    let mut bwd_small = Function::new(device.clone(), fdef_small.ir().clone()).map_err(|e| format!("{e:?}"))?;
    bwd_small.prealloc().map_err(|e| format!("{e:?}"))?;
    // Tensor maps per backward (distinct grad buffers, shared weight buffers).
    let fmap_big = fdef_big.map();
    let fmap_small = fdef_small.map();
    let mut tensor_big: BTreeMap<_, Arc<Buffer<G>>> = BTreeMap::new();
    let mut grads_big: BTreeMap<String, Arc<Buffer<G>>> = BTreeMap::new();
    for (mid, (name, _)) in opt.definition().ir().weights() {
        let tid = *fmap_big.get(mid).unwrap();
        let gid = *map_big.get(mid).unwrap();
        let ty = opt.definition().ir().node(*mid).ty();
        let bullet_compiler::model::Layout::Dense(dtype) = ty.layout() else { unreachable!() };
        let size = ty.shape().size();
        let grad = Buffer::zeroed(&device, dtype, size).map_err(|e| format!("{e:?}"))?;
        tensor_big.insert(tid, opt.weights().get(name).unwrap().clone());
        tensor_big.insert(gid, grad.clone());
        grads_big.insert(name.clone(), grad);
    }
    let mut tensor_small: BTreeMap<_, Arc<Buffer<G>>> = BTreeMap::new();
    let mut grads_small: BTreeMap<String, Arc<Buffer<G>>> = BTreeMap::new();
    for (mid, (name, _)) in defn_small.ir().weights() {
        let tid = *fmap_small.get(mid).unwrap();
        let gid = *map_small.get(mid).unwrap();
        let ty = defn_small.ir().node(*mid).ty();
        let bullet_compiler::model::Layout::Dense(dtype) = ty.layout() else { unreachable!() };
        let size = ty.shape().size();
        let grad = Buffer::zeroed(&device, dtype, size).map_err(|e| format!("{e:?}"))?;
        tensor_small.insert(tid, opt.weights().get(name).unwrap().clone());
        tensor_small.insert(gid, grad.clone());
        grads_small.insert(name.clone(), grad);
    }
    let loss_buf_big = Buffer::from_host(&device, &TValue::F32(vec![0.0])).map_err(|e| format!("{e:?}"))?;
    tensor_big.insert(*fmap_big.get(&opt.definition().loss().unwrap()).unwrap(), loss_buf_big.clone());
    let loss_buf_small = Buffer::from_host(&device, &TValue::F32(vec![0.0])).map_err(|e| format!("{e:?}"))?;
    tensor_small.insert(*fmap_small.get(&defn_small.loss().unwrap()).unwrap(), loss_buf_small.clone());
    let mut input_names_big = Vec::new();
    for (mid, name) in opt.definition().ir().inputs() {
        input_names_big.push((*fmap_big.get(mid).unwrap(), name.clone()));
    }
    let mut input_names_small = Vec::new();
    for (mid, name) in defn_small.ir().inputs() {
        input_names_small.push((*fmap_small.get(mid).unwrap(), name.clone()));
    }
    // Merged gradient map: big grads, sn_* entries replaced by small-path grads;
    // lutw entry points at grads_big's buffer (projected in-place each step).
    let mut merged: TensorMap<G> = grads_big.clone();
    for (k, v) in &grads_small {
        if k.starts_with("sn_") {
            merged.insert(k.clone(), v.clone());
        }
    }
    let lutw_big_buf = grads_big.get("lutw").unwrap().clone();
    let lutw_small_buf = grads_small.get("lutw").unwrap().clone();
    // Schedule / val setup (mirrors train_with).
    std::fs::create_dir_all(&c.out).map_err(|e| e.to_string())?;
    let mut valf = Tdat::open(&c.val)?;
    let mut val = trainer::load_val(&mut valf, c.val_rows)?;
    rewrite_val_rows(&mut val, c.threads, c.result_weight, teacher.as_deref(), c.teacher_weight);
    let sb = c.eval_every.max(1);
    let total_sb = (c.steps + sb - 1) / sb;
    let steps = TrainingSteps { batch_size: c.bs, batches_per_superbatch: sb, start_superbatch: 1, end_superbatch: total_sb };
    let (lr0, lr_min, warmup, total) = (c.lr, c.lr_min, c.warmup, total_sb * sb);
    let lr_scale = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits()));
    let ram = if c.ram { Some(Arc::new(Tdat::open_ram(&c.data)?)) } else { None };
    let reader = if c.d4_all {
        TdatReader::new(c.data.clone(), c.seed, ram, true)
    } else if c.d4 && c.holdout.is_none() {
        TdatReader::new_perm(c.data.clone(), c.seed, ram)
    } else {
        TdatReader::new(c.data.clone(), c.seed, ram, false)
    };
    let mut loader = ReadMapLoader::new(reader, mapper, c.threads.min(255) as u8);
    let epoch_rule = c.epoch_rule;
    let d4_mult = if c.d4_all { mapper::MODES } else { 1 };
    let epoch_batches = if epoch_rule { (Tdat::open(&c.data)?.rows * d4_mult).div_ceil(c.bs).max(1) } else { 0 };
    let mut probe = {
        let mut t = Tdat::open(&c.data)?;
        trainer::load_val(&mut t, c.val_rows.min(16384))?
    };
    rewrite_val_rows(&mut probe, c.threads, c.result_weight, teacher.as_deref(), c.teacher_weight);
    let init_mse = tnn5_train::evaluate(&base, &val, c.threads).mse;
    println!("[sn4-pcgrad] lam_max={lam_max} mask16={mask16} bs={} sb={} total_sb={} init_mse={init_mse:.6}", c.bs, sb, total_sb);
    // Dataloader thread (bullet run.rs pattern).
    let (sender, receiver) = mpsc::sync_channel(32);
    let pool = HostPool::new(device.clone());
    let bs = c.bs;
    let dataloader = std::thread::spawn(move || {
        let mut step = Step::from(steps);
        loader.map_batches(&pool, step, bs, |batch| {
            if sender.send(batch).is_err() {
                return true;
            }
            step.step();
            step.finished()
        })
    });
    let copy_stream = device.new_stream().map_err(|e| format!("{e:?}"))?;
    let compute_stream = device.new_stream().map_err(|e| format!("{e:?}"))?;
    let tgf = Buffer::from_host(&device, &TValue::F32(vec![1.0 / c.bs as f32])).map_err(|e| format!("{e:?}"))?;
    let tlr = Buffer::from_host(&device, &TValue::F32(vec![0.0])).map_err(|e| format!("{e:?}"))?;
    let first_batch = receiver.recv().map_err(|_| "dataloader ended before first batch".to_string())?;
    let mut batch_on_device = first_batch.to_device(&device).map_err(|e| format!("{e:?}"))?;
    let mut next_on_device: BTreeMap<_, Arc<Buffer<G>>> = batch_on_device
        .iter()
        .map(|(id, tensor)| {
            let buf = Buffer::zeroed(&device, tensor.dtype(), tensor.size()).map_err(|e| format!("{e:?}"))?;
            Ok((id.clone(), buf))
        })
        .collect::<Result<BTreeMap<_, Arc<Buffer<G>>>, String>>()?;
    for (tid, name) in &input_names_big {
        tensor_big.insert(*tid, batch_on_device.get(name).unwrap().clone());
    }
    for (tid, name) in &input_names_small {
        tensor_small.insert(*tid, batch_on_device.get(name).unwrap().clone());
    }
    let read_loss = |buf: &Arc<Buffer<G>>| -> Result<f32, String> {
        let t = buf.to_host_async(&copy_stream).map(SyncOnValue::value).map_err(|e| format!("{e:?}"))?.map_err(|e| format!("{e:?}"))?;
        match t {
            TValue::F32(v) => Ok(v[0]),
            _ => Err("loss not f32".into()),
        }
    };
    // Val/callback state (mirrors train_with).
    let mut best = f64::MAX;
    let mut since_best = 0usize;
    let mut batches_flat = 0usize;
    let mut flat_epochs_done = 0usize;
    let mut drops = 0usize;
    let mut last: Option<String> = None;
    let mut ema_net: Option<Tnn5Net> = None;
    let mut step = Step::from(steps);
    let mut batch_queued = true;
    let mut running_loss = 0f32;
    let mut stop_after_sb = false;
    while batch_queued {
        if step.finished() {
            break;
        }
        let lrate = lr_at(step.total_batches(), total, lr0, lr_min, warmup) * f32::from_bits(lr_scale.load(std::sync::atomic::Ordering::Relaxed));
        let lr_val = TValue::F32(vec![lrate]);
        let lrdrop = tlr.copy_from_host_async(&copy_stream, &lr_val).map_err(|e| format!("{e:?}"))?;
        let _ = lrdrop.value().map_err(|e| format!("{e:?}"))?;
        let exec_big = bwd_big.execute(compute_stream.clone(), &tensor_big).map_err(|e| format!("{e:?}"))?;
        let exec_small = bwd_small.execute(compute_stream.clone(), &tensor_small).map_err(|e| format!("{e:?}"))?;
        let _ = exec_big.value().map_err(|e| format!("{e:?}"))?;
        let _ = exec_small.value().map_err(|e| format!("{e:?}"))?;
        // Project LUT grads on CPU (425KB x2; negligible at ~35 steps/s), write merged back.
        {
            let t1 = lutw_big_buf.to_host_async(&copy_stream).map(SyncOnValue::value).map_err(|e| format!("{e:?}"))?.map_err(|e| format!("{e:?}"))?;
            let t2 = lutw_small_buf.to_host_async(&copy_stream).map(SyncOnValue::value).map_err(|e| format!("{e:?}"))?.map_err(|e| format!("{e:?}"))?;
            let (TValue::F32(mut gbv), TValue::F32(gsv)) = (t1, t2) else { return Err("lutw grad not f32".into()) };
            sn4_project_and_merge(&mut gbv, &gsv, BORDER_D4_TOTAL, T5B32_WIDTH, mask16);
            let gb_val = TValue::F32(gbv);
            let back = lutw_big_buf.copy_from_host_async(&copy_stream, &gb_val).map_err(|e| format!("{e:?}"))?;
            back.value().map_err(|e| format!("{e:?}"))?;
        }
        let upd = opt.update(&compute_stream, tgf.clone(), tlr.clone(), &merged).map_err(|e| format!("{e:?}"))?;
        upd.sync().map_err(|e| format!("{e:?}"))?;
        running_loss += (read_loss(&loss_buf_big)? + read_loss(&loss_buf_small)?) / c.bs as f32;
        match receiver.recv() {
            Ok(next_host) => {
                drop(next_host.copy_to_device_async(&copy_stream, &next_on_device).map_err(|e| format!("{e:?}"))?);
                std::mem::swap(&mut batch_on_device, &mut next_on_device);
                for (tid, name) in &input_names_big {
                    tensor_big.insert(*tid, batch_on_device.get(name).unwrap().clone());
                }
                for (tid, name) in &input_names_small {
                    tensor_small.insert(*tid, batch_on_device.get(name).unwrap().clone());
                }
            }
            Err(_) => {
                batch_queued = false;
            }
        }
        if step.batch() == step.batches_per_superbatch() - 1 {
            let sbn = step.total_batches() / sb;
            let cpu = opt.cpu_weights().expect("sync weights");
            let avg = crate::gpusf::averaged_weights(&reg, &cpu).expect("sf averaged");
            let net = extract(&avg, &base);
            let v = tnn5_train::evaluate(&net, &val, c.threads);
            let (width, vlo, vhi) = sn4_gate0_metrics(&avg, &net, &val, 20_000);
            let mut line = format!(
                "[sn4-pcgrad sb {}] live mse {:.6} proven {:.6} other {:.6} | small width {:.0}cp viol lo {:.2}% hi {:.2}% | loss {:.4}",
                sbn, v.mse, v.mse_proven, v.mse_other, width, vlo, vhi, running_loss
            );
            running_loss = 0.0;
            drop(cpu);
            let trs = tnn5_train::evaluate(&net, &probe, c.threads);
            line += &format!(" | train-proven {:.6} (n={})", trs.mse_proven, trs.n_proven);
            let (mut pick, mut pick_mse) = (net.clone(), v.mse);
            if c.ema > 0.0 {
                match ema_net.as_mut() {
                    Some(e) => e.blend_from(&net, c.ema),
                    None => ema_net = Some(net.clone()),
                }
                let ev = tnn5_train::evaluate(ema_net.as_ref().unwrap(), &val, c.threads);
                line += &format!(" | ema {:.6}", ev.mse);
                if ev.mse <= pick_mse {
                    pick = ema_net.as_ref().unwrap().clone();
                    pick_mse = ev.mse;
                }
            }
            let ckpt_name = format!("ckpt_{}.tnn", step.total_batches());
            let bytes = pick.to_bytes();
            let path = format!("{}/{ckpt_name}", c.out);
            std::fs::write(&path, &bytes).expect("save net");
            crate::prov::record(&c.out, &ckpt_name, &bytes, pick_mse, &c.val, c.val_rows, sbn);
            if !c.keep_all {
                if let Some(prev) = last.replace(path.clone()) {
                    if std::path::Path::new(&prev).file_name() != Some(std::ffi::OsStr::new("best.tnn")) {
                        let _ = std::fs::remove_file(prev);
                    }
                }
            }
            let improved = pick_mse + c.min_delta < best;
            if pick_mse < best {
                let gain = if best < f64::MAX { format!(" ({:+.6})", pick_mse - best) } else { String::new() };
                best = pick_mse;
                let bp = format!("{}/best.tnn", c.out);
                std::fs::write(&bp, &bytes).expect("save best");
                crate::prov::record(&c.out, "best.tnn", &bytes, pick_mse, &c.val, c.val_rows, sbn);
                // Snapshot SmallNet head weights at the BigNet-best superbatch (len-prefixed vecs).
                {
                    let mut buf = Vec::new();
                    for id in ["sn_hw", "sn_head", "sn_skip"] {
                        let v = get(&avg, id);
                        buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
                        for x in &v {
                            buf.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    let _ = std::fs::write(format!("{}/best_sn.bin", c.out), &buf);
                }
                println!("{line} | NEW BEST {:.6}{gain} -> {bp}", best);
            } else {
                println!("{line} | no beat (best {:.6})", best);
            }
            if improved {
                since_best = 0;
                batches_flat = 0;
                flat_epochs_done = 0;
            } else {
                since_best += 1;
                batches_flat += sb;
            }
            if c.guard > 0.0 && v.mse > init_mse * c.guard as f64 {
                eprintln!("ABORT: val mse {:.6} > guard ({}x init {init_mse:.6})", v.mse, c.guard);
                std::process::exit(2);
            }
            let ckpt_dir = format!("{}/bullet_ckpt", c.out);
            let _ = std::fs::create_dir_all(&ckpt_dir);
            if opt.write_to_checkpoint(&ckpt_dir).is_ok() {
                let _ = std::fs::write(format!("{}/gpu_state.txt", c.out), format!("{sbn}"));
                let _ = std::fs::write(format!("{}/eval_state.txt", c.out), format!("{best:.12} {batches_flat} {flat_epochs_done} {since_best} {drops}"));
            }
            if epoch_rule && epoch_batches > 0 {
                let flat_epochs = batches_flat / epoch_batches;
                if flat_epochs >= 4 {
                    let msg = format!(
                        "EARLY STOP (LAWS C15) at superbatch {sbn}: {flat_epochs} epochs ({batches_flat} batches) without val gain >= {:e}; best {best:.6}",
                        c.min_delta
                    );
                    println!("{msg}");
                    let _ = std::fs::write(format!("{}/EARLY_STOP.txt", c.out), &msg);
                    stop_after_sb = true;
                } else if flat_epochs > flat_epochs_done {
                    flat_epochs_done = flat_epochs;
                    println!("[epoch rule] {flat_epochs}/4 flat epochs (val {pick_mse:.6}, best {best:.6})");
                }
            }
            if c.plateau > 0 && since_best >= c.plateau {
                if drops >= c.max_drops {
                    let msg = format!("EARLY STOP at superbatch {sbn}: best val mse {best:.6}; {drops} lr drops did not help.");
                    println!("{msg}");
                    let _ = std::fs::write(format!("{}/EARLY_STOP.txt", c.out), &msg);
                    stop_after_sb = true;
                } else {
                    drops += 1;
                    since_best = 0;
                    let s = f32::from_bits(lr_scale.load(std::sync::atomic::Ordering::Relaxed)) * c.lr_factor;
                    lr_scale.store(s.to_bits(), std::sync::atomic::Ordering::Relaxed);
                }
            }
            if c.plateau == 0 && c.patience > 0 && since_best >= c.patience {
                let msg = format!("EARLY STOP at superbatch {sbn}: best val mse {best:.6} stalled {since_best} ckpts.");
                println!("{msg}");
                let _ = std::fs::write(format!("{}/EARLY_STOP.txt", c.out), &msg);
                stop_after_sb = true;
            }
            if stop_after_sb {
                break;
            }
        }
        step.step();
    }
    drop(receiver);
    let _ = dataloader.join();
    if stop_after_sb {
        return Ok(());
    }
    if !step.finished() {
        return Err("dataloader ended before all scheduled batches completed".into());
    }
    Ok(())
}

fn rewrite_val_rows(rows: &mut [Rec], threads: usize, rw: Option<crate::targets::Rw>, teacher: Option<&Nnue>, teacher_weight: f32) {
    if rw.is_none() && (teacher.is_none() || teacher_weight <= 0.0) {
        return;
    }
    let part = (rows.len() / threads.max(1)).max(1);
    std::thread::scope(|s| {
        for ch in rows.chunks_mut(part) {
            s.spawn(move || {
                for r in ch {
                    let ty = if r.cp.abs() < crate::targets::MATE - crate::targets::MATE_BOUND_PLIES && teacher_weight > 0.0 {
                        teacher.map(|tn| tn.forward_with_dis(&mapper::board_of(r, 0), 0.0).0)
                    } else {
                        None
                    };
                    *r = val_target_row(*r, rw, ty, teacher_weight);
                }
            });
        }
    });
}

fn train_with<G: Gpu, S: bullet_trainer::optimiser::OptimiserState<G>>(
    mut opt: Optimiser<G, S>,
    c: GpuCfg,
    base: Tnn5Net,
    mapper: ModelInputsMapper<Rec>,
    sf_reg: Option<crate::gpusf::SfReg<G>>,
    teacher: Option<Arc<Nnue>>,
) -> Result<(), String> {
    std::fs::create_dir_all(&c.out).map_err(|e| e.to_string())?;
    let ckpt = format!("{}/bullet_ckpt", c.out);
    let mut start_sb = 1;
    if c.resume {
        if let Ok(t) = std::fs::read_to_string(format!("{}/gpu_state.txt", c.out)) {
            start_sb = t.trim().parse::<usize>().map_err(|e| e.to_string())? + 1;
            opt.load_from_checkpoint(&ckpt).map_err(|e| format!("{e:?}"))?;
            println!("[resume] superbatch {start_sb} (weights + optimiser state)");
        }
    }
    let mut valf = Tdat::open(&c.val)?;
    let mut val = trainer::load_val(&mut valf, c.val_rows)?;
    rewrite_val_rows(&mut val, c.threads, c.result_weight, teacher.as_deref(), c.teacher_weight);
    if let Some(rw) = c.result_weight {
        println!("[result-weight] {rw:?} by NNUE bucket (val MSE measured on run target)");
    }
    if teacher.is_some() && c.teacher_weight > 0.0 {
        println!("[distill-val] blended val/probe targets with teacher (weight {:.3}) so LAWS C15 tracks distillation target", c.teacher_weight);
    }
    let sb = c.eval_every.max(1);
    let total_sb = (c.steps + sb - 1) / sb;
    let steps = TrainingSteps { batch_size: c.bs, batches_per_superbatch: sb, start_superbatch: start_sb, end_superbatch: total_sb };
    let (lr, lr_min, warmup, total) = (c.lr, c.lr_min, c.warmup, total_sb * sb);
    let lr_scale = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits()));
    let sc = lr_scale.clone();
    let schedule = TrainingSchedule {
        steps,
        log_rate: 100,
        lr_schedule: Box::new(move |s| lr_at(s.total_batches(), total, lr, lr_min, warmup) * f32::from_bits(sc.load(std::sync::atomic::Ordering::Relaxed))),
        track_grad_norms: false,
    };
    let ram = if c.ram { Some(Arc::new(Tdat::open_ram(&c.data)?)) } else { None };
    let reader = if c.d4_all {
        TdatReader::new(c.data.clone(), c.seed, ram, true)
    } else if c.d4 && c.holdout.is_none() {
        TdatReader::new_perm(c.data.clone(), c.seed, ram)
    } else {
        TdatReader::new(c.data.clone(), c.seed, ram, false)
    };
    let loader = ReadMapLoader::new(reader, mapper, c.threads.min(255) as u8);
    let (out, threads, ema_d, guard, holdout) = (c.out.clone(), c.threads, c.ema, c.guard, c.holdout);
    let (patience, min_delta) = (c.patience, c.min_delta);
    let (plateau, lr_factor, max_drops) = (c.plateau, c.lr_factor, c.max_drops);
    let keep_all = c.keep_all;
    let (val_stem, val_rows) = (c.val.clone(), c.val_rows);
    let mut since_best = 0usize;
    let mut drops = 0usize;
    let epoch_rule = c.epoch_rule;
    let d4_mult = if c.d4_all { mapper::MODES } else { 1 };
    let epoch_batches = if epoch_rule { (Tdat::open(&c.data)?.rows * d4_mult).div_ceil(c.bs).max(1) } else { 0 };
    if epoch_rule {
        println!(
            "[epoch rule] LAWS C15/D5: 1 epoch = {epoch_batches} batches of {} ({} aug rows); STOP after 4 epochs without gain >= {:e}",
            c.bs,
            epoch_batches * c.bs,
            c.min_delta
        );
    }
    let mut batches_flat = 0usize;
    let mut flat_epochs_done = 0usize;
    let mut best = f64::MAX;
    let mut last: Option<String> = None;
    let mut ema_net: Option<Tnn5Net> = None;
    if c.resume {
        if let Ok(b) = std::fs::read(format!("{out}/best.tnn")) {
            if let Ok(bn) = Tnn5Net::from_bytes(&b) {
                best = tnn5_train::evaluate(&bn, &val, threads).mse;
                ema_net = Some(bn);
                println!("[resume] preserved best.tnn baseline val mse {best:.6}");
            }
        }
        if let Ok(es) = std::fs::read_to_string(format!("{out}/eval_state.txt")) {
            let mut it = es.split_whitespace();
            if let Some(bv) = it.next().and_then(|s| s.parse::<f64>().ok()) {
                best = best.min(bv);
            }
            batches_flat = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            flat_epochs_done = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            since_best = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            drops = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        }
    }
    let mut probe = {
        let mut t = Tdat::open(&c.data)?;
        trainer::load_val(&mut t, c.val_rows.min(16384))?
    };
    rewrite_val_rows(&mut probe, threads, c.result_weight, teacher.as_deref(), c.teacher_weight);
    let init_mse = tnn5_train::evaluate(&base, &val, threads).mse;
    println!("[init] TNN5 {} val mse {init_mse:.6}", base.arch.name());
    train(&mut opt, schedule, loader, |_, _, _| {}, move |o, step| {
        let cpu = o.cpu_weights().expect("sync weights");
        let net = match &sf_reg {
            Some(r) => extract(&crate::gpusf::averaged_weights(r, &cpu).expect("sfadamw averaged weights"), &base),
            None => extract(&cpu, &base),
        };
        drop(cpu);
        let sbn = step.total_batches() / sb;
        let v = tnn5_train::evaluate(&net, &val, threads);
        let mut line = format!("[val superbatch {sbn}] live mse {:.6} proven {:.6} other {:.6}", v.mse, v.mse_proven, v.mse_other);
        let trs = tnn5_train::evaluate(&net, &probe, threads);
        let tr = trs.mse;
        line += &format!(" | train-proven {:.6} (n={})", trs.mse_proven, trs.n_proven);
        let t_probe = std::time::Instant::now();
        let modes = tnn5_train::d4_modes(&net, &val, threads, 8192);
        let (dlo, dhi) = (modes.iter().cloned().fold(f64::MAX, f64::min), modes.iter().cloned().fold(0.0, f64::max));
        line += &format!(" | train-probe {:.6} gap {:+.6} | d4 val {:.6}..{:.6} spread {:.1}%", tr, v.mse - tr, dlo, dhi, 100.0 * (dhi - dlo) / dlo.max(1e-12));
        if let Some(k) = holdout {
            let rest: f64 = (0..8).filter(|&m| m != k).map(|m| modes[m]).sum::<f64>() / 7.0;
            line += &format!(" | HELD-OUT mode {k} {:.6} vs trained {:.6}", modes[k], rest);
        }
        line += &format!(" | probes {:.1} s", t_probe.elapsed().as_secs_f64());
        let (mut pick, mut pick_mse) = (net.clone(), v.mse);
        if ema_d > 0.0 {
            match ema_net.as_mut() {
                Some(e) => e.blend_from(&net, ema_d),
                None => ema_net = Some(net.clone()),
            }
            let ev = tnn5_train::evaluate(ema_net.as_ref().unwrap(), &val, threads);
            line += &format!(" | ema {:.6}", ev.mse);
            if ev.mse <= pick_mse {
                pick = ema_net.as_ref().unwrap().clone();
                pick_mse = ev.mse;
            }
        }
        let ckpt_name = format!("ckpt_{}.tnn", step.total_batches());
        let bytes = pick.to_bytes();
        let path = format!("{out}/{ckpt_name}");
        std::fs::write(&path, &bytes).expect("save net");
        crate::prov::record(&out, &ckpt_name, &bytes, pick_mse, &val_stem, val_rows, sbn);
        if !keep_all {
            if let Some(prev) = last.replace(path.clone()) {
                if std::path::Path::new(&prev).file_name() != Some(std::ffi::OsStr::new("best.tnn")) {
                    let _ = std::fs::remove_file(prev);
                }
            }
        }
        let improved = pick_mse + min_delta < best;
        if pick_mse < best {
            let gain = if best < f64::MAX { format!(" ({:+.6})", pick_mse - best) } else { String::new() };
            best = pick_mse;
            let bp = format!("{out}/best.tnn");
            std::fs::write(&bp, &bytes).expect("save best");
            crate::prov::record(&out, "best.tnn", &bytes, pick_mse, &val_stem, val_rows, sbn);
            println!("{line} | NEW BEST {:.6}{gain} -> {bp}", best);
        } else {
            println!("{line} | no beat (best {:.6})", best);
        }
        if improved {
            since_best = 0;
            batches_flat = 0;
            flat_epochs_done = 0;
        } else {
            since_best += 1;
            batches_flat += sb;
        }
        if guard > 0.0 && v.mse > init_mse * guard as f64 {
            eprintln!("ABORT: val mse {:.6} > guard ({guard}x init {init_mse:.6})", v.mse);
            std::process::exit(2);
        }
        if epoch_rule && epoch_batches > 0 {
            let flat_epochs = batches_flat / epoch_batches;
            if flat_epochs >= 4 {
                let msg = format!(
                    "EARLY STOP (LAWS C15) at superbatch {sbn}: {flat_epochs} epochs ({batches_flat} batches) without val gain >= {min_delta:e}; best {best:.6}"
                );
                println!("{msg}");
                let _ = std::fs::write(format!("{out}/EARLY_STOP.txt"), &msg);
                std::process::exit(0);
            }
            if flat_epochs > flat_epochs_done {
                flat_epochs_done = flat_epochs;
                println!("[epoch rule] {flat_epochs}/4 flat epochs (val {pick_mse:.6}, best {best:.6})");
            }
        }
        let _ = std::fs::create_dir_all(&ckpt);
        if o.write_to_checkpoint(&ckpt).is_ok() {
            let _ = std::fs::write(format!("{out}/gpu_state.txt"), format!("{sbn}"));
            let _ = std::fs::write(format!("{out}/eval_state.txt"), format!("{best:.12} {batches_flat} {flat_epochs_done} {since_best} {drops}"));
        }
        if plateau > 0 && since_best >= plateau {
            if drops >= max_drops {
                let msg = format!("EARLY STOP at superbatch {sbn}: best val mse {best:.6}; {drops} lr drops did not help.");
                println!("{msg}");
                let _ = std::fs::write(format!("{out}/EARLY_STOP.txt"), &msg);
                std::process::exit(0);
            }
            drops += 1;
            since_best = 0;
            let s = f32::from_bits(lr_scale.load(std::sync::atomic::Ordering::Relaxed)) * lr_factor;
            lr_scale.store(s.to_bits(), std::sync::atomic::Ordering::Relaxed);
        }
        if plateau == 0 && patience > 0 && since_best >= patience {
            let msg = format!("EARLY STOP at superbatch {sbn}: best val mse {best:.6} stalled {since_best} ckpts.");
            println!("{msg}");
            let _ = std::fs::write(format!("{out}/EARLY_STOP.txt"), &msg);
            std::process::exit(0);
        }
    })
    .map_err(|_| "bullet training failed".to_string())?;
    Ok(())
}
