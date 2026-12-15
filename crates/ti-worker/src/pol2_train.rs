//! Factorized Policy v2 trainer (spec SS8c v1, D2366): per-move items from gate-game
//! positions, target = pv0 best move (final-depth iteration), BCE loss with positive
//! weighting. Logits: clone = wc.E[dst] + cheap_c; jump = ws.E[src] + wd.E[dst] +
//! E[src].E[dst] + flipbias[flips] + distbias[cheb] + cheap_j. Phase 2 QAT: i8
//! fake-quant (STE) on all dense weights (weight-only quantization; activations are
//! signed embedding values, engine dequantizes to f32 dots — v1 has no nonneg
//! activation layer for the u8 kernel). Export TPOL8 for engine `Policy2`.
//!   ti train policy2 --games <sprt.log.games.jsonl,...> --out <dir> [--max-pos N]
//!                    [--bs B] [--lr F] [--muon-lr F] [--seed S] [--max-epochs E]
//!   ti train policy2 --games ... --out <dir> --qat --init-weights <bin>

use std::sync::Arc;

use bullet_compiler::tensor::TValue;
use bullet_gpu::runtime::{Device, Gpu};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights},
    optimiser::Optimiser,
    reader::ReadMapLoader,
    run::{DefaultDevice, TrainingSchedule, TrainingSteps, train},
};
use titanium::board::{Board, box1};

pub const POL2_D: usize = 8;
pub const POL2_CHEAP: usize = 5;

#[derive(Clone, Copy)]
pub struct PolItem {
    pub pos_id: u32,
    pub occ0: u64,
    pub occ1: u64,
    pub blk: u64,
    pub turn: u8,
    pub from: i16, // -1 for canonical clone (dest-only)
    pub to: u8,
    pub is_jump: bool,
    pub flips: u8,
    pub from_holes: u8,
    pub dest_holes: u8,
    pub cheb: u8,
    pub recapture: u8, // opp stones that would flip back on dest after our move (cheap proxy: opp neighbours of dest)
    pub target: bool,
    /// true when this item's position had no parent transition (root/full-refresh semantics)
    pub fallback: bool,
    /// true when target dest lies inside dirty = box1(parent XOR child) (false for fallback rows' dests is meaningless; fallback=true set instead)
    pub dest_dirty: bool,
    /// Soft target probability (root-q pi* or hard 1/0); mapper BCE uses this in pol3.
    pub soft: f32,
    /// Per-item loss weight (hard: 8 for target movers / 1 else; root-q soft: 1).
    pub wt: f32,
    /// Policy3 v2: SN3-aligned phase bucket (0..12); stamped post-load by pol3 (0 = unset).
    pub bucket: u8,
    /// Policy3 v2: static eval (cp, item-board POV via eval_with_dis s57=0) of the item board.
    pub parent_eval: f32,
}

fn sq_xy(sq: u8) -> (i32, i32) {
    ((sq / 7) as i32, (sq % 7) as i32)
}

/// Build deduped move items for one position. Clones collapse to one item per dest
/// (from=-1); jumps keep (from,to). Target matches pv0 token ("e2d4" uai-style).
pub fn items_for(b: &Board, pv0: &str, pos_id: u32, out: &mut Vec<PolItem>) {
    items_for_parent(b, None, pv0, pos_id, out)
}

/// Same with parent board for dirty/dest_dirty derivation (parent None => fallback row).
pub fn items_for_parent(b: &Board, parent: Option<&Board>, pv0: &str, pos_id: u32, out: &mut Vec<PolItem>) {
    let dirty: u64 = match parent {
        Some(p) => box1((b.occ[0] ^ p.occ[0]) | (b.occ[1] ^ p.occ[1]) | (b.blockers ^ p.blockers)),
        None => u64::MAX,
    };
    let fallback = parent.is_none();
    let empty = b.empty();
    let me = b.occ[b.turn as usize];
    let opp = b.occ[(b.turn ^ 1) as usize];
    let (tgt_from, tgt_to) = parse_uai_sq(pv0);
    let mut seen_clone: [bool; 49] = [false; 49];
    let ms = b.legal_moves();
    for m in ms.iter() {
        if m.is_pass() {
            continue;
        }
        let (from, to) = (m.from, m.to);
        let is_clone = m.is_clone();
        if is_clone && seen_clone[to as usize] {
            continue;
        }
        if is_clone {
            seen_clone[to as usize] = true;
        }
        let flips = (box1(1u64 << to) & opp).count_ones() as u8;
        let dest_holes = (box1(1u64 << to) & empty).count_ones() as u8;
        let from_holes = if is_clone { 0 } else { (box1(1u64 << from) & empty).count_ones() as u8 };
        let (fr, fc) = sq_xy(from);
        let (tr, tc) = sq_xy(to);
        let cheb = (fr - tr).abs().max(fc - tc).abs() as u8;
        let target = if is_clone {
            // pv0 clone from a specific source: dest match suffices (canonical item)
            to == tgt_to
        } else {
            from as i16 == tgt_from && to == tgt_to
        };
        out.push(PolItem {
            pos_id,
            occ0: b.occ[0],
            occ1: b.occ[1],
            blk: b.blockers,
            turn: b.turn,
            from: if is_clone { -1 } else { from as i16 },
            to,
            is_jump: !is_clone,
            flips,
            from_holes,
            dest_holes,
            cheb,
            recapture: flips,
            target,
            fallback,
            dest_dirty: (dirty >> to) & 1 == 1,
            soft: if target { 1.0 } else { 0.0 },
            wt: if target { 8.0 } else { 1.0 },
            bucket: 0,
            parent_eval: 0.0,
        });
        let _ = me;
    }
}

fn parse_uai_sq(tok: &str) -> (i16, u8) {
    let b = tok.as_bytes();
    if b.len() < 4 {
        return (-1, 0);
    }
    let sq = |c: u8, r: u8| -> u8 { (r - b'1') * 7 + (c - b'a') };
    (sq(b[0], b[1]) as i16, sq(b[2], b[3]))
}

/// Load items from gate games.jsonl files (candidate moves only; target = pv0 first token).
pub fn load_items(paths: &[String], max_pos: usize) -> Result<Vec<PolItem>, String> {
    let mut items = Vec::new();
    let mut pos_id = 0u32;
    for p in paths {
        let text = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let Ok(g) = crate::games::parse_game(line) else { continue };
            let Ok(boards) = crate::games::replay(&g) else { continue };
            for (i, r) in g.moves.iter().enumerate() {
                if r.mover != "candidate" || pos_id as usize >= max_pos {
                    continue;
                }
                let pv0 = r.iters.last().and_then(|it| it.pv0.split_whitespace().next().map(|s| s.to_string()));
                let pv0 = match pv0 {
                    Some(x) if !x.is_empty() => x,
                    _ => continue,
                };
                if i >= boards.len() {
                    continue;
                }
                let before_len = items.len();
                items_for_parent(&boards[i], if i > 0 { Some(&boards[i - 1]) } else { None }, &pv0, pos_id, &mut items);
                if items.len() > before_len && items[before_len..].iter().any(|it| it.target) {
                    pos_id += 1;
                } else {
                    items.truncate(before_len);
                }
            }
        }
        if pos_id as usize >= max_pos {
            break;
        }
    }
    if items.is_empty() {
        return Err("no policy items (check games paths / pv0 presence)".into());
    }
    Ok(items)
}

#[derive(Clone)]
struct PolReader {
    rows: Arc<Vec<PolItem>>,
    seed: u64,
}

impl bullet_trainer::reader::DataReader<PolItem> for PolReader {
    fn read_chunks<F: FnMut(&[PolItem]) -> bool>(&self, skip_count: usize, mut f: F) {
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
            let mut buf: Vec<PolItem> = Vec::with_capacity(8192);
            for chunk in idx.chunks(8192) {
                buf.clear();
                buf.extend(chunk.iter().map(|&i| self.rows[i]));
                if f(&buf) {
                    return;
                }
            }
        }
    }
}

fn build_graph(qat_s: Option<f32>) -> (ModelInputsMapper<PolItem>, ModelDefinition) {
    let inputs = ModelInputs::default()
        .add_dense("srcoh", (49, 1))
        .add_dense("dstoh", (49, 1))
        .add_dense("cheap", (POL2_CHEAP, 1))
        .add_dense("flipoh", (9, 1))
        .add_dense("distoh", (7, 1))
        .add_dense("jumpf", (1, 1))
        .add_dense("target", (1, 1))
        .add_dense("wt", (1, 1));
    let mapper = ModelInputsMapper::build(
        &inputs,
        move |r: &PolItem, _step, (((((((src, dst), cheap), flipoh), distoh), jf), target), wt)| {
            src.fill(0.0);
            dst.fill(0.0);
            if r.from >= 0 {
                src[r.from as usize] = 1.0;
            }
            dst[r.to as usize] = 1.0;
            cheap[0] = r.flips as f32 / 8.0;
            cheap[1] = r.dest_holes as f32 / 8.0;
            cheap[2] = r.from_holes as f32 / 8.0;
            cheap[3] = r.cheb as f32 / 2.0;
            cheap[4] = r.recapture as f32 / 8.0;
            flipoh.fill(0.0);
            flipoh[r.flips.min(8) as usize] = 1.0;
            distoh.fill(0.0);
            distoh[r.cheb.min(6) as usize] = 1.0;
            jf[0] = if r.is_jump { 1.0 } else { 0.0 };
            target[0] = if r.target { 1.0 } else { 0.0 };
            wt[0] = if r.target { 8.0 } else { 1.0 };
        },
    );
    let defn = ModelDefinition::build(&inputs, move |b, (((((((src, dst), cheap), flipoh), distoh), jf), target), wt)| {
        macro_rules! qat {
            ($w:expr, $s:expr) => {
                if qat_s.is_some() {
                    $w.clip_pass_through_grad(-127.0 * $s, 127.0 * $s).faux_quantise(1.0 / $s, true)
                } else {
                    $w
                }
            };
        }
        let s = qat_s.unwrap_or(1.0);
        let emb = qat!(b.new_weights("emb", (POL2_D, 49), InitSettings::Normal { mean: 0.0, stdev: 0.1 }), s);
        let wc = qat!(b.new_weights("wc", (1, POL2_D), InitSettings::Normal { mean: 0.0, stdev: 0.1 }), s);
        let ws = qat!(b.new_weights("ws", (1, POL2_D), InitSettings::Normal { mean: 0.0, stdev: 0.1 }), s);
        let wd = qat!(b.new_weights("wd", (1, POL2_D), InitSettings::Normal { mean: 0.0, stdev: 0.1 }), s);
        let wcc = qat!(b.new_weights("wcc", (1, POL2_CHEAP), InitSettings::Zeroed), s);
        let wjc = qat!(b.new_weights("wjc", (1, POL2_CHEAP), InitSettings::Zeroed), s);
        let flipb = qat!(b.new_weights("flipb", (1, 9), InitSettings::Zeroed), s);
        let distb = qat!(b.new_weights("distb", (1, 7), InitSettings::Zeroed), s);
        let bc = qat!(b.new_weights("bc", (1, 1), InitSettings::Zeroed), s);
        let bj = qat!(b.new_weights("bj", (1, 1), InitSettings::Zeroed), s);
        let es = emb.matmul(src);
        let ed = emb.matmul(dst);
        let clone_l = wc.matmul(ed) + wcc.matmul(cheap) + bc;
        let inter = (es * ed).reduce_sum_batch();
        let jump_l = ws.matmul(es) + wd.matmul(ed) + inter + flipb.matmul(flipoh) + distb.matmul(distoh) + wjc.matmul(cheap) + bj;
        let logit = clone_l * (jf * -1.0 + 1.0) + jump_l * jf;
        let loss = (logit.sigmoid().power_error(target, 2.0) * wt).reduce_sum_batch();
        (Some(loss), vec![("logit".to_string(), logit)])
    });
    (mapper, defn)
}

#[derive(Clone)]
pub struct PolW {
    pub emb: Vec<f32>,    // col-major (8 x 49): emb[sq*8+d]
    pub wc: Vec<f32>,
    pub ws: Vec<f32>,
    pub wd: Vec<f32>,
    pub wcc: Vec<f32>,
    pub wjc: Vec<f32>,
    pub flipb: Vec<f32>,
    pub distb: Vec<f32>,
    pub bc: f32,
    pub bj: f32,
}

fn wget(w: &ModelWeights, id: &str) -> Vec<f32> {
    match &w.get(id).values {
        TValue::F32(v) => v.clone(),
        _ => panic!("weight {id} not f32"),
    }
}

fn extract(w: &ModelWeights) -> PolW {
    PolW {
        emb: wget(w, "emb"),
        wc: wget(w, "wc"),
        ws: wget(w, "ws"),
        wd: wget(w, "wd"),
        wcc: wget(w, "wcc"),
        wjc: wget(w, "wjc"),
        flipb: wget(w, "flipb"),
        distb: wget(w, "distb"),
        bc: wget(w, "bc")[0],
        bj: wget(w, "bj")[0],
    }
}

fn set_w(w: &mut ModelWeights, id: &str, v: &[f32]) {
    assert!(w.set(id, TValue::F32(v.to_vec())), "weight {id} not in graph");
}

fn load_graph(w: &mut ModelWeights, s: &PolW) {
    set_w(w, "emb", &s.emb);
    set_w(w, "wc", &s.wc);
    set_w(w, "ws", &s.ws);
    set_w(w, "wd", &s.wd);
    set_w(w, "wcc", &s.wcc);
    set_w(w, "wjc", &s.wjc);
    set_w(w, "flipb", &s.flipb);
    set_w(w, "distb", &s.distb);
    set_w(w, "bc", &[s.bc]);
    set_w(w, "bj", &[s.bj]);
}

pub fn dump_w(w: &PolW) -> Vec<u8> {
    let mut out = Vec::new();
    for v in [&w.emb, &w.wc, &w.ws, &w.wd, &w.wcc, &w.wjc, &w.flipb, &w.distb] {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for &x in v.iter() {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out.extend_from_slice(&w.bc.to_le_bytes());
    out.extend_from_slice(&w.bj.to_le_bytes());
    out
}

pub fn load_w(path: &str) -> Result<PolW, String> {
    let d = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut p = 0usize;
    let mut take = |p: &mut usize| -> Result<Vec<f32>, String> {
        let n = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap()) as usize;
        *p += 4;
        let v = d[*p..*p + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        *p += 4 * n;
        Ok(v)
    };
    let (emb, wc, ws, wd, wcc, wjc, flipb, distb) = (take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?);
    let bc = f32::from_le_bytes(d[p..p + 4].try_into().unwrap());
    let bj = f32::from_le_bytes(d[p + 4..p + 8].try_into().unwrap());
    Ok(PolW { emb, wc, ws, wd, wcc, wjc, flipb, distb, bc, bj })
}

pub fn logit(w: &PolW, r: &PolItem) -> f32 {
    let ed: Vec<f32> = (0..POL2_D).map(|d| w.emb[r.to as usize * POL2_D + d]).collect();
    let cheap = [r.flips as f32 / 8.0, r.dest_holes as f32 / 8.0, r.from_holes as f32 / 8.0, r.cheb as f32 / 2.0, r.recapture as f32 / 8.0];
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let clone_l = dot(&w.wc, &ed) + dot(&w.wcc, &cheap) + w.bc;
    if !r.is_jump {
        return clone_l;
    }
    let es: Vec<f32> = (0..POL2_D).map(|d| w.emb[r.from as usize * POL2_D + d]).collect();
    let inter: f32 = es.iter().zip(&ed).map(|(x, y)| x * y).sum();
    dot(&w.ws, &es) + dot(&w.wd, &ed) + inter + w.flipb[r.flips.min(8) as usize] + w.distb[r.cheb.min(6) as usize] + dot(&w.wjc, &cheap) + w.bj
}

/// (top1%, top3%, MRR) over positions in items (grouped by pos_id, consecutive).
pub fn ordering_metrics(w: &PolW, items: &[PolItem]) -> (f64, f64, f64) {
    let (mut t1, mut t3, mut rr, mut npos) = (0u64, 0u64, 0f64, 0u64);
    let mut i = 0usize;
    while i < items.len() {
        let mut j = i + 1;
        while j < items.len() && items[j].pos_id == items[i].pos_id {
            j += 1;
        }
        let grp = &items[i..j];
        if let Some(tpos) = grp.iter().position(|x| x.target) {
            let tl = logit(w, &grp[tpos]);
            let rank = 1 + grp.iter().filter(|x| !x.target && logit(w, x) > tl).count();
            if rank == 1 {
                t1 += 1;
            }
            if rank <= 3 {
                t3 += 1;
            }
            rr += 1.0 / rank as f64;
            npos += 1;
        }
        i = j;
    }
    let n = npos.max(1) as f64;
    (100.0 * t1 as f64 / n, 100.0 * t3 as f64 / n, rr / n)
}

fn quant_scale(w: &PolW) -> f32 {
    let mx = [&w.emb, &w.wc, &w.ws, &w.wd, &w.wcc, &w.wjc, &w.flipb, &w.distb]
        .iter()
        .flat_map(|v| v.iter().cloned())
        .fold(0f32, f32::max)
        .abs();
    (mx / 127.0).max(1e-6)
}

/// TPOL8 export: magic, u32 D, u32 CHEAP, f32 s_e, i8 emb[49*8] sq-major (dequant step s_e),
/// f32 wc/ws/wd[8], wcc/wjc[5], flipb[9], distb[7], bc, bj (vectors stored dequantized f32
/// from the QAT masters: q=round(w/s) exported implicitly via s_e + f32 vectors are the
/// *quantized-dequantized* values so engine parity is exact by construction).
pub fn export_tpol8(w: &PolW) -> Vec<u8> {
    let s = quant_scale(w);
    let q = |x: f32| ((x / s).round().clamp(-127.0, 127.0) as i8) as u8;
    let dq = |x: f32| (q(x) as i8 as f32) * s;
    let mut out = Vec::new();
    out.extend_from_slice(b"TPOL8");
    // header padded to 16 bytes for alignment with other formats
    out.extend_from_slice(&(POL2_D as u32).to_le_bytes());
    out.extend_from_slice(&(POL2_CHEAP as u32).to_le_bytes());
    out.extend_from_slice(&s.to_le_bytes());
    out.push(0);
    out.push(0);
    out.push(0);
    for &x in &w.emb {
        out.push(q(x));
    }
    for v in [&w.wc, &w.ws, &w.wd, &w.wcc, &w.wjc, &w.flipb, &w.distb] {
        for &x in v.iter() {
            out.extend_from_slice(&dq(x).to_le_bytes());
        }
    }
    out.extend_from_slice(&dq(w.bc).to_le_bytes());
    out.extend_from_slice(&dq(w.bj).to_le_bytes());
    out
}

fn muon_shapes() -> Vec<crate::gpumuon::MuonShape> {
    vec![crate::gpumuon::MuonShape { name: "emb".into(), size: 49 * POL2_D, rows: POL2_D, cols: 49, buckets: 1 }]
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let games_s = f("--games").ok_or("--games <jsonl,jsonl> required")?;
    let out = f("--out").ok_or("--out <dir> required")?;
    let experiment = f("--experiment");
    let qat_mode = args.iter().any(|a| a == "--qat");
    let max_pos = crate::flag_u64(args, "--max-pos").unwrap_or(200_000) as usize;
    let bs = crate::flag_u64(args, "--bs").unwrap_or(4096) as usize;
    let lr0 = crate::flag_f64(args, "--lr").unwrap_or(2e-3) as f32;
    let muon_lr0 = crate::flag_f64(args, "--muon-lr").unwrap_or(2e-3) as f32;
    let seed = crate::flag_u64(args, "--seed").unwrap_or(7);
    let max_epochs = crate::flag_u64(args, "--max-epochs").unwrap_or(if qat_mode { 3 } else { 40 }) as usize;
    // LAWS A13: subsets only as experiments (output stamped EXPERIMENT, never a result).
    if experiment.is_none() && max_pos < 1_000_000 {
        return Err(format!("standard policy2 needs --max-pos >= 1000000 (got {max_pos}); pass --experiment NAME for smoke runs"));
    }
    if experiment.is_some() && !out.contains("experiments/") && !out.contains("experiments\\") {
        return Err(format!("--experiment output must be under an experiments/ folder (got {out})"));
    }
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let paths: Vec<String> = games_s.split(',').map(|s| s.trim().to_string()).collect();
    let all = load_items(&paths, max_pos)?;
    let (mut train_rows, mut val_rows) = (Vec::new(), Vec::new());
    let mut i = 0usize;
    while i < all.len() {
        let mut j = i + 1;
        while j < all.len() && all[j].pos_id == all[i].pos_id {
            j += 1;
        }
        // every 10th position -> val (whole position groups stay together)
        if (all[i].pos_id % 10) == 0 {
            val_rows.extend_from_slice(&all[i..j]);
        } else {
            train_rows.extend_from_slice(&all[i..j]);
        }
        i = j;
    }
    let n_train = train_rows.len();
    println!("[pol2] {} items (train {} val {}) qat={} experiment={:?}", all.len(), n_train, val_rows.len(), qat_mode, experiment);
    let init_w: Option<PolW> = if qat_mode {
        Some(load_w(&f("--init-weights").ok_or("--qat needs --init-weights <bin>")?)?)
    } else {
        None
    };
    let qat_s: Option<f32> = init_w.as_ref().map(|w| quant_scale(w));
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let (mapper, defn) = build_graph(qat_s);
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
    let reader = PolReader { rows: Arc::new(train_rows), seed: if qat_mode { seed ^ 0x51ab } else { seed } };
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
    let mut best = f64::MAX;
    let mut flat = 0usize;
    let reg_cb = reg.clone();
    train(&mut opt, schedule, loader, |_, _, _| {}, move |o, step| {
        let cpu = o.cpu_weights().expect("sync weights");
        let avg = crate::gpusf::averaged_weights(&reg_cb, &cpu).expect("sf averaged");
        let w = extract(&avg);
        let (t1, t3, mrr) = ordering_metrics(&w, &val_cb);
        let score = -(t1 + mrr * 10.0); // maximize top1 + MRR; C15-style stop on this
        let tag = if qat_mode { "pol2-qat" } else { "pol2" };
        println!("[{tag}] sb {} val top1 {t1:.2}% top3 {t3:.2}% mrr {mrr:.4}", step.superbatch());
        if score < best {
            best = score;
            flat = 0;
            let _ = std::fs::write(&out_cb, dump_w(&w));
        } else {
            flat += 1;
            if flat >= 4 {
                eprintln!("[{tag}] EARLY STOP at sb {}: 4 epochs without ordering gain; best score {best:.3}", step.superbatch());
                std::process::exit(0);
            }
        }
    })
    .map_err(|e| format!("{e:?}"))?;
    let bestw = load_w(&format!("{out}/best_weights.bin"))?;
    let (t1, t3, mrr) = ordering_metrics(&bestw, &val_rows);
    println!("[pol2] done val top1 {t1:.2}% top3 {t3:.2}% mrr {mrr:.4} ({} items)", val_rows.len());
    if qat_mode {
        let tpol = export_tpol8(&bestw);
        let p = format!("{out}/policy2.tpol8");
        std::fs::write(&p, &tpol).map_err(|e| e.to_string())?;
        let s = quant_scale(&bestw);
        println!("[pol2] wrote {p} ({} B) sha256 {} s={s}", tpol.len(), crate::hash::file_label(&p));
        let prov = format!("arch TPOL8 items {} train {} val_items {}\nval top1 {t1:.3} top3 {t3:.3} mrr {mrr:.5}\nscale {s}\nexperiment {}\n", all.len(), n_train, val_rows.len(), experiment.as_deref().unwrap_or("none"));
        std::fs::write(format!("{p}.prov"), prov).map_err(|e| e.to_string())?;
    }
    Ok(())
}
