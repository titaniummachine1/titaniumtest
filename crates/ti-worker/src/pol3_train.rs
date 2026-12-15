//! Policy3 trainer (exp/lazy-tuple-amortized): passive LazyBuf3 reader — per-move
//! logits from frozen BorderD4 embedding rows (src/dst) + pat3 orientation +
//! cheap/flip/dist features. Items/targets reuse pol2 loaders (pv0 from gate games;
//! .tdat has no best-move field). Phase 2 QAT: i8 fake-quant (STE) on all vector
//! weights. Export TPOL9 (wd/ws/winter pre-scaled into i16-row domain for engine).
//!   ti train pol3 --games <jsonl,...> --trunk <t5b4p_routea.tnn> --out <dir> [...]
//!   ti train pol3 ... --qat --init-weights <bin>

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

use crate::pol2_train::{PolItem, load_items};

const D: usize = 32;

/// Orientation (0..8 / 0..2) of the white-view 3x3 pattern at `sq`, replicating
/// engine pat3 table construction exactly (first-minimizer tie-break).
pub fn orient_of(white: u64, black: u64, sq: usize) -> u8 {
    let (r, c) = ((sq / 7) as i32, (sq % 7) as i32);
    let dig = |rr: i32, cc: i32| -> usize {
        if !(0..7).contains(&rr) || !(0..7).contains(&cc) {
            return 0;
        }
        let bit = 1u64 << (rr * 7 + cc) as u32;
        if white & bit != 0 {
            1
        } else if black & bit != 0 {
            2
        } else {
            0
        }
    };
    match (r, c) {
        (0, 0) | (0, 6) | (6, 0) | (6, 6) => {
            const SLOTS: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]];
            let dir = match (r, c) {
                (0, 0) => 0,
                (0, 6) => 1,
                (6, 0) => 2,
                _ => 3,
            };
            // ascending-sq neighbour digits -> slot digits via corner_pext_pow3 slot order
            let mut nb: Vec<(i32, i32)> = Vec::new();
            for dr in -1..=1 {
                for dc in -1..=1 {
                    if (0..7).contains(&(r + dr)) && (0..7).contains(&(c + dc)) {
                        nb.push((r + dr, c + dc));
                    }
                }
            }
            let mut d = [0usize; 4];
            for (b, &(rr, cc)) in nb.iter().enumerate() {
                d[SLOTS[dir][b]] = dig(rr, cc);
            }
            let raw = d[0] + d[1] * 3 + d[2] * 9 + d[3] * 27;
            let refl = d[0] + d[2] * 3 + d[1] * 9 + d[3] * 27;
            if refl < raw { 1 } else { 0 }
        }
        (0, _) | (6, _) | (_, 0) | (_, 6) => {
            const SLOTS: [[usize; 6]; 4] = [[0, 1, 2, 3, 4, 5], [3, 4, 5, 0, 1, 2], [0, 3, 1, 4, 2, 5], [3, 0, 4, 1, 5, 2]];
            let dir = if r == 0 {
                0
            } else if r == 6 {
                1
            } else if c == 0 {
                2
            } else {
                3
            };
            let mut nb: Vec<(i32, i32)> = Vec::new();
            for dr in -1..=1 {
                for dc in -1..=1 {
                    if (0..7).contains(&(r + dr)) && (0..7).contains(&(c + dc)) {
                        nb.push((r + dr, c + dc));
                    }
                }
            }
            let mut d = [0usize; 6];
            for (b, &(rr, cc)) in nb.iter().enumerate() {
                d[SLOTS[dir][b]] = dig(rr, cc);
            }
            let raw = d[0] + d[1] * 3 + d[2] * 9 + d[3] * 27 + d[4] * 81 + d[5] * 243;
            let refl = d[2] + d[1] * 3 + d[0] * 9 + d[5] * 27 + d[4] * 81 + d[3] * 243;
            if refl < raw { 1 } else { 0 }
        }
        _ => {
            // interior: digits indexed k=(dr+1)*3+(dc+1); transform search as pat3 build
            let mut digits = [0usize; 9];
            for dr in -1..=1i32 {
                for dc in -1..=1i32 {
                    digits[((dr + 1) * 3 + (dc + 1)) as usize] = dig(r + dr, c + dc);
                }
            }
            let d4 = |idx: usize, x: i32, y: i32| -> (i32, i32) {
                match idx {
                    0 => (x, y),
                    1 => (-y, x),
                    2 => (-x, -y),
                    3 => (y, -x),
                    4 => (-x, y),
                    5 => (x, -y),
                    6 => (y, x),
                    _ => (-y, -x),
                }
            };
            let mut best = usize::MAX;
            let mut best_t = 0u8;
            for t in 0..8 {
                let mut tc = 0usize;
                for dr in -1..=1i32 {
                    for dc in -1..=1i32 {
                        let (nr, nc) = d4(t, dr, dc);
                        let src_k = ((nr + 1) * 3 + (nc + 1)) as usize;
                        let dst_k = ((dr + 1) * 3 + (dc + 1)) as usize;
                        tc += digits[src_k] * 3usize.pow(dst_k as u32);
                    }
                }
                if tc < best {
                    best = tc;
                    best_t = t as u8;
                }
            }
            best_t
        }
    }
}

/// Policy3 v2 bucket count (SN3-aligned reachability buckets, engine sn3_bucket mirror).
pub const POL3_NB: usize = 13;

/// SN3-aligned bucket (mirror engine sn3_bucket; dilate2 = box1(box1(stones)), playable excludes blk).
fn pol3_bucket(occ0: u64, occ1: u64, blk: u64, empties: usize) -> u8 {
    let stones = occ0 | occ1;
    let playable = !blk & ((1u64 << 49) - 1);
    let unreached = (playable & !stones) & !box1(box1(stones));
    let u = usize::from(unreached != 0);
    (match empties {
        38.. => u,
        30..=37 => 2 + u,
        23..=29 => 4 + u,
        17..=22 => 6 + u,
        13..=16 => 8,
        10..=12 => 9,
        7..=9 => 10,
        4..=6 => 11,
        _ => 12,
    }) as u8
}

/// Stamp v2 fields (bucket + static parent-eval of the item board via eval_with_dis s57=0 —
/// the exact inference-time definition) onto every contiguous position group. One eval/position.
fn stamp_v2(items: &mut [PolItem], nn: &titanium::nnue::Nnue) {
    let mut i = 0usize;
    while i < items.len() {
        let b = Board::from_occ(items[i].occ0, items[i].occ1, items[i].blk, items[i].turn);
        let bk = pol3_bucket(items[i].occ0, items[i].occ1, items[i].blk, b.empty().count_ones() as usize);
        let pe = nn.eval_with_dis(&b, 0).0 as f32;
        let mut j = i + 1;
        while j < items.len() && items[j].pos_id == items[i].pos_id {
            j += 1;
        }
        for it in &mut items[i..j] {
            it.bucket = bk;
            it.parent_eval = pe;
        }
        i = j;
    }
}

#[derive(Clone)]
struct Pol3Reader {
    rows: Arc<Vec<PolItem>>,
    seed: u64,
}

impl bullet_trainer::reader::DataReader<PolItem> for Pol3Reader {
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

fn build_graph(qat_s: Option<f32>, lut: Arc<Vec<f32>>) -> (ModelInputsMapper<PolItem>, ModelDefinition) {
    let inputs = ModelInputs::default()
        .add_dense("ed", (D, 1))
        .add_dense("es", (D, 1))
        .add_dense("odoh", (8, 1))
        .add_dense("osoh", (8, 1))
        .add_dense("cheap", (6, 1))
        .add_dense("flipoh", (9, 1))
        .add_dense("distoh", (7, 1))
        .add_dense("jumpf", (1, 1))
        .add_dense("target", (1, 1))
        .add_dense("wt", (1, 1))
        .add_sparse("bucket", (POL3_NB, 1), 1);
    let mapper = ModelInputsMapper::build(
        &inputs,
        move |r: &PolItem, _step, (((((((((ed, es), odoh), osoh), cheap), flipoh), distoh), jf), target), wt), bucket)| {
            let b = Board::from_occ(r.occ0, r.occ1, r.blk, r.turn);
            let mut ids = [0u16; 49];
            titanium::pat3::extract_49_border_d4(b.occ[0], b.occ[1], &mut ids);
            let row = |sq: usize, dst: &mut [f32]| {
                let id = ids[sq] as usize;
                dst.copy_from_slice(&lut[id * D..(id + 1) * D]);
                let _ = box1(0); // keep box1 import honest (unused in mapper v1)
            };
            row(r.to as usize, ed);
            es.fill(0.0);
            if r.from >= 0 {
                row(r.from as usize, es);
            }
            odoh.fill(0.0);
            odoh[orient_of(b.occ[0], b.occ[1], r.to as usize).min(7) as usize] = 1.0;
            osoh.fill(0.0);
            if r.from >= 0 {
                osoh[orient_of(b.occ[0], b.occ[1], r.from as usize).min(7) as usize] = 1.0;
            }
            cheap[0] = r.flips as f32 / 8.0;
            cheap[1] = r.dest_holes as f32 / 8.0;
            cheap[2] = r.from_holes as f32 / 8.0;
            cheap[3] = r.cheb as f32 / 2.0;
            cheap[4] = r.recapture as f32 / 8.0;
            cheap[5] = (r.parent_eval / 400.0).clamp(-1.0, 1.0);
            bucket[0] = r.bucket as i32;
            flipoh.fill(0.0);
            flipoh[r.flips.min(8) as usize] = 1.0;
            distoh.fill(0.0);
            distoh[r.cheb.min(6) as usize] = 1.0;
            jf[0] = if r.is_jump { 1.0 } else { 0.0 };
            target[0] = r.soft;
            wt[0] = r.wt;
        },
    );
    let defn = ModelDefinition::build(&inputs, move |b, (((((((((ed, es), odoh), osoh), cheap), flipoh), distoh), jf), target), wt), bucket)| {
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
        let wdc = qat!(b.new_weights("wdc", (POL3_NB, D), InitSettings::Normal { mean: 0.0, stdev: 0.1 }), s);
        let wdj = qat!(b.new_weights("wdj", (POL3_NB, D), InitSettings::Normal { mean: 0.0, stdev: 0.1 }), s);
        let ws = qat!(b.new_weights("ws", (POL3_NB, D), InitSettings::Normal { mean: 0.0, stdev: 0.1 }), s);
        let wcc = qat!(b.new_weights("wcc", (POL3_NB, 6), InitSettings::Zeroed), s);
        let wjc = qat!(b.new_weights("wjc", (POL3_NB, 6), InitSettings::Zeroed), s);
        let flipb = qat!(b.new_weights("flipb", (1, 9), InitSettings::Zeroed), s);
        let distb = qat!(b.new_weights("distb", (1, 7), InitSettings::Zeroed), s);
        let wo_d = qat!(b.new_weights("wod", (1, 8), InitSettings::Zeroed), s);
        let wo_s = qat!(b.new_weights("wos", (1, 8), InitSettings::Zeroed), s);
        let winter = qat!(b.new_weights("winter", (1, D), InitSettings::Zeroed), s);
        let bc = qat!(b.new_weights("bc", (POL3_NB, 1), InitSettings::Zeroed), s);
        let bj = qat!(b.new_weights("bj", (POL3_NB, 1), InitSettings::Zeroed), s);
        let clone_l = wdc.matmul(ed).select(bucket) + wcc.matmul(cheap).select(bucket) + wo_d.matmul(odoh) + bc.select(bucket);
        let inter = winter.matmul(es * ed);
        let jump_l = ws.matmul(es).select(bucket) + wdj.matmul(ed).select(bucket) + inter + flipb.matmul(flipoh) + distb.matmul(distoh) + wjc.matmul(cheap).select(bucket) + wo_d.matmul(odoh) + wo_s.matmul(osoh) + bj.select(bucket);
        let logit = clone_l * (jf * -1.0 + 1.0) + jump_l * jf;
        let loss = (logit.sigmoid().power_error(target, 2.0) * wt).reduce_sum_batch();
        (Some(loss), vec![("logit".to_string(), logit)])
    });
    (mapper, defn)
}

#[derive(Clone)]
pub struct Pol3W {
    pub wdc: Vec<f32>,
    pub wdj: Vec<f32>,
    pub ws: Vec<f32>,
    pub winter: Vec<f32>,
    pub wcc: Vec<f32>,
    pub wjc: Vec<f32>,
    pub flipb: Vec<f32>,
    pub distb: Vec<f32>,
    pub wo_d: Vec<f32>,
    pub wo_s: Vec<f32>,
    pub bc: Vec<f32>,
    pub bj: Vec<f32>,
}

fn wget(w: &ModelWeights, id: &str) -> Vec<f32> {
    match &w.get(id).values {
        TValue::F32(v) => v.clone(),
        _ => panic!("weight {id} not f32"),
    }
}

fn extract(w: &ModelWeights) -> Pol3W {
    Pol3W {
        wdc: wget(w, "wdc"),
        wdj: wget(w, "wdj"),
        ws: wget(w, "ws"),
        winter: wget(w, "winter"),
        wcc: wget(w, "wcc"),
        wjc: wget(w, "wjc"),
        flipb: wget(w, "flipb"),
        distb: wget(w, "distb"),
        wo_d: wget(w, "wod"),
        wo_s: wget(w, "wos"),
        bc: wget(w, "bc"),
        bj: wget(w, "bj"),
    }
}

fn set_w(w: &mut ModelWeights, id: &str, v: &[f32]) {
    assert!(w.set(id, TValue::F32(v.to_vec())), "weight {id} not in graph");
}

fn load_graph(w: &mut ModelWeights, s: &Pol3W) {
    set_w(w, "wdc", &s.wdc);
    set_w(w, "wdj", &s.wdj);
    set_w(w, "ws", &s.ws);
    set_w(w, "wcc", &s.wcc);
    set_w(w, "wjc", &s.wjc);
    set_w(w, "flipb", &s.flipb);
    set_w(w, "distb", &s.distb);
    set_w(w, "wod", &s.wo_d);
    set_w(w, "wos", &s.wo_s);
    set_w(w, "winter", &s.winter);
    set_w(w, "bc", &s.bc);
    set_w(w, "bj", &s.bj);
}

pub fn dump_w(w: &Pol3W) -> Vec<u8> {
    let mut out = Vec::new();
    for v in [&w.wdc, &w.wdj, &w.ws, &w.winter, &w.wcc, &w.wjc, &w.flipb, &w.distb, &w.wo_d, &w.wo_s, &w.bc, &w.bj] {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for &x in v.iter() {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out
}

pub fn load_w(path: &str) -> Result<Pol3W, String> {
    let d = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut p = 0usize;
    let mut take = |p: &mut usize| -> Result<Vec<f32>, String> {
        let n = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap()) as usize;
        *p += 4;
        let v = d[*p..*p + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        *p += 4 * n;
        Ok(v)
    };
    let (wdc, wdj, ws, winter, wcc, wjc, flipb, distb, wo_d, wo_s, bc, bj) = (take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?, take(&mut p)?);
    Ok(Pol3W { wdc, wdj, ws, winter, wcc, wjc, flipb, distb, wo_d, wo_s, bc, bj })
}

pub fn quant_scale(w: &Pol3W) -> f32 {
    let mx = [&w.wdc, &w.wdj, &w.ws, &w.winter, &w.wcc, &w.wjc, &w.flipb, &w.distb, &w.wo_d, &w.wo_s]
        .iter()
        .flat_map(|v| v.iter().cloned())
        .fold(0f32, f32::max)
        .abs();
    (mx / 127.0).max(1e-6)
}

pub fn logit_cpu(w: &Pol3W, lut: &[f32], r: &PolItem) -> f32 {
    let b = Board::from_occ(r.occ0, r.occ1, r.blk, r.turn);
    let mut ids = [0u16; 49];
    titanium::pat3::extract_49_border_d4(b.occ[0], b.occ[1], &mut ids);
    let ed = &lut[ids[r.to as usize] as usize * D..(ids[r.to as usize] as usize + 1) * D];
    let cheap = [r.flips as f32 / 8.0, r.dest_holes as f32 / 8.0, r.from_holes as f32 / 8.0, r.cheb as f32 / 2.0, r.recapture as f32 / 8.0, (r.parent_eval / 400.0).clamp(-1.0, 1.0)];
    let dot = |a: &[f32], x: &[f32]| a.iter().zip(x).map(|(p, q)| p * q).sum::<f32>();
    let bk = (r.bucket as usize).min(POL3_NB - 1);
    let od = orient_of(b.occ[0], b.occ[1], r.to as usize).min(7) as usize;
    let clone_l = dot(&w.wdc[bk * D..bk * D + D], ed) + dot(&w.wcc[bk * 6..bk * 6 + 6], &cheap) + w.wo_d[od] + w.bc[bk];
    if !r.is_jump {
        return clone_l;
    }
    let es = &lut[ids[r.from as usize] as usize * D..(ids[r.from as usize] as usize + 1) * D];
    let inter: f32 = w.winter.iter().zip(es).zip(ed).map(|((wc, &x), &y)| wc * x * y).sum();
    let os = orient_of(b.occ[0], b.occ[1], r.from as usize).min(7) as usize;
    dot(&w.ws[bk * D..bk * D + D], es) + dot(&w.wdj[bk * D..bk * D + D], ed) + inter + w.flipb[r.flips.min(8) as usize] + w.distb[r.cheb.min(6) as usize] + dot(&w.wjc[bk * 6..bk * 6 + 6], &cheap) + w.wo_d[od] + w.wo_s[os] + w.bj[bk]
}

/// Split metrics: (overall, transition, fallback, clean-best, dirty-best) each (top1%, top3%, mrr).
pub fn ordering_metrics_split(w: &Pol3W, lut: &[f32], items: &[PolItem]) -> [(f64, f64, f64); 5] {
    let sel = |pred: &dyn Fn(&[PolItem]) -> bool| -> (f64, f64, f64) {
        let (mut t1, mut t3, mut rr, mut npos) = (0u64, 0u64, 0f64, 0u64);
        let mut i = 0usize;
        while i < items.len() {
            let mut j = i + 1;
            while j < items.len() && items[j].pos_id == items[i].pos_id {
                j += 1;
            }
            let grp = &items[i..j];
            if pred(grp) {
                if let Some(tpos) = grp.iter().position(|x| x.target) {
                    let tl = logit_cpu(w, lut, &grp[tpos]);
                    let rank = 1 + grp.iter().filter(|x| !x.target && logit_cpu(w, lut, x) > tl).count();
                    if rank == 1 {
                        t1 += 1;
                    }
                    if rank <= 3 {
                        t3 += 1;
                    }
                    rr += 1.0 / rank as f64;
                    npos += 1;
                }
            }
            i = j;
        }
        let n = npos.max(1) as f64;
        (100.0 * t1 as f64 / n, 100.0 * t3 as f64 / n, rr / n)
    };
    [
        sel(&|_| true),
        sel(&|g: &[PolItem]| !g[0].fallback),
        sel(&|g: &[PolItem]| g[0].fallback),
        sel(&|g: &[PolItem]| !g[0].fallback && g.iter().find(|x| x.target).map(|t| !t.dest_dirty).unwrap_or(false)),
        sel(&|g: &[PolItem]| !g[0].fallback && g.iter().find(|x| x.target).map(|t| t.dest_dirty).unwrap_or(false)),
    ]
}

/// Root-Q soft items from `ti train root-q` frames: per position, pi* = softmax((Q-Qmax)/tau).
pub fn load_rootq_items(path: &str, tau: f32, max_pos: usize) -> Result<Vec<PolItem>, String> {
    use std::io::Read as _;
    let mut f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut data = Vec::new();
    f.read_to_end(&mut data).map_err(|e| e.to_string())?;
    let mut items = Vec::new();
    let mut p = 0usize;
    let mut pos_id = 0u32;
    while p + 4 <= data.len() {
        let len = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        let body = &data[p + 4..p + 4 + len];
        p += 4 + len;
        if body.len() < 36 {
            continue;
        }
        let u64at = |o: usize| u64::from_le_bytes(body[o..o + 8].try_into().unwrap());
        let (p0, p1, c0, c1) = (u64at(0), u64at(8), u64at(16), u64at(24));
        let (pt, ct) = (body[32], body[33]);
        let n = u16::from_le_bytes(body[34..36].try_into().unwrap()) as usize;
        let fallback = p0 == c0 && p1 == c1 && pt == ct;
        let _parent = Board::from_occ(p0, p1, 0, pt);
        let child = Board::from_occ(c0, c1, 0, ct);
        let changed = (c0 ^ p0) | (c1 ^ p1);
        let dirty = box1(changed);
        let mut qlist: Vec<(u16, i32)> = Vec::new();
        for i in 0..n {
            let o = 36 + i * 4;
            if o + 4 > body.len() {
                break;
            }
            let mv = u16::from_le_bytes(body[o..o + 2].try_into().unwrap());
            let q = i16::from_le_bytes(body[o + 2..o + 4].try_into().unwrap()) as i32;
            if mv != 0xFFF {
                qlist.push((mv, q));
            }
        }
        if qlist.is_empty() {
            continue;
        }
        let qmax = qlist.iter().map(|&(_, q)| q).max().unwrap();
        let weights: Vec<f64> = qlist.iter().map(|&(_, q)| ((q - qmax) as f32 / tau).exp() as f64).collect();
        let z: f64 = weights.iter().sum();
        if !(z > 0.0) {
            continue;
        }
        let empty = child.empty();
        let opp = child.occ[(ct ^ 1) as usize];
        for (i, &(mv, _q)) in qlist.iter().enumerate() {
            let (from, to, is_clone, _pass) = crate::data::unpack12(mv);
            if to >= 49 {
                continue;
            }
            let flips = (box1(1u64 << to) & opp).count_ones() as u8;
            let from_holes = if is_clone || from < 0 { 0 } else { (box1(1u64 << from.max(0) as u8) & empty).count_ones() as u8 };
            let (fr, fc) = if from >= 0 { ((from / 7) as i32, (from % 7) as i32) } else { (0, 0) };
            let (tr, tc) = ((to / 7) as i32, (to % 7) as i32);
            let cheb = if from >= 0 { (fr - tr).abs().max(fc - tc).abs() as u8 } else { 1 };
            items.push(PolItem {
                pos_id,
                occ0: c0,
                occ1: c1,
                blk: 0,
                turn: ct,
                from: if is_clone { -1 } else { from },
                to,
                is_jump: !is_clone,
                flips,
                from_holes,
                dest_holes: (box1(1u64 << to) & empty).count_ones() as u8,
                cheb,
                recapture: flips,
                target: weights[i] == weights.iter().cloned().fold(0f64, f64::max),
                fallback,
                dest_dirty: (dirty >> to) & 1 == 1,
                soft: (weights[i] / z) as f32,
                wt: 1.0,
                bucket: 0,
                parent_eval: 0.0,
            });
        }
        pos_id += 1;
        if pos_id as usize >= max_pos {
            break;
        }
    }
    Ok(items)
}

/// Hard-label items from reconverted `.tdat` + `.chains`: position = row, parent = previous
/// row in chain (dirty exact), target = row.best_mv. Unset-best rows skipped.
pub fn load_tdat_items(stem: &str, max_pos: usize) -> Result<Vec<PolItem>, String> {
    let tdat_path = if stem.ends_with(".tdat") { stem.to_string() } else { format!("{stem}.tdat") };
    let chains_path = format!("{}.chains", stem.trim_end_matches(".tdat"));
    let mut f = std::fs::File::open(&tdat_path).map_err(|e| format!("{tdat_path}: {e}"))?;
    let total = (f.metadata().map_err(|e| e.to_string())?.len() / 48) as usize;
    let mut rows: Vec<(u64, u64, u8, u16)> = Vec::with_capacity(total.min(max_pos + 1));
    {
        use std::io::Read as _;
        let mut buf = vec![0u8; 48 * 65536];
        let mut left = total;
        while left > 0 {
            let n = left.min(65536);
            f.read_exact(&mut buf[..n * 48]).map_err(|e| e.to_string())?;
            for c in buf[..n * 48].chunks_exact(48) {
                let moves24 = u32::from_le_bytes([c[45], c[46], c[47], 0]);
                rows.push((
                    u64::from_le_bytes(c[0..8].try_into().unwrap()),
                    u64::from_le_bytes(c[8..16].try_into().unwrap()),
                    c[40],
                    (moves24 & 0xFFF) as u16,
                ));
            }
            left -= n;
            if rows.len() > max_pos + 65536 {
                break;
            }
        }
    }
    let chains = if std::path::Path::new(&chains_path).exists() {
        crate::gamedata::read_chains(&chains_path)?.1
    } else {
        vec![]
    };
    let sqname = |sq: u8| -> String {
        let c = (b'a' + sq % 7) as char;
        let r = (b'1' + sq / 7) as char;
        format!("{c}{r}")
    };
    let mut items = Vec::new();
    let mut pos_id = 0u32;
    let mut emit = |idx: usize, parent_idx: Option<usize>, pos_id: u32, items: &mut Vec<PolItem>| {
        let (o0, o1, stm, best) = rows[idx];
        if best == 0 {
            return;
        }
        let b = Board::from_occ(o0, o1, 0, stm);
        let pv0 = if best == 0xFFF {
            "pass".to_string()
        } else {
            let (from, to, is_clone, _) = crate::data::unpack12(best);
            if is_clone {
                // any adjacent friendly source (items_for matches clone by dest)
                let src = (box1(1u64 << to) & b.occ[stm as usize]).trailing_zeros() as u8;
                format!("{}{}", sqname(src), sqname(to))
            } else {
                format!("{}{}", sqname(from as u8), sqname(to))
            }
        };
        let parent = parent_idx.map(|pi| {
            let (po0, po1, pst) = (rows[pi].0, rows[pi].1, rows[pi].2);
            Board::from_occ(po0, po1, 0, pst)
        });
        crate::pol2_train::items_for_parent(&b, parent.as_ref(), &pv0, pos_id, items);
    };
    if chains.is_empty() {
        for i in 0..rows.len().min(max_pos) {
            emit(i, None, pos_id, &mut items);
            pos_id += 1;
        }
    } else {
        'outer: for ch in &chains {
            let start = ch.start as usize;
            for k in 0..ch.len as usize {
                let idx = start + k;
                if idx >= rows.len() {
                    break 'outer;
                }
                emit(idx, if k > 0 { Some(idx - 1) } else { None }, pos_id, &mut items);
                pos_id += 1;
                if pos_id as usize >= max_pos {
                    break 'outer;
                }
            }
        }
    }
    if items.is_empty() {
        return Err("no tdat items (best_mv unset on all sampled rows?)".into());
    }
    Ok(items)
}

pub fn ordering_metrics(w: &Pol3W, lut: &[f32], items: &[PolItem]) -> (f64, f64, f64) {
    let (mut t1, mut t3, mut rr, mut npos) = (0u64, 0u64, 0f64, 0u64);
    let mut i = 0usize;
    while i < items.len() {
        let mut j = i + 1;
        while j < items.len() && items[j].pos_id == items[i].pos_id {
            j += 1;
        }
        let grp = &items[i..j];
        if let Some(tpos) = grp.iter().position(|x| x.target) {
            let tl = logit_cpu(w, lut, &grp[tpos]);
            let rank = 1 + grp.iter().filter(|x| !x.target && logit_cpu(w, lut, x) > tl).count();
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

/// TPOL9 export: wd/ws scaled by inv_grid (f32-lut -> i16-row domain), winter by inv_grid^2,
/// all other vectors dequantized-from-QAT values as-is.
pub fn export_tpol9(w: &Pol3W, inv_grid: f32) -> Vec<u8> {
    let s = quant_scale(w);
    let dq = |x: f32| ((x / s).round().clamp(-127.0, 127.0)) * s;
    let mut out = Vec::new();
    out.extend_from_slice(b"TPOL9");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(POL3_NB as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 3]);
    for v in [&w.wdc, &w.wdj, &w.ws] {
        for &x in v.iter() {
            out.extend_from_slice(&(dq(x) * inv_grid).to_le_bytes());
        }
    }
    for &x in &w.winter {
        out.extend_from_slice(&(dq(x) * inv_grid * inv_grid).to_le_bytes());
    }
    for v in [&w.wcc, &w.wjc, &w.flipb, &w.distb, &w.wo_d, &w.wo_s, &w.bc, &w.bj] {
        for &x in v.iter() {
            out.extend_from_slice(&dq(x).to_le_bytes());
        }
    }
    out
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let games_s = f("--games").unwrap_or_default();
    let trunk_path = f("--trunk").ok_or("--trunk <t5b4p_routea.tnn> required")?;
    let out = f("--out").ok_or("--out <dir> required")?;
    let experiment = f("--experiment");
    let qat_mode = args.iter().any(|a| a == "--qat");
    let max_pos = crate::flag_u64(args, "--max-pos").unwrap_or(200_000) as usize;
    let bs = crate::flag_u64(args, "--bs").unwrap_or(4096) as usize;
    let lr0 = crate::flag_f64(args, "--lr").unwrap_or(2e-3) as f32;
    let seed = crate::flag_u64(args, "--seed").unwrap_or(7);
    let max_epochs = crate::flag_u64(args, "--max-epochs").unwrap_or(if qat_mode { 3 } else { 40 }) as usize;
    if experiment.is_none() && max_pos < 1_000_000 {
        return Err(format!("standard pol3 needs --max-pos >= 1000000 (got {max_pos}); pass --experiment NAME for smoke runs"));
    }
    if experiment.is_some() && !out.contains("experiments/") && !out.contains("experiments\\") {
        return Err(format!("--experiment output must be under an experiments/ folder (got {out})"));
    }
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let trunk_bytes = std::fs::read(&trunk_path).map_err(|e| format!("{trunk_path}: {e}"))?;
    let trunk = crate::tnn5_train::Tnn5Net::from_bytes(&trunk_bytes)?;
    if trunk.arch != crate::tnn5_train::Tnn5Arch::T5B4P {
        return Err(format!("--trunk must be T5B4P (got {})", trunk.arch.name()));
    }
    // sh_grid replication (engine build rule) for export scaling
    let pick = |v: &[f32], lo: u8, hi: u8| -> u8 {
        let m = v.iter().cloned().fold(0f32, f32::max).abs();
        let mut best = lo;
        for sh in lo..=hi {
            if (m * (1u32 << sh) as f32).round() <= 32766.0 {
                best = sh;
            }
        }
        best
    };
    let sh_dw = pick(&trunk.dw, 10, 14);
    let ml = trunk.lut.iter().cloned().fold(0f32, f32::max).abs();
    let mut sh_grid = 6u8;
    for sg in 6..=10u8 {
        let sy = sg as i32 + sh_dw as i32 - 15;
        if (8.0 * ml * (1u32 << sg) as f32).round() <= 32000.0 && (4..=9).contains(&sy) {
            sh_grid = sg;
        }
    }
    let inv_grid = 1.0 / (1u32 << sh_grid) as f32;
    let lut = Arc::new(trunk.lut.clone());
    let nn = titanium::nnue::Nnue::load(&trunk_path).map_err(|e| format!("load trunk net {trunk_path}: {e}"))?;
    let paths: Vec<String> = games_s.split(',').map(|s| s.trim().to_string()).collect();
    let mut all_games = if paths.iter().any(|p| !p.is_empty()) { load_items(&paths, max_pos)? } else { Vec::new() };
    stamp_v2(&mut all_games, &nn);
    let tau = crate::flag_f64(args, "--tau").unwrap_or(30.0) as f32;
    // --rootq accepts a comma-separated list of frame files (shards); pos_id is
    // offset per file so position groups stay contiguous for stamp/split.
    let mut rootq_items: Vec<PolItem> = Vec::new();
    if let Some(p) = f("--rootq") {
        for (fi, path) in p.split(',').filter(|s| !s.is_empty()).enumerate() {
            let mut items = load_rootq_items(path, tau, max_pos)?;
            let off = (fi as u32).wrapping_mul(10_000_000);
            for it in &mut items {
                it.pos_id = it.pos_id.wrapping_add(off);
            }
            rootq_items.extend(items);
        }
    }
    stamp_v2(&mut rootq_items, &nn);
    let mut tdat_items: Vec<PolItem> = match f("--tdat") {
        Some(stem) => load_tdat_items(&stem, max_pos)?,
        None => Vec::new(),
    };
    stamp_v2(&mut tdat_items, &nn);
    // Stage-B blend: hard pool (games+tdat) split by pos%10; root-q train copies duplicated
    // to hit --rootq-mix effective share (default 0.3) so soft pi* is not diluted ~23:1.
    let rootq_mix = crate::flag_f64(args, "--rootq-mix").unwrap_or(0.3);
    let (mut hard_train, mut hard_val): (Vec<PolItem>, Vec<PolItem>) = (Vec::new(), Vec::new());
    for (src, dst) in [(&all_games, 0), (&tdat_items, 1)] {
        let _ = dst;
        let mut i = 0usize;
        while i < src.len() {
            let mut j = i + 1;
            while j < src.len() && src[j].pos_id == src[i].pos_id {
                j += 1;
            }
            if (src[i].pos_id % 10) == 0 {
                hard_val.extend_from_slice(&src[i..j]);
            } else {
                hard_train.extend_from_slice(&src[i..j]);
            }
            i = j;
        }
    }
    let (mut rq_train, mut rq_val): (Vec<PolItem>, Vec<PolItem>) = (Vec::new(), Vec::new());
    {
        let mut i = 0usize;
        while i < rootq_items.len() {
            let mut j = i + 1;
            while j < rootq_items.len() && rootq_items[j].pos_id == rootq_items[i].pos_id {
                j += 1;
            }
            if (rootq_items[i].pos_id % 10) == 0 {
                rq_val.extend_from_slice(&rootq_items[i..j]);
            } else {
                rq_train.extend_from_slice(&rootq_items[i..j]);
            }
            i = j;
        }
    }
    let repeat: usize = if !rq_train.is_empty() && !hard_train.is_empty() && rootq_mix > 0.0 && rootq_mix < 1.0 {
        let target = rootq_mix / (1.0 - rootq_mix) * hard_train.len() as f64 / rq_train.len().max(1) as f64;
        (target.ceil() as usize).clamp(1, 50)
    } else {
        1
    };
    eprintln!("[pol3] blend: hard train {} val {}, rootq train {} (x{} dup) val {}, mix={rootq_mix} tau={tau}", hard_train.len(), hard_val.len(), rq_train.len(), repeat, rq_val.len());
    let all: Vec<PolItem> = {
        let mut v: Vec<PolItem> = hard_train.clone();
        for copy in 0..repeat {
            for it in &rq_train {
                let mut c = *it;
                c.pos_id = c.pos_id.wrapping_add((copy as u32).wrapping_mul(10_000_000));
                v.push(c);
            }
        }
        v
    };
    let _ = &all_games;
    let _ = &tdat_items;
    let n_all = all.len();
    let train_rows: Vec<PolItem> = all;
    let mut val_rows: Vec<PolItem> = hard_val;
    val_rows.extend(rq_val);
    // LAWS D18/D2378: FULL 8x D4 wave per epoch for orientation-sensitive heads.
    // Expand train items to all 8 orientations once (reader shuffles per pass);
    // val stays canonical/unexpanded. Move squares map via mapper::MAPS; clone
    // sentinel from=-1 and scalar features (flips/holes/cheb) are invariant.
    let expand_d4 = |rows: &[PolItem]| -> Vec<PolItem> {
        let mut out = Vec::with_capacity(rows.len() * 8);
        for r in rows {
            for mode in 0..8 {
                let map = &crate::mapper::MAPS[mode];
                out.push(PolItem {
                    occ0: crate::geom::transform_bb(r.occ0, mode),
                    occ1: crate::geom::transform_bb(r.occ1, mode),
                    blk: crate::geom::transform_bb(r.blk, mode),
                    from: if r.from >= 0 { map[r.from as usize] as i16 } else { -1 },
                    to: map[r.to as usize],
                    ..*r
                });
            }
        }
        out
    };
    let train_rows = expand_d4(&train_rows);
    let n_train = train_rows.len();
    println!("[pol3] {} items (train {} after 8x D4 wave, val {}) sh_grid={} qat={} experiment={:?}", n_all, n_train, val_rows.len(), sh_grid, qat_mode, experiment);
    let init_w: Option<Pol3W> = if qat_mode {
        Some(load_w(&f("--init-weights").ok_or("--qat needs --init-weights <bin>")?)?)
    } else {
        None
    };
    let qat_s: Option<f32> = init_w.as_ref().map(|w| quant_scale(w));
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let (mapper, defn) = build_graph(qat_s, lut.clone());
    let mut weights = ModelWeights::new(&defn, seed);
    if let Some(w0) = &init_w {
        load_graph(&mut weights, w0);
    }
    let lr = if qat_mode { lr0 * 0.3 } else { lr0 };
    let muon_lr0 = crate::flag_f64(args, "--muon-lr").unwrap_or(2e-3) as f32;
    let muon_lr = if qat_mode { muon_lr0 * 0.3 } else { muon_lr0 };
    // D5/D2378 routing: emb (8x49, the one true 2D matrix) -> SF-Muon; all 1-row vectors
    // (wd/ws/winter/cheap/flip/dist/orient/biases) -> SF-AdamW (1D params per LAWS D5;
    // Muon size-matching also cannot register three size-32 tensors). Fresh Optimiser per
    // invocation = SF counter k=0 and zero momentum at the Stage B boundary (z=x=init).
    let reg = crate::gpusf::SfReg::<_>::default();
    let params = crate::gpumuon::MuonSfParams {
        sf: crate::gpusf::SfParams { reg: reg.clone(), ..Default::default() },
        shapes: vec![
            crate::gpumuon::MuonShape { name: "emb".into(), size: 8 * 49, rows: 8, cols: 49, buckets: 1 },
            crate::gpumuon::MuonShape { name: "wdc".into(), size: POL3_NB * D, rows: 1, cols: D, buckets: POL3_NB },
            crate::gpumuon::MuonShape { name: "wdj".into(), size: POL3_NB * D, rows: 1, cols: D, buckets: POL3_NB },
            crate::gpumuon::MuonShape { name: "ws".into(), size: POL3_NB * D, rows: 1, cols: D, buckets: POL3_NB },
            crate::gpumuon::MuonShape { name: "wcc".into(), size: POL3_NB * 6, rows: 1, cols: 6, buckets: POL3_NB },
            crate::gpumuon::MuonShape { name: "wjc".into(), size: POL3_NB * 6, rows: 1, cols: 6, buckets: POL3_NB },
        ],
        muon_lr,
        lr0: lr,
        mom: 0.95,
    };
    let mut opt = Optimiser::<_, crate::gpumuon::MuonSfAdamW<_>>::new(defn, weights, device, params).map_err(|e| format!("{e:?}"))?;
    let reader = Pol3Reader { rows: Arc::new(train_rows), seed: if qat_mode { seed ^ 0x51ab } else { seed } };
    // NOTE: Pol3Reader defined below via PolReader alias pattern — see struct Pol3Reader impl above.
    let loader = ReadMapLoader::new(reader, mapper, 4);
    let epochs_per = ((n_train + bs - 1) / bs).max(1);
    let total_steps = epochs_per * max_epochs;
    let schedule = TrainingSchedule {
        steps: TrainingSteps { batch_size: bs, batches_per_superbatch: epochs_per, start_superbatch: 1, end_superbatch: max_epochs },
        log_rate: 10000,
        lr_schedule: Box::new(move |s| crate::gpu::lr_at(s.total_batches(), total_steps, lr, lr * 0.02, 100)),
        track_grad_norms: false,
    };
    let (val_cb, out_cb, lut_cb) = (val_rows.clone(), format!("{out}/best_weights.bin"), lut.clone());
    let mut best = f64::MAX;
    let mut flat = 0usize;
    let reg_cb = reg.clone();
    train(&mut opt, schedule, loader, |_, _, _| {}, move |o, step| {
        let cpu = o.cpu_weights().expect("sync weights");
        let avg = crate::gpusf::averaged_weights(&reg_cb, &cpu).expect("sf averaged");
        let w = extract(&avg);
        let (t1, t3, mrr) = ordering_metrics(&w, &lut_cb, &val_cb);
        let score = -(t1 + mrr * 10.0);
        let tag = if qat_mode { "pol3-qat" } else { "pol3" };
        println!("[{tag}] sb {} val top1 {t1:.2}% top3 {t3:.2}% mrr {mrr:.4}", step.superbatch());
        if qat_mode {
            let sp = ordering_metrics_split(&w, &lut_cb, &val_cb);
            println!(
                "[{tag}] split trans top1 {:.2}% | fallback top1 {:.2}% | clean-best top1 {:.2}% | dirty-best top1 {:.2}%",
                sp[1].0, sp[2].0, sp[3].0, sp[4].0
            );
        }
        if score < best {
            best = score;
            flat = 0;
            let _ = std::fs::write(&out_cb, dump_w(&w));
        } else {
            flat += 1;
            if flat >= 4 {
                eprintln!("[{tag}] EARLY STOP at sb {}: 4 epochs without ordering gain; best {best:.3}", step.superbatch());
                std::process::exit(0);
            }
        }
    })
    .map_err(|e| format!("{e:?}"))?;
    let bestw = load_w(&format!("{out}/best_weights.bin"))?;
    let (t1, t3, mrr) = ordering_metrics(&bestw, &lut, &val_rows);
    println!("[pol3] done val top1 {t1:.2}% top3 {t3:.2}% mrr {mrr:.4} ({} items)", val_rows.len());
    let sp = ordering_metrics_split(&bestw, &lut, &val_rows);
    println!(
        "[pol3] split: transition top1 {:.2}% top3 {:.2}% | fallback top1 {:.2}% top3 {:.2}% | clean-best top1 {:.2}% | dirty-best top1 {:.2}%",
        sp[1].0, sp[1].1, sp[2].0, sp[2].1, sp[3].0, sp[4].0
    );
    if qat_mode {
        let tpol = export_tpol9(&bestw, inv_grid);
        let p = format!("{out}/policy3.tpol9");
        std::fs::write(&p, &tpol).map_err(|e| e.to_string())?;
        println!("[pol3] wrote {p} ({} B) sha256 {}", tpol.len(), crate::hash::file_label(&p));
        let prov = format!("arch TPOL9 items {} train {} val {}\nval top1 {t1:.3} top3 {t3:.3} mrr {mrr:.5}\nsh_grid {sh_grid} inv_grid {inv_grid}\nexperiment {}\n", n_all, n_train, val_rows.len(), experiment.as_deref().unwrap_or("none"));
        std::fs::write(format!("{p}.prov"), prov).map_err(|e| e.to_string())?;
    }
    Ok(())
}
