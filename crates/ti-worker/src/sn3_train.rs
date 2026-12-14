//! SN3 trainer (exp/lazy-tuple-amortized, D2373-D2376): SmallNet-Hybrid over the
//! frozen t5b4p BorderD4 LUT. Inputs are host-computed two-stream accumulators
//! (clean / dirty-child / dirty-diff, full 32ch, offset-64 encoded) + 9 globals;
//! 13 reachability buckets; 4-output head (mu, d_hi, d_lo, dis). Phase 2 QAT:
//! clip+faux-quant i8 weights, u8 pair activations (bullet STE). Export = SN3 file
//! for engine `SmallNet3`. Targets: cp_child from the frontier dump (engine-loaded
//! quantized t5b4p at dump time).
//!   ti train sn3 --pairs <frontier.bin> --trunk <t5b4p_routea.tnn> --out <dir> [...]
//!   ti train sn3 ... --qat --init-weights <phase1.bin>

use std::io::{BufReader, Read, Seek, SeekFrom};
use std::sync::Arc;
use flate2::read::GzDecoder;

use bullet_compiler::tensor::TValue;
use bullet_gpu::runtime::{Device, Gpu};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights},
    optimiser::Optimiser,
    reader::ReadMapLoader,
    run::{DefaultDevice, TrainingSchedule, TrainingSteps, train},
};
use titanium::board::{Board, box1};

pub const SN3_NB: usize = 13;
pub const SN3_H: usize = 20;
const REC: usize = 72;

#[derive(Clone, Copy)]
pub struct Sn3Item {
    pub p0: u64,
    pub p1: u64,
    pub pblk: u64,
    pub pturn: u8,
    pub c0: u64,
    pub c1: u64,
    pub cblk: u64,
    pub cturn: u8,
    pub cp: f32,
    pub fallback: bool,
}

fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |a, &x| a.max(x.abs()))
}

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("{tmp}: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{path}: {e}"))
}

/// Uncompressed byte length of a file (for `.gz`, reads trailing ISIZE header; caller checks EOF at read).
fn part_uncompressed_len(p: &str, is_gz: bool) -> Result<usize, String> {
    if !is_gz {
        return Ok(std::fs::metadata(p).map_err(|e| format!("{p}: {e}"))?.len() as usize);
    }
    let mut f = std::fs::File::open(p).map_err(|e| format!("{p}: {e}"))?;
    let gz_len = f.metadata().map_err(|e| format!("{p}: {e}"))?.len();
    if gz_len < 18 {
        return Err(format!("{p}: truncated gzip ({gz_len} B)"));
    }
    f.seek(SeekFrom::End(-4)).map_err(|e| format!("{p}: {e}"))?;
    let mut b = [0u8; 4];
    f.read_exact(&mut b).map_err(|e| format!("{p}: {e}"))?;
    Ok(u32::from_le_bytes(b) as usize)
}

/// Stream one or comma-separated frontier part files (`REC = 72` B aligned, `.bin` or `.bin.gz`) with global stride.
pub fn load_items(path: &str, max_n: usize, fallback_every: usize) -> Result<Vec<Sn3Item>, String> {
    let paths: Vec<&str> = path.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    if paths.is_empty() {
        return Err("--pairs path empty".into());
    }
    let mut part_recs: Vec<(&str, usize, bool)> = Vec::with_capacity(paths.len());
    let mut total = 0usize;
    for p in paths {
        let is_gz = p.ends_with(".gz");
        let len = part_uncompressed_len(p, is_gz)?;
        if len % REC != 0 {
            return Err(format!("{p}: length {len} not a multiple of {REC}"));
        }
        let n = len / REC;
        total += n;
        part_recs.push((p, n, is_gz));
    }
    let stride = (total / max_n.max(1)).max(1);
    let base_n = if total == 0 { 0 } else { (total - 1) / stride + 1 };
    let cap = if fallback_every > 1 {
        base_n + base_n / (fallback_every - 1) + 2
    } else if fallback_every == 1 {
        base_n * 2
    } else {
        base_n
    };
    let mut out = Vec::with_capacity(cap);
    let u = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let mut global_idx = 0usize;
    let mut next_pick = 0usize;
    let mut rec = [0u8; REC];
    for (p, n, is_gz) in part_recs {
        let f = std::fs::File::open(p).map_err(|e| format!("{p}: {e}"))?;
        let br = BufReader::with_capacity(4 << 20, f);
        let mut r: Box<dyn Read> = if is_gz { Box::new(GzDecoder::new(br)) } else { Box::new(br) };
        for _ in 0..n {
            r.read_exact(&mut rec).map_err(|e| format!("{p}: {e}"))?;
            if global_idx == next_pick {
                let it = Sn3Item {
                    p0: u(&rec, 0),
                    p1: u(&rec, 8),
                    pblk: u(&rec, 16),
                    pturn: rec[24],
                    c0: u(&rec, 32),
                    c1: u(&rec, 40),
                    cblk: u(&rec, 48),
                    cturn: rec[56],
                    cp: i32::from_le_bytes(rec[60..64].try_into().unwrap()) as f32,
                    fallback: false,
                };
                out.push(it);
                if fallback_every > 0 && (out.len() % fallback_every) == 0 {
                    out.push(Sn3Item { fallback: true, ..it });
                }
                next_pick += stride;
            }
            global_idx += 1;
        }
        let mut extra = [0u8; 1];
        if r.read(&mut extra).map_err(|e| format!("{p}: {e}"))? != 0 {
            return Err(format!("{p}: trailing bytes after expected {n} records (file >= 4GiB?)"));
        }
    }
    Ok(out)
}

/// Engine-identical lut quantization (tnn5.rs build: sh_dw pick + sh_grid loop).
fn lut_i16_of(net: &crate::tnn5_train::Tnn5Net) -> Vec<i16> {
    let pick = |v: &[f32], lo: u8, hi: u8| -> u8 {
        let m = max_abs(v);
        let mut best = lo;
        for sh in lo..=hi {
            if (m * (1u32 << sh) as f32).round() <= 32766.0 {
                best = sh;
            }
        }
        best
    };
    let sh_dw = pick(&net.dw, 10, 14);
    let ml = max_abs(&net.lut);
    let mut sh_grid = 6u8;
    for sg in 6..=10u8 {
        let sy = sg as i32 + sh_dw as i32 - 15;
        if (8.0 * ml * (1u32 << sg) as f32).round() <= 32000.0 && (4..=9).contains(&sy) {
            sh_grid = sg;
        }
    }
    let scale = (1u32 << sh_grid) as f32;
    net.lut.iter().map(|&x| (x * scale).round().clamp(-32766.0, 32766.0) as i16).collect()
}

fn dirty_of(it: &Sn3Item) -> u64 {
    if it.fallback {
        return (1u64 << 49) - 1;
    }
    let changed = (it.c0 ^ it.p0) | (it.c1 ^ it.p1) | (it.cblk ^ it.pblk);
    box1(changed)
}

/// Two-stream accumulators (i32 exact) + globals9 + bucket13, mirroring engine SN3 input math.
pub fn streams(it: &Sn3Item, lut: &[i16]) -> ([i32; 32], [i32; 32], [i32; 32], [f32; 9], usize) {
    let child = Board::from_occ(it.c0, it.c1, it.cblk, it.cturn);
    let (cocc, pocc) = ([it.c0, it.c1], [it.p0, it.p1]);
    let stm = it.cturn as usize;
    let mut ids_c = [0u16; 49];
    let mut ids_p = [0u16; 49];
    titanium::pat3::extract_49_border_d4(cocc[stm], cocc[stm ^ 1], &mut ids_c);
    titanium::pat3::extract_49_border_d4(pocc[stm], pocc[stm ^ 1], &mut ids_p);
    let dirty = dirty_of(it);
    let (mut clean, mut dchild, mut ddiff) = ([0i32; 32], [0i32; 32], [0i32; 32]);
    for sq in 0..49 {
        let crow = &lut[ids_c[sq] as usize * 32..(ids_c[sq] as usize + 1) * 32];
        let prow = &lut[ids_p[sq] as usize * 32..(ids_p[sq] as usize + 1) * 32];
        if (dirty >> sq) & 1 == 0 {
            for c in 0..32 {
                clean[c] += prow[c] as i32;
            }
        } else {
            for c in 0..32 {
                dchild[c] += crow[c] as i32;
                ddiff[c] += crow[c] as i32 - prow[c] as i32;
            }
        }
    }
    if it.fallback {
        clean = [0; 32];
        ddiff = [0; 32];
    }
    // globals9 (mirror engine sn3_globals9)
    let (_, _, gi) = crate::globals30::global_features_int30(&child);
    let div = crate::globals30::GLOBAL_DIV3;
    let empty = child.empty();
    let own = cocc[stm];
    let (mut g2c, mut g3c, mut g2j, mut g3j) = (0f32, 0f32, 0f32, 0f32);
    {
        use titanium::board::{RING1, RING2};
        let mut e = empty;
        while e != 0 {
            let sq = e.trailing_zeros() as usize;
            e &= e - 1;
            let n1 = (RING1[sq] & own).count_ones();
            if n1 >= 2 {
                g2c += 1.0;
            }
            if n1 >= 3 {
                g3c += 1.0;
            }
            let n2 = (RING2[sq] & own).count_ones();
            if n2 >= 2 {
                g2j += 1.0;
            }
            if n2 >= 3 {
                g3j += 1.0;
            }
        }
    }
    let g = [
        gi[0] as f32 / div[0] as f32,
        gi[1] as f32 / div[1] as f32,
        gi[2] as f32 / div[2] as f32,
        gi[4] as f32 / div[4] as f32,
        dirty.count_ones() as f32 / 49.0,
        g2c / 49.0,
        g3c / 49.0,
        g2j / 49.0,
        g3j / 49.0,
    ];
    // bucket13 (mirror engine sn3_bucket; dilate2 = box1(box1(stones)), playable excludes blk)
    let stones = it.c0 | it.c1;
    let playable = !it.cblk & ((1u64 << 49) - 1);
    let unreached = (playable & !stones) & !box1(box1(stones));
    let empties = child.empty().count_ones() as usize;
    let u = usize::from(unreached != 0);
    let bk = match empties {
        38.. => u,
        30..=37 => 2 + u,
        23..=29 => 4 + u,
        17..=22 => 6 + u,
        13..=16 => 8,
        10..=12 => 9,
        7..=9 => 10,
        4..=6 => 11,
        _ => 12,
    };
    (clean, dchild, ddiff, g, bk)
}

/// Offset-64 encode one accumulator (engine-identical rounding).
fn enc(acc: &[i32; 32], k: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (((acc[i] + (1i32 << (k - 1))) >> k) + 64).clamp(0, 127) as u8;
    }
    out
}

/// Calibrate shift k: smallest k with p99.9(|acc|>>k) <= 63 across streams incl fallback rows.
pub fn calibrate_k(items: &[Sn3Item], lut: &[i16], sample: usize) -> u32 {
    let mut vals: Vec<i32> = Vec::new();
    for it in items.iter().step_by((items.len() / sample.max(1)).max(1)) {
        let (a, b, c, _, _) = streams(it, lut);
        vals.extend(a.iter().chain(b.iter()).chain(c.iter()).map(|x| x.abs()));
    }
    vals.sort_unstable();
    let p999 = vals[((vals.len() as f64 * 0.999) as usize).min(vals.len() - 1)] as u32;
    let mut k = 0u32;
    while (p999 >> k) > 63 {
        k += 1;
    }
    k.max(1)
}

#[derive(Clone)]
struct Sn3Reader {
    rows: Arc<Vec<Sn3Item>>,
    seed: u64,
}

impl bullet_trainer::reader::DataReader<Sn3Item> for Sn3Reader {
    fn read_chunks<F: FnMut(&[Sn3Item]) -> bool>(&self, skip_count: usize, mut f: F) {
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
            let mut buf: Vec<Sn3Item> = Vec::with_capacity(8192);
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

fn build_graph(qat: Option<(f32, f32)>, lut: Arc<Vec<i16>>, shift_k: u32) -> (ModelInputsMapper<Sn3Item>, ModelDefinition) {
    let inputs = ModelInputs::default()
        .add_dense("acts", (96, 1))
        .add_sparse("bucket", (SN3_NB, 1), 1)
        .add_dense("glob", (9, 1))
        .add_dense("target", (1, 1))
        .add_dense("wt", (1, 1))
        .add_dense("one", (1, 1));
    let mapper = ModelInputsMapper::build(
        &inputs,
        move |r: &Sn3Item, _step, (((((acts, bk), glob), target), wt), one)| {
            let (clean, dchild, ddiff, g, bkt) = streams(r, &lut);
            let (a, b, c) = (enc(&clean, shift_k), enc(&dchild, shift_k), enc(&ddiff, shift_k));
            for i in 0..32 {
                acts[i] = (a[i] as f32 - 64.0) / 127.0;
                acts[32 + i] = (b[i] as f32 - 64.0) / 127.0;
                acts[64 + i] = (c[i] as f32 - 64.0) / 127.0;
            }
            bk[0] = bkt as i32;
            glob.copy_from_slice(&g);
            target[0] = r.cp.clamp(-3000.0, 3000.0) / 400.0;
            wt[0] = 1.0;
            one[0] = 1.0;
        },
    );
    let defn = ModelDefinition::build(&inputs, move |b, (((((acts, bucket), glob), target), wt), one)| {
        macro_rules! qat {
            ($w:expr, $s:expr) => {
                if qat.is_some() {
                    $w.clip_pass_through_grad(-127.0 * $s, 127.0 * $s).faux_quantise(1.0 / $s, true)
                } else {
                    $w
                }
            };
        }
        let (s_hw, s_head) = qat.unwrap_or((1.0, 1.0));
        let hw = qat!(b.new_weights("hw", (SN3_H, 97), InitSettings::Normal { mean: 0.0, stdev: 0.1 }), s_hw);
        let head = qat!(b.new_weights("head", (4 * SN3_NB, 41), InitSettings::Normal { mean: 0.0, stdev: 0.05 }), s_head);
        let skip = b.new_weights("headskip", (4 * SN3_NB, 9), InitSettings::Zeroed);
        let hpre = hw.matmul(acts.concat(one));
        let qc = hpre.crelu();
        let mut pair = qc.concat(qc.screlu());
        if qat.is_some() {
            pair = pair.faux_quantise(127.0, true);
        }
        let y52 = head.matmul(pair.concat(one)) + skip.matmul(glob);
        let y = y52.select(bucket);
        let mu = y.slice_rows(0, 1);
        let dhi = y.slice_rows(1, 2);
        let dlo = y.slice_rows(2, 3);
        let dis = y.slice_rows(3, 4);
        let mu_sg = mu.detach();
        let l_mu = ((mu - target).abs() * wt).reduce_sum_batch();
        let e_hi = (target - mu_sg).relu() - dhi.relu();
        let l_hi = ((e_hi.relu() * 0.98 + (e_hi * -1.0).relu() * 0.02) * wt).reduce_sum_batch();
        let e_lo = (mu_sg - target).relu() - dlo.relu();
        let l_lo = ((e_lo.relu() * 0.98 + (e_lo * -1.0).relu() * 0.02) * wt).reduce_sum_batch();
        let l_dis = ((dis - (target - mu_sg).abs()).abs() * wt).reduce_sum_batch();
        let loss = l_mu + l_hi + l_lo + l_dis;
        (Some(loss), vec![("mu".to_string(), mu), ("dhi".to_string(), dhi), ("dlo".to_string(), dlo), ("dis".to_string(), dis)])
    });
    (mapper, defn)
}

#[derive(Clone)]
pub struct Sn3W {
    pub hw: Vec<f32>,      // col-major (97 x 20): hw[c*20+h], c=96 bias col at end
    pub head: Vec<f32>,    // col-major (41 x 52): head[c*52+o], c=40 bias col
    pub headskip: Vec<f32>, // col-major (9 x 52)
}

fn wget(w: &ModelWeights, id: &str) -> Vec<f32> {
    match &w.get(id).values {
        TValue::F32(v) => v.clone(),
        _ => panic!("weight {id} not f32"),
    }
}

fn extract(w: &ModelWeights) -> Sn3W {
    Sn3W { hw: wget(w, "hw"), head: wget(w, "head"), headskip: wget(w, "headskip") }
}

fn set_w(w: &mut ModelWeights, id: &str, v: &[f32]) {
    assert!(w.set(id, TValue::F32(v.to_vec())), "weight {id} not in graph");
}

fn load_graph(w: &mut ModelWeights, s: &Sn3W) {
    set_w(w, "hw", &s.hw);
    set_w(w, "head", &s.head);
    set_w(w, "headskip", &s.headskip);
}

pub fn dump_w(w: &Sn3W) -> Vec<u8> {
    let mut out = Vec::new();
    for v in [&w.hw, &w.head, &w.headskip] {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for &x in v.iter() {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out
}

pub fn load_w(path: &str) -> Result<Sn3W, String> {
    let d = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut p = 0usize;
    let mut take = |p: &mut usize| -> Result<Vec<f32>, String> {
        let n = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap()) as usize;
        *p += 4;
        let v = d[*p..*p + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        *p += 4 * n;
        Ok(v)
    };
    Ok(Sn3W { hw: take(&mut p)?, head: take(&mut p)?, headskip: take(&mut p)? })
}

pub fn scales(w: &Sn3W) -> (f32, f32) {
    ((max_abs(&w.hw) / 127.0).max(1e-6), (max_abs(&w.head) / 127.0).max(1e-6))
}

/// Engine-exact quantized sim (mirrors SmallNet3::forward4 integer path from masters).
pub fn forward_qsim(w: &Sn3W, it: &Sn3Item, lut: &[i16], shift_k: u32, s_hw: f32, s_head: f32) -> (f32, f32, f32, f32) {
    let (clean, dchild, ddiff, g, bk) = streams(it, lut);
    let (a, b, c) = (enc(&clean, shift_k), enc(&dchild, shift_k), enc(&ddiff, shift_k));
    let mut inp = [0u8; 96];
    inp[..32].copy_from_slice(&a);
    inp[32..64].copy_from_slice(&b);
    inp[64..].copy_from_slice(&c);
    let mut pairq = vec![0u8; 2 * SN3_H];
    for h in 0..SN3_H {
        let mut s = 0f32;
        let mut rowsum = 0i32;
        for j in 0..96 {
            let wq = (w.hw[j * SN3_H + h] / s_hw).round().clamp(-127.0, 127.0);
            rowsum += wq as i32;
            s += inp[j] as f32 * wq;
        }
        let hbias_q = (w.hw[96 * SN3_H + h] / s_hw).round().clamp(-127.0, 127.0);
        let pre = (s - 64.0 * rowsum as f32) * s_hw / 127.0 + hbias_q * s_hw;
        let qc = pre.clamp(0.0, 1.0);
        pairq[h] = (qc * 127.0).round() as u8;
        pairq[SN3_H + h] = (qc * qc * 127.0).round() as u8;
    }
    let mut out = [0f32; 4];
    for kk in 0..4 {
        let o = bk * 4 + kk;
        let mut s = 0f32;
        for j in 0..40 {
            let wq = (w.head[j * (4 * SN3_NB) + o] / s_head).round().clamp(-127.0, 127.0);
            s += pairq[j] as f32 * wq;
        }
        let hbias_q = (w.head[40 * (4 * SN3_NB) + o] / s_head).round().clamp(-127.0, 127.0);
        let mut v = s * s_head / 127.0 + hbias_q * s_head;
        for j in 0..9 {
            v += w.headskip[j * (4 * SN3_NB) + o] * g[j];
        }
        out[kk] = v;
    }
    (out[0], out[1].max(0.0), out[2].max(0.0), out[3].max(0.0))
}

/// (mu logit MSE, viol_lo%, viol_hi%, mean lo slack cp, dis MAE cp, mean width cp) — k dials = 1.
pub fn validate(w: &Sn3W, rows: &[Sn3Item], lut: &[i16], shift_k: u32, s_hw: f32, s_head: f32) -> (f64, f64, f64, f64, f64, f64) {
    let (mut se, mut vlo, mut vhi, mut slack, mut dmae, mut width) = (0f64, 0u64, 0u64, 0f64, 0f64, 0f64);
    for r in rows {
        let (mu, dhi, dlo, dis) = forward_qsim(w, r, lut, shift_k, s_hw, s_head);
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
        dmae += ((dis as f64 * 400.0) - ((r.cp - mu * 400.0).abs() as f64)).abs();
        width += hi - lo;
    }
    let n = rows.len().max(1) as f64;
    (se / n, 100.0 * vlo as f64 / n, 100.0 * vhi as f64 / n, slack / n, dmae / n, width / n)
}

/// SN3 export (engine `SmallNet3::parse` layout). Bias cols split out as f32 dequantized.
pub fn export_sn3(w: &Sn3W, shift_k: u32) -> Vec<u8> {
    let (s_hw, s_head) = scales(w);
    let qi8 = |x: f32, s: f32| ((x / s).round().clamp(-127.0, 127.0) as i8) as u8;
    let mut out = Vec::new();
    // 24B header: magic SN3\0, NB@4, H@8, shift_k@12, s_hw@16, s_head@20 (engine parse truth).
    out.extend_from_slice(b"SN3\0");
    for v in [SN3_NB as u32, SN3_H as u32, shift_k] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&s_hw.to_le_bytes());
    out.extend_from_slice(&s_head.to_le_bytes());
    debug_assert_eq!(out.len(), 24);
    for h in 0..SN3_H {
        for c in 0..96 {
            out.push(qi8(w.hw[c * SN3_H + h], s_hw));
        }
    }
    for h in 0..SN3_H {
        let b = qi8(w.hw[96 * SN3_H + h], s_hw) as i8 as f32 * s_hw;
        out.extend_from_slice(&b.to_le_bytes());
    }
    for o in 0..4 * SN3_NB {
        for c in 0..40 {
            out.push(qi8(w.head[c * (4 * SN3_NB) + o], s_head));
        }
    }
    for o in 0..4 * SN3_NB {
        for j in 0..9 {
            out.extend_from_slice(&w.headskip[j * (4 * SN3_NB) + o].to_le_bytes());
        }
    }
    for o in 0..4 * SN3_NB {
        let b = qi8(w.head[40 * (4 * SN3_NB) + o], s_head) as i8 as f32 * s_head;
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

fn muon_shapes() -> Vec<crate::gpumuon::MuonShape> {
    vec![
        crate::gpumuon::MuonShape { name: "hw".into(), size: SN3_H * 97, rows: SN3_H, cols: 97, buckets: 1 },
        crate::gpumuon::MuonShape { name: "head".into(), size: 4 * SN3_NB * 41, rows: 4, cols: 41, buckets: SN3_NB },
    ]
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let pairs_path = f("--pairs").ok_or("--pairs <frontier.bin> required")?;
    let trunk_path = f("--trunk").ok_or("--trunk <t5b4p_routea.tnn> required")?;
    let out = f("--out").ok_or("--out <dir> required")?;
    let experiment = f("--experiment");
    let qat_mode = args.iter().any(|a| a == "--qat");
    let max_pairs = crate::flag_u64(args, "--max-pairs").unwrap_or(2_000_000) as usize;
    let bs = crate::flag_u64(args, "--bs").unwrap_or(4096) as usize;
    let lr0 = crate::flag_f64(args, "--lr").unwrap_or(2e-3) as f32;
    let muon_lr0 = crate::flag_f64(args, "--muon-lr").unwrap_or(2e-3) as f32;
    let seed = crate::flag_u64(args, "--seed").unwrap_or(7);
    let max_epochs = crate::flag_u64(args, "--max-epochs").unwrap_or(if qat_mode { 3 } else { 30 }) as usize;
    if experiment.is_none() && max_pairs < 10_000_000 {
        return Err(format!("standard sn3 needs --max-pairs >= 10000000 (got {max_pairs}); pass --experiment NAME for smoke runs"));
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
    let lut = Arc::new(lut_i16_of(&trunk));
    let mut all = load_items(&pairs_path, max_pairs, 8)?;
    if all.len() < 1000 {
        return Err(format!("only {} items", all.len()));
    }
    let shift_k = calibrate_k(&all, &lut, 50_000);
    println!("[sn3] {} items (incl ~12% fallback) shift_k={shift_k} qat={qat_mode} experiment={:?}", all.len(), experiment);
    let mut val_rows = Vec::with_capacity(all.len() / 20 + 1);
    let mut row_idx = 0usize;
    all.retain(|r| {
        let is_val = (row_idx % 20) == 0;
        row_idx += 1;
        if is_val {
            val_rows.push(*r);
            false
        } else {
            true
        }
    });
    let train_rows = all;
    let n_train = train_rows.len();
    let init_w: Option<Sn3W> = if qat_mode {
        Some(load_w(&f("--init-weights").ok_or("--qat needs --init-weights <bin>")?)?)
    } else {
        None
    };
    let qat_scales: Option<(f32, f32)> = init_w.as_ref().map(|w| scales(w));
    let device: Arc<Device<_>> = DefaultDevice::new(0).map_err(|e| format!("{e:?}"))?;
    let (mapper, defn) = build_graph(qat_scales, lut.clone(), shift_k);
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
    let reader = Sn3Reader { rows: Arc::new(train_rows), seed: if qat_mode { seed ^ 0x51ab } else { seed } };
    let loader = ReadMapLoader::new(reader, mapper, 4);
    let epochs_per = ((n_train + bs - 1) / bs).max(1);
    let total_steps = epochs_per * max_epochs;
    let schedule = TrainingSchedule {
        steps: TrainingSteps { batch_size: bs, batches_per_superbatch: epochs_per, start_superbatch: 1, end_superbatch: max_epochs },
        log_rate: 10000,
        lr_schedule: Box::new(move |s| crate::gpu::lr_at(s.total_batches(), total_steps, lr, lr * 0.02, 100)),
        track_grad_norms: false,
    };
    let (val_cb, out_cb, sn3_cb, stop_cb, lut_cb) = (
        val_rows.clone(),
        format!("{out}/best_weights.bin"),
        format!("{out}/smallnet3.sn3"),
        format!("{out}/STOP"),
        lut.clone(),
    );
    let mut best_mse = f64::MAX;
    let mut flat = 0usize;
    let reg_cb = reg.clone();
    train(&mut opt, schedule, loader, |_, _, _| {}, move |o, step| {
        let cpu = o.cpu_weights().expect("sync weights");
        let avg = crate::gpusf::averaged_weights(&reg_cb, &cpu).expect("sf averaged");
        let w = extract(&avg);
        let (s_hw, s_head) = qat_scales.unwrap_or_else(|| scales(&w));
        let (mse, vlo, vhi, slack, dmae, width) = validate(&w, &val_cb, &lut_cb, shift_k, s_hw, s_head);
        let tag = if qat_mode { "sn3-qat" } else { "sn3" };
        println!("[{tag}] sb {} val mse {mse:.6} viol lo {vlo:.2}% hi {vhi:.2}% slacklo {slack:.1}cp disMAE {dmae:.1}cp width {width:.0}cp", step.superbatch());
        if qat_mode {
            let (fb_rows, tr_rows): (Vec<_>, Vec<_>) = val_cb.iter().partition(|r| r.fallback);
            if !fb_rows.is_empty() && !tr_rows.is_empty() {
                let f: Vec<Sn3Item> = fb_rows.into_iter().copied().collect();
                let t: Vec<Sn3Item> = tr_rows.into_iter().copied().collect();
                let (fm, fvlo, _, _, fdis, _) = validate(&w, &f, &lut_cb, shift_k, s_hw, s_head);
                let (tm, tvlo, _, _, tdis, _) = validate(&w, &t, &lut_cb, shift_k, s_hw, s_head);
                println!("[{tag}] split fallback mse {fm:.6} viollo {fvlo:.2}% disMAE {fdis:.1}cp | transition mse {tm:.6} viollo {tvlo:.2}% disMAE {tdis:.1}cp");
            }
        }
        if mse + 1e-5 < best_mse {
            best_mse = mse;
            flat = 0;
            let _ = write_atomic(&out_cb, &dump_w(&w));
            if qat_mode {
                let _ = write_atomic(&sn3_cb, &export_sn3(&w, shift_k));
            }
        } else {
            flat += 1;
            if flat >= 4 {
                eprintln!("[{tag}] EARLY STOP (LAWS C15) at sb {}: 4 epochs without val gain >= 1e-5; best {best_mse:.6}", step.superbatch());
                std::process::exit(0);
            }
        }
        if std::path::Path::new(&stop_cb).exists() {
            eprintln!("[{tag}] STOP file detected at sb {}; exiting cleanly with best {best_mse:.6}", step.superbatch());
            std::process::exit(0);
        }
    })
    .map_err(|e| format!("{e:?}"))?;
    let bestw = load_w(&format!("{out}/best_weights.bin"))?;
    let (mse, vlo, vhi, slack, dmae, width) = validate(&bestw, &val_rows, &lut, shift_k, {
        let s = scales(&bestw);
        s.0
    }, scales(&bestw).1);
    println!("[sn3] done val mse {mse:.6} viol lo {vlo:.2}% hi {vhi:.2}% slacklo {slack:.1}cp disMAE {dmae:.1}cp width {width:.0}cp shift_k={shift_k}");
    if qat_mode {
        let sn3 = export_sn3(&bestw, shift_k);
        let p = format!("{out}/smallnet3.sn3");
        write_atomic(&p, &sn3)?;
        println!("[sn3] wrote {p} ({} B) sha256 {}", sn3.len(), crate::hash::file_label(&p));
        let prov = format!("arch SN3 items {} train {} val {}\nval mse {mse:.6} viol_lo {vlo:.3} viol_hi {vhi:.3} slack_lo {slack:.2} dis_mae {dmae:.2} width {width:.1}\nshift_k {shift_k} scales {:?}\nk_hi 1.0 k_lo 1.0\nexperiment {}\n", n_train + val_rows.len(), n_train, val_rows.len(), scales(&bestw), experiment.as_deref().unwrap_or("none"));
        std::fs::write(format!("{p}.prov"), prov).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_rec(seed: u64, cp: i32) -> [u8; REC] {
        let mut r = [0u8; REC];
        let p0 = (1u64 << 0) | (1u64 << 48);
        let p1 = (1u64 << 6) | (1u64 << 42);
        let c0 = p0 | (1u64 << (seed as usize % 7 + 8));
        let c1 = p1 & !(1u64 << 6);
        r[0..8].copy_from_slice(&p0.to_le_bytes());
        r[8..16].copy_from_slice(&p1.to_le_bytes());
        r[24] = 0;
        r[32..40].copy_from_slice(&c0.to_le_bytes());
        r[40..48].copy_from_slice(&c1.to_le_bytes());
        r[56] = 1;
        r[60..64].copy_from_slice(&cp.to_le_bytes());
        r
    }

    #[test]
    fn sn3_multipart_load_matches_single() {
        use std::io::Write as _;
        let dir = std::env::temp_dir().join("sn3_multipart_test");
        let _ = std::fs::create_dir_all(&dir);
        let mut all_bytes = Vec::new();
        for i in 0..42 {
            all_bytes.extend_from_slice(&mk_rec(i as u64, (i as i32 - 20) * 17));
        }
        let f_all = dir.join("all.bin");
        let f_p0 = dir.join("p0.bin");
        let f_p1 = dir.join("p1.bin");
        let f_p1_gz = dir.join("p1.bin.gz");
        std::fs::write(&f_all, &all_bytes).unwrap();
        std::fs::write(&f_p0, &all_bytes[..25 * REC]).unwrap();
        std::fs::write(&f_p1, &all_bytes[25 * REC..]).unwrap();
        {
            let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            gz.write_all(&all_bytes[25 * REC..]).unwrap();
            std::fs::write(&f_p1_gz, gz.finish().unwrap()).unwrap();
        }
        for multi in [
            format!("{},{}", f_p0.display(), f_p1.display()),
            format!("{},{}", f_p0.display(), f_p1_gz.display()),
        ] {
            for max_n in [100usize, 10usize] {
                let a = load_items(f_all.to_str().unwrap(), max_n, 8).unwrap();
                let b = load_items(&multi, max_n, 8).unwrap();
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(b.iter()) {
                    assert_eq!((x.p0, x.p1, x.pblk, x.pturn, x.c0, x.c1, x.cblk, x.cturn, x.cp.to_bits(), x.fallback),
                               (y.p0, y.p1, y.pblk, y.pturn, y.c0, y.c1, y.cblk, y.cturn, y.cp.to_bits(), y.fallback));
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sn3_export_matches_qsim_and_engine() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rng = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 2001) as f32 - 1100.0) / 1000.0 // skewed negative to verify max_abs
        };
        let hw: Vec<f32> = (0..SN3_H * 97).map(|_| rng() * 0.25).collect();
        let head: Vec<f32> = (0..4 * SN3_NB * 41).map(|_| rng() * 0.15).collect();
        let headskip: Vec<f32> = (0..4 * SN3_NB * 9).map(|_| rng() * 0.3).collect();
        let w = Sn3W { hw, head, headskip };
        let lut: Vec<i16> = (0..3321 * 32).map(|i| ((i * 19 % 501) as i16) - 250).collect();
        let shift_k = 6u32;
        let (s_hw, s_head) = scales(&w);
        assert!(s_hw > 0.25 / 127.0 * 1.04, "negative weights must determine scale");
        let sn3_bytes = export_sn3(&w, shift_k);
        let eng = titanium::smallnet::SmallNet3::parse(&sn3_bytes).expect("engine parses export");

        let p0 = (1u64 << 0) | (1u64 << 48);
        let p1 = (1u64 << 6) | (1u64 << 42);
        let c0 = p0 | (1u64 << 1);
        let c1 = p1;
        let pb = Board::from_occ(p0, p1, 0, 0);
        let cb = Board::from_occ(c0, c1, 0, 1);

        let fill_buf = |b: &Board| -> titanium::tnn5::LazyBuf3 {
            let mut buf = titanium::tnn5::LazyBuf3::new(32);
            let mut ids0 = [0u16; 49];
            let mut ids1 = [0u16; 49];
            titanium::pat3::extract_49_border_d4(b.occ[0], b.occ[1], &mut ids0);
            titanium::pat3::extract_49_border_d4(b.occ[1], b.occ[0], &mut ids1);
            for sq in 0..49 {
                buf.emb[sq * 32..(sq + 1) * 32].copy_from_slice(&lut[ids0[sq] as usize * 32..(ids0[sq] as usize + 1) * 32]);
                buf.emb[(49 + sq) * 32..(49 + sq + 1) * 32].copy_from_slice(&lut[ids1[sq] as usize * 32..(ids1[sq] as usize + 1) * 32]);
            }
            buf.occ0 = b.occ[0];
            buf.occ1 = b.occ[1];
            buf.blk = b.blockers;
            buf.turn = b.turn;
            buf.valid = true;
            buf
        };
        let pbuf = fill_buf(&pb);
        let cbuf = fill_buf(&cb);

        for fallback in [false, true] {
            let item = Sn3Item { p0, p1, pblk: 0, pturn: 0, c0, c1, cblk: 0, cturn: 1, cp: 123.0, fallback };
            let q = forward_qsim(&w, &item, &lut, shift_k, s_hw, s_head);
            let dirty = if fallback { (1u64 << 49) - 1 } else { dirty_of(&item) };
            let e = eng.forward4(&cbuf, if fallback { None } else { Some(&pbuf) }, &cb, dirty);
            for (a, b) in [(q.0, e.0), (q.1, e.1), (q.2, e.2), (q.3, e.3)] {
                assert!((a - b).abs() < 1e-5, "qsim {a} vs engine {b} (fallback={fallback})");
            }
        }
    }
}
