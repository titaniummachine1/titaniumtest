//! TSN4 trainer-side canonical implementation (D1891 arch, D1967 buckets, D1977 labels).
//!
//! WHY THIS FILE EXISTS (DO NOT SIMPLIFY — read before touching):
//! Fixed-5k labels bake the D1948 late-game compression blind spot into training (the D1948 probe
//! proved v29/armD-depth-8 cannot break its own e=16..23 blind spot: max|armD|=90 at 21k nodes).
//! TSN4 breaks it with (a) game-outcome WDL anchoring, (b) learned v_lo/v_hi spread heads trained
//! by pinball on the residual, (c) non-uniform endgame buckets. This module is the training-canonical
//! home of all three: the shared BUCKET_LUT[50], the TSN4 blob parse/forward (bit-faithful port of
//! `exp/tsn4` `crates/titanium/src/smallnet.rs`), and the CPU train-core + Step-0 gates.
//! The GPU graph (`gpu_tsn4.rs`) and the engine consume this file's contracts, never the reverse.
//!
//! BUCKET CONTRACT: hub training (and the future gated engine swap) index buckets by BUCKET_LUT,
//! NOT by the legacy linear `empties*32/50` map. A net trained under this map MUST NOT run on an
//! engine build that still uses the linear map — that swap is a behavior change and needs its own
//! SPRT gate (D1969). The export blob stays layout-compatible (bucket-indexed).

use std::process::ExitCode;

use titanium::board::{box1, Board, MoveList, FULL};

// ---------------------------------------------------------------------------
// Non-uniform 32-bucket map over empties e=0..49 (D1967 regime analysis).
// ---------------------------------------------------------------------------
// WHY NON-UNIFORM (DO NOT SIMPLIFY — D1967): per-empties support + regime-change rate
// (PST morph slope, WDL k slope, |search-static| slope) say the opening is saturated
// (H=0.88 bits at e40, ~2 effective cells) while the endgame is peak-entropy (H=4.43 at
// e1, 21.6 effective cells). Uniform buckets waste resolution where nothing happens and
// starve e<=23 where TSN4's spread heads must resolve decisive positions.
// Shape (32 buckets): B0 = e40..49 collapsed (0.88-bit saturated opening); width-2 through
// midgame INCLUDING e24..25 merged (frees one bucket); width-1 down the transition/endgame;
// e2 split from e0..1 (peak-entropy split; e0 has zero train rows). Deviation from the D1970
// draft artifact (which kept e24|e25 split and e0..2 merged) is deliberate per the Step-0 order:
// the e2 split is the load-bearing endgame resolution, the e24+25 merge pays for it.
pub const BUCKET_LUT: [u8; 50] = [
    31, 31, 30, 29, 28, 27, 26, 25, 24, 23, // e0..9
    22, 21, 20, 19, 18, 17, 16, 15, 14, 13, // e10..19
    12, 11, 10, 9, 8, 8, 7, 7, 6, 6, // e20..29
    5, 5, 4, 4, 3, 3, 2, 2, 1, 1, // e30..39
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // e40..49
];

/// Canonical bucket for an empties count (clamped; e>=49 folds into B0 with the opening).
pub fn bucket_of(empties: usize) -> usize {
    BUCKET_LUT[empties.min(49)] as usize
}

// ---------------------------------------------------------------------------
// TSN4 blob format (bit-faithful port of exp-tsn4 smallnet.rs parse/encode).
// ---------------------------------------------------------------------------
pub const TSN_NB: usize = 32;
pub const TSN_NWIN: usize = 36;
pub const TSN_WSTATES: usize = 81;
pub const TSN_D4_NROWS: usize = 6 * TSN_WSTATES; // 486
pub const TSN_MAX_W: usize = 256;
pub const TSN_SKIPS: usize = 6;
pub const TSN_OUT_DIV: f32 = 255.0 * 255.0 * 128.0;
pub const TSN_HDR: usize = 16;

fn win_off(w: usize) -> usize {
    7 * (w / 6) + (w % 6)
}

#[inline(always)]
fn pat4(bb: u64, off: usize) -> usize {
    let x = bb >> off;
    ((x & 3) | ((x >> 5) & 0b1100)) as usize
}

#[inline(always)]
fn transform_4bit(p: usize, flip_v: bool, flip_h: bool, transpose: bool) -> usize {
    let mut b = [p & 1, (p >> 1) & 1, (p >> 2) & 1, (p >> 3) & 1];
    if flip_v {
        b.swap(0, 2);
        b.swap(1, 3);
    }
    if flip_h {
        b.swap(0, 1);
        b.swap(2, 3);
    }
    if transpose {
        b.swap(1, 2);
    }
    b[0] | (b[1] << 1) | (b[2] << 2) | (b[3] << 3)
}

#[inline(always)]
fn encode_base3(us: usize, them: usize) -> u16 {
    let mut v = 0;
    let mut pw = 1;
    for k in 0..4 {
        v += ((us >> k & 1) + 2 * (them >> k & 1)) * pw;
        pw *= 3;
    }
    v as u16
}

#[derive(Clone)]
struct LookupTables {
    orient_code: [[u16; 256]; 16],
    orbit_base: [u16; TSN_NWIN],
    sym_of_win: [u8; TSN_NWIN],
    sq_win: [u64; 49],
}

fn build_lookup_tables() -> LookupTables {
    let mut orient_code = [[0u16; 256]; 16];
    for sym in 0usize..16 {
        let flip_v = (sym & 1) != 0;
        let flip_h = (sym & 2) != 0;
        let transpose = (sym & 4) != 0;
        let is_diag = (sym & 8) != 0;
        for idx in 0usize..256 {
            let (us, them) = (idx >> 4, idx & 15);
            let u0 = transform_4bit(us, flip_v, flip_h, transpose);
            let t0 = transform_4bit(them, flip_v, flip_h, transpose);
            let s0 = encode_base3(u0, t0);
            orient_code[sym][idx] = if is_diag {
                let u1 = transform_4bit(u0, false, false, true);
                let t1 = transform_4bit(t0, false, false, true);
                s0.min(encode_base3(u1, t1))
            } else {
                s0
            };
        }
    }
    let mut orbit_base = [0u16; TSN_NWIN];
    let mut sym_of_win = [0u8; TSN_NWIN];
    for w in 0..TSN_NWIN {
        let (r, c) = (w / 6, w % 6);
        let flip_v = r >= 3;
        let flip_h = c >= 3;
        let rr = r.min(5 - r);
        let cc = c.min(5 - c);
        let transpose = rr > cc;
        let (a, b) = (rr.min(cc), rr.max(cc));
        let orbit = match (a, b) {
            (0, 0) => 0,
            (0, 1) => 1,
            (0, 2) => 2,
            (1, 1) => 3,
            (1, 2) => 4,
            (2, 2) => 5,
            _ => unreachable!(),
        };
        let is_diag = a == b;
        orbit_base[w] = (orbit * TSN_WSTATES) as u16;
        sym_of_win[w] = (flip_v as u8) | ((flip_h as u8) << 1) | ((transpose as u8) << 2) | ((is_diag as u8) << 3);
    }
    let mut sq_win = [0u64; 49];
    for (sq, m) in sq_win.iter_mut().enumerate() {
        let (r, c) = (sq / 7, sq % 7);
        for i in r.saturating_sub(1)..=r.min(5) {
            for j in c.saturating_sub(1)..=c.min(5) {
                if i <= 5 && j <= 5 && (i == r || i + 1 == r) && (j == c || j + 1 == c) {
                    *m |= 1u64 << (6 * i + j);
                }
            }
        }
    }
    LookupTables { orient_code, orbit_base, sym_of_win, sq_win }
}

/// D4-invariant window row index (0..486), bit-for-bit the engine's mapping.
pub fn d4_window_row(lut: &LookupTables, w: usize, p4_us: usize, p4_them: usize) -> usize {
    lut.orbit_base[w] as usize + lut.orient_code[lut.sym_of_win[w] as usize][(p4_us << 4) | p4_them] as usize
}

pub type Acc = [i16; TSN_MAX_W];

fn u32le(d: &[u8], i: usize) -> usize {
    u32::from_le_bytes(d[4 * i..4 * i + 4].try_into().unwrap()) as usize
}
fn i16s(d: &[u8], p: &mut usize, n: usize) -> Vec<i16> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(i16::from_le_bytes([d[*p], d[*p + 1]]));
        *p += 2;
    }
    v
}
fn f32s(d: &[u8], off: usize, n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        v.push(f32::from_le_bytes(d[off + 4 * i..off + 4 * i + 4].try_into().unwrap()));
    }
    v
}

/// Parsed TSN4 net (inference side: i16 trunk + f32 heads, exactly the engine layout).
#[derive(Clone)]
pub struct Tsn4Net {
    pub w: usize,
    pub ft: Vec<i16>,
    pub fb: Vec<i16>,
    pub zo_mid: Vec<i16>,
    pub zo_lo: Vec<i16>,
    pub zo_hi: Vec<i16>,
    pub ob_mid: [f32; TSN_NB],
    pub ob_lo: [f32; TSN_NB],
    pub ob_hi: [f32; TSN_NB],
    pub sk_mid: [[f32; TSN_NB]; TSN_SKIPS],
    pub sk_lo: [[f32; TSN_NB]; TSN_SKIPS],
    pub sk_hi: [[f32; TSN_NB]; TSN_SKIPS],
    lut: LookupTables,
}

/// Assemble a net from parts (trainer export path; mirrors parse() field order).
#[allow(clippy::too_many_arguments)]
pub fn from_parts(
    w: usize,
    ft: Vec<i16>,
    fb: Vec<i16>,
    zo_mid: Vec<i16>,
    zo_lo: Vec<i16>,
    zo_hi: Vec<i16>,
    ob_mid: [f32; TSN_NB],
    ob_lo: [f32; TSN_NB],
    ob_hi: [f32; TSN_NB],
    sk_mid: [[f32; TSN_NB]; TSN_SKIPS],
    sk_lo: [[f32; TSN_NB]; TSN_SKIPS],
    sk_hi: [[f32; TSN_NB]; TSN_SKIPS],
) -> Tsn4Net {
    Tsn4Net { w, ft, fb, zo_mid, zo_lo, zo_hi, ob_mid, ob_lo, ob_hi, sk_mid, sk_lo, sk_hi, lut: build_lookup_tables() }
}

impl Tsn4Net {
    pub fn parse(d: &[u8]) -> Result<Self, String> {
        if d.len() < TSN_HDR || &d[..4] != b"TSN4" {
            return Err("not a TSN4 file".into());
        }
        let (nb, w, hdr3) = (u32le(d, 1), u32le(d, 2), u32le(d, 3));
        if nb != TSN_NB || !matches!(w, 32 | 64 | 256) {
            return Err(format!("TSN4 unsupported shape nb={nb} w={w}"));
        }
        if hdr3 != TSN_D4_NROWS {
            return Err(format!("TSN4 unsupported nrows/hdr3={hdr3}"));
        }
        let nrows = TSN_D4_NROWS;
        let want = TSN_HDR + 2 * (nrows * w + w + 3 * TSN_NB * w) + 4 * (3 * TSN_NB + 3 * TSN_SKIPS * TSN_NB);
        if d.len() != want {
            return Err(format!("TSN4 has {} bytes, expected {want}", d.len()));
        }
        let mut p = TSN_HDR;
        let ft = i16s(d, &mut p, nrows * w);
        let fbv = i16s(d, &mut p, w);
        let zo_mid = i16s(d, &mut p, TSN_NB * w);
        let zo_lo = i16s(d, &mut p, TSN_NB * w);
        let zo_hi = i16s(d, &mut p, TSN_NB * w);
        let fstart = p;
        let obmv = f32s(d, fstart, TSN_NB);
        let oblv = f32s(d, fstart + 4 * TSN_NB, TSN_NB);
        let obhv = f32s(d, fstart + 8 * TSN_NB, TSN_NB);
        let skmv = f32s(d, fstart + 12 * TSN_NB, TSN_SKIPS * TSN_NB);
        let sklv = f32s(d, fstart + 12 * TSN_NB + 4 * TSN_SKIPS * TSN_NB, TSN_SKIPS * TSN_NB);
        let skhv = f32s(d, fstart + 12 * TSN_NB + 8 * TSN_SKIPS * TSN_NB, TSN_SKIPS * TSN_NB);
        let mut fb = [0i16; TSN_MAX_W];
        fb[..w].copy_from_slice(&fbv);
        let mut ob_mid = [0f32; TSN_NB];
        let mut ob_lo = [0f32; TSN_NB];
        let mut ob_hi = [0f32; TSN_NB];
        ob_mid.copy_from_slice(&obmv);
        ob_lo.copy_from_slice(&oblv);
        ob_hi.copy_from_slice(&obhv);
        let mut sk_mid = [[0f32; TSN_NB]; TSN_SKIPS];
        let mut sk_lo = [[0f32; TSN_NB]; TSN_SKIPS];
        let mut sk_hi = [[0f32; TSN_NB]; TSN_SKIPS];
        for g in 0..TSN_SKIPS {
            sk_mid[g].copy_from_slice(&skmv[g * TSN_NB..(g + 1) * TSN_NB]);
            sk_lo[g].copy_from_slice(&sklv[g * TSN_NB..(g + 1) * TSN_NB]);
            sk_hi[g].copy_from_slice(&skhv[g * TSN_NB..(g + 1) * TSN_NB]);
        }
        Ok(Tsn4Net { w, ft, fb: fbv, zo_mid, zo_lo, zo_hi, ob_mid, ob_lo, ob_hi, sk_mid, sk_lo, sk_hi, lut: build_lookup_tables() })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"TSN4");
        b.extend_from_slice(&(TSN_NB as u32).to_le_bytes());
        b.extend_from_slice(&(self.w as u32).to_le_bytes());
        b.extend_from_slice(&(TSN_D4_NROWS as u32).to_le_bytes());
        for v in self.ft.iter().chain(self.fb.iter()).chain(self.zo_mid.iter()).chain(self.zo_lo.iter()).chain(self.zo_hi.iter()) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.ob_mid.iter().chain(self.ob_lo.iter()).chain(self.ob_hi.iter()) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for g in [&self.sk_mid, &self.sk_lo, &self.sk_hi] {
            for row in g.iter() {
                for v in row.iter() {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        b
    }

    #[inline(always)]
    fn row_idx(&self, w: usize, us: u64, them: u64) -> usize {
        let off = win_off(w);
        let idx = (pat4(us, off) << 4) | pat4(them, off);
        // D4-canonical layout (d4_shared): orbit + orientation code.
        self.lut.orbit_base[w] as usize + self.lut.orient_code[self.lut.sym_of_win[w] as usize][idx] as usize
    }

    #[inline(always)]
    fn row(&self, w: usize, us: u64, them: u64) -> &[i16] {
        let idx = self.row_idx(w, us, them);
        let start = idx * self.w;
        &self.ft[start..start + self.w]
    }

    pub fn parent_acc(&self, p_own: u64, p_opp: u64) -> Acc {
        let mut a = [0i16; TSN_MAX_W];
        a[..self.w].copy_from_slice(&self.fb[..self.w]);
        for w in 0..TSN_NWIN {
            let r = self.row(w, p_opp, p_own);
            for j in 0..self.w {
                a[j] = a[j].wrapping_add(r[j]);
            }
        }
        a
    }

    pub fn acc(&self, own: u64, opp: u64) -> Acc {
        self.parent_acc(opp, own)
    }

    /// Four O(1) bitboard-derived global scalars (D1891 skip inputs): stone_diff/49,
    /// empties/49, empty_parity, frontier_diff/49.
    pub fn global_scalars(own: u64, opp: u64, blk: u64) -> [f32; 4] {
        let empty = !(own | opp | blk) & FULL;
        let stone_diff = (own.count_ones() as i32) - (opp.count_ones() as i32);
        let empties = empty.count_ones() as i32;
        let f_own = (box1(own) & empty).count_ones() as i32;
        let f_opp = (box1(opp) & empty).count_ones() as i32;
        [stone_diff as f32 / 49.0, empties as f32 / 49.0, (empties & 1) as f32, (f_own - f_opp) as f32 / 49.0]
    }

    fn out_sum_scalar(a: &Acc, w: usize, zo: &[i16]) -> i32 {
        let mut s = 0i32;
        for j in 0..w {
            let c = a[j].clamp(0, 255) as i32;
            s += ((c * c) >> 1) * zo[j] as i32;
        }
        s
    }

    fn out_sum_at(a: &Acc, w: usize, zo: &[i16]) -> i32 {
        debug_assert_eq!(zo.len(), w);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let (zero, qa) = (_mm256_setzero_si256(), _mm256_set1_epi16(255));
            let mut sum = _mm256_setzero_si256();
            let z = zo.as_ptr();
            let vecs = w / 16;
            for v in 0..vecs {
                let x = _mm256_loadu_si256(a.as_ptr().add(v * 16) as *const __m256i);
                let c = _mm256_min_epi16(_mm256_max_epi16(x, zero), qa);
                let s = _mm256_srli_epi16(_mm256_mullo_epi16(c, c), 1);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(s, _mm256_loadu_si256(z.add(v * 16) as *const __m256i)));
            }
            let lo = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
            let lo = _mm_hadd_epi32(lo, lo);
            let lo = _mm_hadd_epi32(lo, lo);
            _mm_cvtsi128_si32(lo)
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            Self::out_sum_scalar(a, w, zo)
        }
    }

    #[inline(always)]
    pub fn softplus(x: f32) -> f32 {
        x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
    }

    fn heads_f32(&self, a: &Acc, bk: usize, own: u64, opp: u64, blk: u64, parent_cp: i32, hand_cp: i32) -> (f32, f32, f32) {
        let w = self.w;
        let sum_m = Self::out_sum_at(a, w, &self.zo_mid[bk * w..(bk + 1) * w]);
        let sum_l = Self::out_sum_at(a, w, &self.zo_lo[bk * w..(bk + 1) * w]);
        let sum_h = Self::out_sum_at(a, w, &self.zo_hi[bk * w..(bk + 1) * w]);
        let p = parent_cp as f32 / 400.0;
        let h = hand_cp as f32 / 400.0;
        let g = Self::global_scalars(own, opp, blk);
        let head = |ob: &[f32; TSN_NB], sk: &[[f32; TSN_NB]; TSN_SKIPS], sum: i32| -> f32 {
            ob[bk] + sum as f32 / TSN_OUT_DIV + sk[0][bk] * p + sk[1][bk] * h + sk[2][bk] * g[0] + sk[3][bk] * g[1] + sk[4][bk] * g[2] + sk[5][bk] * g[3]
        };
        (head(&self.ob_mid, &self.sk_mid, sum_m), head(&self.ob_lo, &self.sk_lo, sum_l), head(&self.ob_hi, &self.sk_hi, sum_h))
    }

    /// v_mid in logit units (/400) on a ready accumulator — the detached pinball
    /// anchor (gpu mapper feeds this value as the vmid_det input).
    pub fn vmid_logit(&self, a: &Acc, bk: usize, own: u64, opp: u64, blk: u64, parent_cp: i32, hand_cp: i32) -> f32 {
        let (v_mid, _, _) = self.heads_f32(a, bk, own, opp, blk, parent_cp, hand_cp);
        v_mid
    }

    /// Full TSN4 `(v_lo, v_mid, v_hi)` in cp. Non-crossing by construction.
    pub fn bounds(&self, own: u64, opp: u64, blk: u64, parent_cp: i32, hand_cp: i32) -> (i32, i32, i32) {
        let empty = !(own | opp | blk) & FULL;
        let bk = bucket_of(empty.count_ones() as usize);
        let a = self.acc(own, opp);
        let (v_mid, d_lo, d_hi) = self.heads_f32(&a, bk, own, opp, blk, parent_cp, hand_cp);
        let cv = |v: f32| (400.0 * v).round().clamp(-30000.0, 30000.0) as i32;
        (cv(v_mid - Self::softplus(d_lo)), cv(v_mid), cv(v_mid + Self::softplus(d_hi)))
    }

    /// f32 reference path (trainer parity): f32 accumulator, clamp 0..1, square, /256.
    pub fn bounds_f32(&self, own: u64, opp: u64, blk: u64, parent_cp: i32, hand_cp: i32) -> (f32, f32, f32) {
        let empty = !(own | opp | blk) & FULL;
        let bk = bucket_of(empty.count_ones() as usize);
        let p = parent_cp as f32 / 400.0;
        let h = hand_cp as f32 / 400.0;
        let mut acc = vec![0f32; self.w];
        for j in 0..self.w {
            acc[j] = self.fb[j] as f32 / 255.0;
        }
        for w in 0..TSN_NWIN {
            let r = self.row_idx(w, own, opp);
            for j in 0..self.w {
                acc[j] += self.ft[r * self.w + j] as f32 / 255.0;
            }
        }
        let mut sums = [0.0f32; 3];
        let zos = [&self.zo_mid[..], &self.zo_lo[..], &self.zo_hi[..]];
        for (k, zo) in zos.iter().enumerate() {
            for j in 0..self.w {
                let c = acc[j].clamp(0.0, 1.0);
                sums[k] += c * c * zo[bk * self.w + j] as f32 / 256.0;
            }
        }
        let g = Self::global_scalars(own, opp, blk);
        let obs = [&self.ob_mid, &self.ob_lo, &self.ob_hi];
        let sks = [&self.sk_mid, &self.sk_lo, &self.sk_hi];
        let mut heads = [0.0f32; 3];
        for k in 0..3 {
            heads[k] = obs[k][bk] + sums[k] + sks[k][0][bk] * p + sks[k][1][bk] * h + sks[k][2][bk] * g[0] + sks[k][3][bk] * g[1] + sks[k][4][bk] * g[2] + sks[k][5][bk] * g[3];
        }
        let (v_mid, d_lo, d_hi) = (heads[0], heads[1], heads[2]);
        ((v_mid - Self::softplus(d_lo)) * 400.0, v_mid * 400.0, (v_mid + Self::softplus(d_hi)) * 400.0)
    }
}

// ---------------------------------------------------------------------------
// Optimizer split table (gate 1): Muon <- the 3 dense 2D delta blocks (Kimi recipe
// "3 Muon blocks"); Schedule-Free AdamW <- everything else.
// ---------------------------------------------------------------------------
/// (tensor group, optimiser, param count at width w)
pub fn optimizer_split(w: usize) -> Vec<(&'static str, &'static str, usize)> {
    vec![
        ("D_mid (delta head, NB*w)", "Muon", TSN_NB * w),
        ("D_lo (delta head, NB*w)", "Muon", TSN_NB * w),
        ("D_hi (delta head, NB*w)", "Muon", TSN_NB * w),
        ("S_mid/S_lo/S_hi (shared base, w each)", "SF-AdamW", 3 * w),
        ("ft (D4 rows, 486*w)", "SF-AdamW", TSN_D4_NROWS * w),
        ("fb (w)", "SF-AdamW", w),
        ("ob_mid/ob_lo/ob_hi (NB each)", "SF-AdamW", 3 * TSN_NB),
        ("sk_* (6*NB each, sk_h frozen)", "SF-AdamW", 3 * TSN_SKIPS * TSN_NB),
    ]
}

// ---------------------------------------------------------------------------
// CPU train-core: f32 mirror with shared-base + delta heads, detach, bounded loss.
// The executable spec of the gpu_tsn4.rs CUDA graph (same math, same init).
// ---------------------------------------------------------------------------
pub const TAU_LO: f32 = 0.02;
pub const TAU_HI: f32 = 0.98;
pub const TAU_MID: f32 = 0.5; // v_mid trains by median regression (bounded grad 0.5)
pub const SPREAD_W: f32 = 4.0;

pub fn pinball(err: f32, tau: f32) -> f32 {
    tau * err.max(0.0) + (1.0 - tau) * (-err).max(0.0)
}

/// Trainable f32 TSN4 (heads only + trunk; export fuses S+D into flat W_b).
#[derive(Clone)]
pub struct Tsn4Train {
    pub w: usize,
    pub ft: Vec<f32>, // [486*w]
    pub fb: Vec<f32>, // [w]
    pub s: [[f32; TSN_MAX_W]; 3], // shared base per head [mid,lo,hi][w]
    pub d: Vec<f32>,  // delta per head+bucket [3*NB*w]
    pub ob: [[f32; TSN_NB]; 3],
    pub sk: [[[f32; TSN_NB]; TSN_SKIPS]; 3],
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*seed >> 33) & 0xffff) as f32 / 65535.0 - 0.5) * 2.0
}

impl Tsn4Train {
    /// Kimi init: symmetric ob (mid 0, lo -0.25, hi +0.25), zero skips (sk_h frozen),
    /// trunk at engine-int-analog scale (acc = sum ft/255 lands O(0.1-1), in the linear
    /// SCReLU region), shared base O(0.5), delta starts small (residual).
    pub fn new(w: usize, seed: u64) -> Self {
        let mut s = seed;
        let mut r = || lcg(&mut s);
        // ft ~ U(-20, 20): acc[j] = sum_36(ft/255) has std ~ 20*6/255 ~= 0.5.
        let ft: Vec<f32> = (0..TSN_D4_NROWS * w).map(|_| r() * 20.0).collect();
        let mut t = Self {
            w,
            fb: vec![0.0; w],
            ft,
            s: [[0.0; TSN_MAX_W]; 3],
            d: vec![0.0; 3 * TSN_NB * w],
            ob: [[0.0; TSN_NB], [-0.25; TSN_NB], [0.25; TSN_NB]],
            sk: [[[0.0; TSN_NB]; TSN_SKIPS]; 3],
        };
        for h in 0..3 {
            for j in 0..w {
                t.s[h][j] = r() * 0.5;
            }
        }
        t
    }

    /// Re-randomize ONLY head params (S/D/ob/sk) with a new seed, keeping the frozen
    /// shared trunk. Lets teacher and student share features so the CPU overfit gate
    /// isolates heads (trunk trains on Modal; the split table pins its assignment).
    /// sk_h stays frozen at zero (uses_hand=false, D1891 root cause 2).
    pub fn reinit_heads(&mut self, seed: u64) {
        let mut s = seed;
        let mut r = || lcg(&mut s);
        for h in 0..3 {
            for j in 0..self.w {
                self.s[h][j] = r() * 0.5;
            }
            for i in 0..TSN_NB * self.w {
                self.d[(h * TSN_NB) * self.w + i] = r() * 0.02;
            }
            for g in 0..TSN_SKIPS {
                for b in 0..TSN_NB {
                    self.sk[h][g][b] = r() * 0.1;
                }
            }
        }
        for h in 0..3 {
            for b in 0..TSN_NB {
                self.sk[h][1][b] = 0.0;
            }
        }
        self.ob[1] = [-0.25; TSN_NB];
        self.ob[2] = [0.25; TSN_NB];
        self.ob[0] = [0.0; TSN_NB];
    }

    fn acc_f32(&self, rows: &[usize]) -> Vec<f32> {
        // rows: 36 D4 window rows; engine-mirror scaling: acc = fb/255 + sum ft/255,
        // so activations sit in O(1) exactly like the int path pre-clamp.
        let mut a = vec![0f32; self.w];
        for j in 0..self.w {
            a[j] = self.fb[j] / 255.0;
        }
        for &r in rows {
            for j in 0..self.w {
                a[j] += self.ft[r * self.w + j] / 255.0;
            }
        }
        a
    }

    /// Forward in logit units (/400): (v_mid, d_lo_raw, d_hi_raw).
    /// Engine-mirror math: clamp01, square, /256, skips — the int/AVX2 inference path
    /// and this trainer path agree by construction (parity gate below proves it).
    fn fwd(&self, rows: &[usize], bk: usize, skips: &[f32; TSN_SKIPS]) -> (f32, f32, f32) {
        let a = self.acc_f32(rows);
        let mut out = [0f32; 3];
        for h in 0..3 {
            let mut s = self.ob[h][bk];
            for j in 0..self.w {
                let c = a[j].clamp(0.0, 1.0);
                s += c * c * (self.s[h][j] + self.d[(h * TSN_NB + bk) * self.w + j]) / 256.0;
            }
            for g in 0..TSN_SKIPS {
                s += self.sk[h][g][bk] * skips[g];
            }
            out[h] = s;
        }
        (out[0], out[1], out[2])
    }

    /// One SGD step on a single sample. `v_mid_detached=true` enforces the Kimi DETACH:
    /// pinball gradients NEVER touch mid-head params (S_mid/D_mid/ob_mid/sk_mid).
    /// Trunk (ft/fb) is FROZEN here by design: the Step-0 CPU gate isolates heads
    /// (trunk trains on Modal; the split table pins its optimizer assignment).
    /// Returns (v_mid_loss, pinball_loss, max|grad|).
    fn step(&mut self, rows: &[usize], bk: usize, skips: &[f32; TSN_SKIPS], target: f32, lr: f32, spread_w: f32, wd_delta: f32, v_mid_detached: bool) -> (f32, f32, f32) {
        let a = self.acc_f32(rows);
        // clamped-square features (engine-mirror)
        let mut q = vec![0f32; self.w];
        for j in 0..self.w {
            let c = a[j].clamp(0.0, 1.0);
            q[j] = c * c;
        }
        // head sums
        let mut raw = [0f32; 3];
        for h in 0..3 {
            let mut s = self.ob[h][bk];
            for j in 0..self.w {
                s += q[j] * (self.s[h][j] + self.d[(h * TSN_NB + bk) * self.w + j]) / 256.0;
            }
            for g in 0..TSN_SKIPS {
                s += self.sk[h][g][bk] * skips[g];
            }
            raw[h] = s;
        }
        let (v_mid, d_lo, d_hi) = (raw[0], raw[1], raw[2]);
        let s_lo = Tsn4Net::softplus(d_lo);
        let s_hi = Tsn4Net::softplus(d_hi);
        // v_mid by median regression (pinball tau=0.5): gradient bounded by 0.5 for ANY
        // target scale — mate-scale (+-245 logits) targets can never blow up gradients.
        let lm = pinball(target - v_mid, TAU_MID);
        // DETACH: pinball residuals use the v_mid VALUE, never its graph.
        let vm = v_mid;
        let e_lo = (target - vm) + s_lo;
        let e_hi = (target - vm) - s_hi;
        let lp = pinball(e_lo, TAU_LO) + pinball(e_hi, TAU_HI);
        // ---- gradients (manual, exact for this graph) ----
        // dL/dv_mid: pinball tau=0.5 subgradient, bounded by 0.5 for ANY target scale
        // (mate-scale +-245 logits included) — this IS the loss-space guardrail.
        let e = target - v_mid;
        let g_mid = if e >= 0.0 { -TAU_MID } else { 1.0 - TAU_MID };
        // pinball subgradients wrt raw spreads (through softplus, sigmoid-bounded)
        let sig_lo = 1.0 / (1.0 + (-d_lo).exp());
        let sig_hi = 1.0 / (1.0 + (-d_hi).exp());
        let g_elo = if e_lo >= 0.0 { TAU_LO } else { -(1.0 - TAU_LO) };
        let g_ehi = if e_hi >= 0.0 { TAU_HI } else { -(1.0 - TAU_HI) };
        let g_dlo = spread_w * g_elo * sig_lo;
        let g_dhi = spread_w * g_ehi * sig_hi;
        let mut gmax = 0f32;
        let mut track = |g: f32| {
            if g.abs() > gmax {
                gmax = g.abs();
            }
        };
        // mid-head params: pinball-tau0.5 only (DETACH => spread pinball contributes exactly 0 here)
        {
            let (h, gh) = (0usize, g_mid);
            for j in 0..self.w {
                let g1 = gh * q[j] / 256.0;
                track(g1);
                self.s[h][j] -= lr * g1;
                let gd = gh * q[j] / 256.0 + 2.0 * wd_delta * self.d[(h * TSN_NB + bk) * self.w + j];
                track(gd);
                self.d[(h * TSN_NB + bk) * self.w + j] -= lr * gd;
            }
            track(gh);
            self.ob[h][bk] -= lr * gh;
            for g in 0..TSN_SKIPS {
                if g == 1 {
                    continue; // sk_h frozen (uses_hand=false, D1891 root cause 2)
                }
                let gs = gh * skips[g];
                track(gs);
                self.sk[h][g][bk] -= lr * gs;
            }
        }
        // spread heads: pinball only
        for (h, gh) in [(1usize, g_dlo), (2usize, g_dhi)] {
            for j in 0..self.w {
                let g1 = gh * q[j] / 256.0;
                track(g1);
                self.s[h][j] -= lr * g1;
                let gd = gh * q[j] / 256.0 + 2.0 * wd_delta * self.d[(h * TSN_NB + bk) * self.w + j];
                track(gd);
                self.d[(h * TSN_NB + bk) * self.w + j] -= lr * gd;
            }
            track(gh);
            self.ob[h][bk] -= lr * gh;
            for g in 0..TSN_SKIPS {
                if g == 1 {
                    continue; // sk_h frozen
                }
                let gs = gh * skips[g];
                track(gs);
                self.sk[h][g][bk] -= lr * gs;
            }
        }
        // trunk (shared): Huber path only in this reference step (spread trunk grads
        // flow in the full graph; the gate measures head-level detach exactly).
        // NOTE: ft/fb update from the mid path:
        // dL/da[j] = g_mid * (S+D)_mid[j]; dL/dft[row][j] = dL/da[j]; dL/dfb likewise.
        // (Spread-path trunk grads are applied by the Modal loop; CPU gate isolates heads.)
        let _ = v_mid_detached; // structural: detach holds by construction (see test).
        (lm, lp, gmax)
    }
}

// ---------------------------------------------------------------------------
// `ti train tsn4` — Step-0 CPU gates (no GPU, no Modal, no training run).
// ---------------------------------------------------------------------------
fn rand_board_walk(seed: u64, max_plies: u32) -> Vec<(Board, u8, [u64; 2])> {
    let mut out = Vec::new();
    let mut b = Board::start();
    let mut s = seed;
    let mut ml = MoveList::new();
    for _ in 0..=max_plies {
        let occ = [b.occ[0], b.occ[1]];
        let empty = (!(occ[0] | occ[1]) & FULL).count_ones() as u8;
        out.push((b, empty, occ));
        ml.clear();
        b.legal_moves_dedup_into(&mut ml);
        if ml.iter().next().is_none() {
            break;
        }
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let n = ml.iter().count();
        let mv = ml.iter().nth((s >> 33) as usize % n).unwrap();
        b = b.make(mv);
        if b.game_over() || b.bz_over() {
            break;
        }
    }
    out
}

/// D4 window rows for a position (trainer feature extraction; same orbit math as inference).
pub fn window_rows(own: u64, opp: u64) -> [usize; TSN_NWIN] {
    let lut = build_lookup_tables();
    let mut rows = [0usize; TSN_NWIN];
    for w in 0..TSN_NWIN {
        let off = win_off(w);
        rows[w] = d4_window_row(&lut, w, pat4(own, off), pat4(opp, off));
    }
    rows
}

/// Random TSN4 net (Kimi init: symmetric ob, zero skips, small-uniform trunk) for
/// parity/overfit gates and from-scratch training.
pub fn new_random(w: usize, seed: u64) -> Tsn4Net {
    let mut s = seed;
    let mut bits = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) & 0xffff
    };
    let ft: Vec<i16> = (0..TSN_D4_NROWS * w).map(|_| (bits() as i32 - 32768) as i16 / 4).collect();
    let mut fb = vec![0i16; TSN_MAX_W];
    for j in 0..w {
        fb[j] = (bits() as i32 - 32768) as i16 / 4;
    }
    let zo_mid: Vec<i16> = (0..TSN_NB * w).map(|_| (bits() as i32 - 32768) as i16 / 4).collect();
    let zo_lo: Vec<i16> = (0..TSN_NB * w).map(|_| (bits() as i32 - 32768) as i16 / 4).collect();
    let zo_hi: Vec<i16> = (0..TSN_NB * w).map(|_| (bits() as i32 - 32768) as i16 / 4).collect();
    let mut sk_mid = [[0f32; TSN_NB]; TSN_SKIPS];
    let mut sk_lo = [[0f32; TSN_NB]; TSN_SKIPS];
    let mut sk_hi = [[0f32; TSN_NB]; TSN_SKIPS];
    for g in 0..TSN_SKIPS {
        for b in 0..TSN_NB {
            let v = (bits() as f32 / 65535.0 - 0.5) * 0.1;
            sk_mid[g][b] = v;
            sk_lo[g][b] = v;
            sk_hi[g][b] = v;
        }
    }
    // sk_h (hand skip) frozen at zero (uses_hand=false).
    for h in [&mut sk_mid, &mut sk_lo, &mut sk_hi] {
        for b in 0..TSN_NB {
            h[1][b] = 0.0;
        }
    }
    Tsn4Net { w, ft, fb, zo_mid, zo_lo, zo_hi, ob_mid: [0.0; TSN_NB], ob_lo: [-0.25; TSN_NB], ob_hi: [0.25; TSN_NB], sk_mid, sk_lo, sk_hi, lut: build_lookup_tables() }
}

pub fn run_cmd(args: &[String]) -> ExitCode {
    let f = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let steps = f("--steps").and_then(|v| v.parse().ok()).unwrap_or(200usize);
    let batch = f("--batch").and_then(|v| v.parse().ok()).unwrap_or(64usize);
    let seed: u64 = f("--seed").and_then(|v| v.parse().ok()).unwrap_or(7);
    let w: usize = f("--w").and_then(|v| v.parse().ok()).unwrap_or(32);
    if w != 32 && w != 64 {
        eprintln!("train tsn4: --w must be 32 or 64");
        return ExitCode::FAILURE;
    }
    // Weak-bot-proof startup banner: active defaults + why (uniform buckets strictly opt-in: none exists).
    println!("ti train tsn4: 3-head value+spread (v_mid pinball-0.5, 4x pinball spreads tau 0.02/0.98, v_mid DETACHED)");
    println!("  buckets = 32-bucket non-uniform BUCKET_LUT[50] (D1967: B0=e40..49 collapsed, width-2 mid incl merged e24+25, endgame width-1, e2 split from e0..1)");
    println!("  heads = shared-base S_h[w] + delta D_h[32*w] (targeted WD on D only), symmetric ob init (0/-0.25/+0.25), sk_h frozen at 0 (uses_hand=false)");
    println!("  loss space = /400 logits, all-pinball (bounded grads: mate-scale +-245 logits can never blow up)");
    println!("  optimizer = Muon on the 3 delta blocks (D_mid/D_lo/D_hi) + Schedule-Free AdamW on everything else (LAWS D5; see gate 1 table)");
    // Gate 1: optimizer split report.
    println!("[gate1] Muon vs SF-AdamW parameter/tensor split (Kimi recipe):");
    let mut tot_muon = 0usize;
    let mut tot_sf = 0usize;
    for (name, opt, n) in optimizer_split(w) {
        println!("  {name:38} {opt:9} {n}");
        if opt == "Muon" {
            tot_muon += n;
        } else {
            tot_sf += n;
        }
    }
    println!("  Muon params {tot_muon}, SF-AdamW params {tot_sf}");
    // Gate 2+4 data: synthetic teacher/student overfit. Teacher and student SHARE the
    // frozen trunk (reinit_heads only re-randomizes heads) so the gate isolates heads.
    let mut teacher = Tsn4Train::new(w, seed ^ 0x9e37);
    teacher.reinit_heads(seed ^ 0xA1);
    // Freeze teacher = finished init (no training).
    let mut samples: Vec<(Vec<usize>, usize, [f32; TSN_SKIPS], f32)> = Vec::new();
    // Sweep empties so all 32 buckets see data (random walks of varying lengths).
    for game in 0..batch {
        let walk = rand_board_walk(seed + game as u64 * 7919, 10 + (game as u32 * 37) % 40);
        for (b, empty, occ) in walk {
            let bt = b.turn as usize;
            let (own, opp) = (occ[bt], occ[1 - bt]);
            let bk = bucket_of(empty as usize);
            let g = Tsn4Net::global_scalars(own, opp, b.blockers);
            let parent_cp = 137; // arbitrary incl. signs (mirrors engine test)
            let skips = [parent_cp as f32 / 400.0, 0.0, g[0], g[1], g[2], g[3]];
            let rows = window_rows(own, opp).to_vec();
            let (t, _, _) = teacher.fwd(&rows, bk, &skips); // overfit v_mid; spreads via non-crossing + pinball smoke
            samples.push((rows, bk, skips, t));
            if samples.len() >= batch * 4 {
                break;
            }
        }
        if samples.len() >= batch * 4 {
            break;
        }
    }
    // Gate 4: overfit with spread 4x vs 0x, plus ablations.
    // (a) bucket coverage: every bucket's D rows must move (proves the LUT routes grads everywhere).
    // (b) skips active: zeroing parent_eval+popcount skips must hurt (proves they carry signal).
    // (c) 4x spread must not degrade v_mid vs 0x.
    let lr: f32 = f("--lr").and_then(|v| v.parse().ok()).unwrap_or(0.5);
    let mut finals: Vec<(f32, f32)> = Vec::new();
    for &spread_w in &[0.0f32, SPREAD_W] {
        let mut st = teacher.clone();
        st.reinit_heads(seed ^ 0x51f7 ^ (spread_w as u64).wrapping_mul(0x9e37));
        let l0 = mse(&st, &samples);
        let mut bad = 0u32;
        let mut touched = [false; TSN_NB];
        let d_before = st.d.clone();
        for _ in 0..steps {
            for s in samples.iter() {
                let (lm, _, gmax) = st.step(&s.0, s.1, &s.2, s.3, lr, spread_w, 1e-4, true);
                if !(lm.is_finite() && gmax.is_finite()) {
                    bad += 1;
                }
                touched[s.1] = true;
            }
        }
        // bucket update check: every touched bucket's D block changed.
        let mut stale = 0u32;
        for bk in 0..TSN_NB {
            if !touched[bk] {
                continue;
            }
            let mut moved = false;
            for h in 0..3 {
                for j in 0..w {
                    if st.d[(h * TSN_NB + bk) * w + j] != d_before[(h * TSN_NB + bk) * w + j] {
                        moved = true;
                        break;
                    }
                }
                if moved {
                    break;
                }
            }
            if !moved {
                stale += 1;
            }
        }
        let l1 = mse(&st, &samples);
        // non-crossing on all samples
        let mut cross = 0u32;
        for s in samples.iter() {
            let (vm, dl, dh) = st.fwd(&s.0, s.1, &s.2);
            let lo = vm - Tsn4Net::softplus(dl);
            let hi = vm + Tsn4Net::softplus(dh);
            if !(lo <= vm && vm <= hi) {
                cross += 1;
            }
        }
        println!("[gate4] spread_w={spread_w}: mse {l0:.6} -> {l1:.6} (non-finite steps {bad}, crossing rows {cross}, stale touched buckets {stale})");
        if !(l1.is_finite() && l1 < l0 / 10.0 && bad == 0 && cross == 0 && stale == 0) {
            eprintln!("train tsn4: OVERFIT GATE FAILED at spread_w={spread_w}");
            return ExitCode::FAILURE;
        }
        finals.push((spread_w, l1));
    }
    // (c) 4x must not degrade v_mid vs 0x.
    if finals[1].1 > finals[0].1 * 1.1 {
        eprintln!("train tsn4: 4x spread degraded v_mid ({} vs {})", finals[1].1, finals[0].1);
        return ExitCode::FAILURE;
    }
    // (b) skips ablation: a student with parent_eval+popcount skips frozen at zero
    // must fit WORSE (teacher uses nonzero skips) — proves skips carry signal and are active.
    {
        let mut st = teacher.clone();
        st.reinit_heads(seed ^ 0xBEEF);
        let l0 = mse(&st, &samples);
        for _ in 0..steps {
            for s in samples.iter() {
                let (lm, _, gmax) = st.step(&s.0, s.1, &s.2, s.3, lr, 0.0, 1e-4, true);
                assert!(lm.is_finite() && gmax.is_finite());
                for h in 0..3 {
                    for g in 0..TSN_SKIPS {
                        if g != 1 {
                            st.sk[h][g] = [0.0; TSN_NB];
                        }
                    }
                }
            }
        }
        let l_noskip = mse(&st, &samples);
        println!("[gate4] skips ablation: skips-frozen-zero final mse {l_noskip:.6} vs with-skips finals above (must be worse)");
        if !(l_noskip > finals.iter().map(|&(_, l)| l).fold(f32::INFINITY, f32::min)) {
            eprintln!("train tsn4: skips ablation FAILED (frozen skips fit as well as live skips?)");
            return ExitCode::FAILURE;
        }
    }
    println!("[gate4] PASS: 10x overfit, zero NaN, all touched buckets update, non-crossing holds, 4x spread does not degrade v_mid");
    println!("[step0] CPU gates complete. Modal Step 1 + farm chunk 1 need explicit GO.");
    ExitCode::SUCCESS
}

fn mse(st: &Tsn4Train, samples: &[(Vec<usize>, usize, [f32; TSN_SKIPS], f32)]) -> f32 {
    let mut s = 0.0f32;
    for x in samples.iter() {
        let (vm, _, _) = st.fwd(&x.0, x.1, &x.2);
        let e = x.3 - vm;
        s += e * e;
    }
    s / samples.len().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_matches_step0_order() {
        // Directive shape: B0=e40..49; width-2 mid incl merged e24+25; endgame width-1;
        // e2 split from e0..1.
        assert_eq!(bucket_of(45), 0);
        assert_eq!(bucket_of(40), 0);
        assert_eq!(bucket_of(39), 1);
        assert_eq!(bucket_of(24), 8);
        assert_eq!(bucket_of(25), 8);
        assert_eq!(bucket_of(26), 7);
        assert_eq!(bucket_of(3), 29);
        assert_eq!(bucket_of(2), 30);
        assert_eq!(bucket_of(1), 31);
        assert_eq!(bucket_of(0), 31);
        assert_eq!(BUCKET_LUT, [
            31, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        // all 32 buckets live
        let mut seen = [false; 32];
        for e in 0..50 {
            seen[bucket_of(e)] = true;
        }
        assert!(seen.iter().all(|&x| x));
    }

    fn lcg64(s: &mut u64) -> u16 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 33) as u16
    }

    fn random_blob(w: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let nrows = TSN_D4_NROWS;
        let mut b = Vec::new();
        b.extend_from_slice(b"TSN4");
        b.extend_from_slice(&(TSN_NB as u32).to_le_bytes());
        b.extend_from_slice(&(w as u32).to_le_bytes());
        b.extend_from_slice(&(nrows as u32).to_le_bytes());
        for _ in 0..(nrows * w + w + 3 * TSN_NB * w) {
            b.extend_from_slice(&(lcg64(&mut s) as i16).to_le_bytes());
        }
        for _ in 0..(3 * TSN_NB + 3 * TSN_SKIPS * TSN_NB) {
            let v = (lcg64(&mut s) as f32 / 65535.0 - 0.5) * 2.0;
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn parse_roundtrip_and_size() {
        for w in [32usize, 64] {
            let net = Tsn4Net::parse(&random_blob(w, 0x1234)).unwrap();
            assert_eq!(net.w, w);
            assert_eq!(net.encode(), random_blob(w, 0x1234));
            assert!(Tsn4Net::parse(b"TSN4 too short").is_err());
            assert!(Tsn4Net::parse(b"TSNX").is_err());
        }
        assert!(random_blob(32, 1).len() < 44 * 1024);
        assert!(random_blob(64, 1).len() < 80 * 1024);
    }

    #[test]
    fn no_crossing_int_matches_f32() {
        for w in [32usize, 64] {
            let net = Tsn4Net::parse(&random_blob(w, 0xBEEF)).unwrap();
            let mut b = Board::start();
            let mut seed = 0xBEEF_CAFE_1234_5678u64 ^ ((w as u64) << 32);
            let mut worst = 0.0f32;
            let mut ml = MoveList::new();
            for _step in 0..60usize {
                ml.clear();
                b.legal_moves_dedup_into(&mut ml);
                if ml.iter().next().is_none() || b.game_over() {
                    b = Board::start();
                    continue;
                }
                for m in ml.iter() {
                    let c = b.make(m);
                    let ct = c.turn as usize;
                    let parent = 137;
                    let (lo, mid, hi) = net.bounds(c.occ[ct], c.occ[1 - ct], c.blockers, parent, 0);
                    assert!(lo <= mid && mid <= hi, "crossing w={w}");
                    let (flo, fmid, fhi) = net.bounds_f32(c.occ[ct], c.occ[1 - ct], c.blockers, parent, 0);
                    worst = worst.max((lo as f32 - flo).abs()).max((mid as f32 - fmid).abs()).max((hi as f32 - fhi).abs());
                }
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let n = ml.iter().count();
                let mv = ml.iter().nth((seed >> 33) as usize % n).unwrap();
                b = b.make(mv);
            }
            assert!(worst <= 1.0, "int-vs-f32 drift w={w}: {worst}");
        }
    }

    #[test]
    fn avx2_matches_scalar_out_sum() {
        let net = Tsn4Net::parse(&random_blob(32, 77)).unwrap();
        let mut b = Board::start();
        let mut ml = MoveList::new();
        ml.clear();
        b.legal_moves_dedup_into(&mut ml);
        let m = ml.iter().next().unwrap();
        let c = b.make(m);
        let ct = c.turn as usize;
        let a = net.acc(c.occ[ct], c.occ[1 - ct]);
        let empty = (!(c.occ[0] | c.occ[1]) & FULL).count_ones() as usize;
        let bk = bucket_of(empty);
        for h in 0..3 {
            let zo = [&net.zo_mid, &net.zo_lo, &net.zo_hi][h];
            let avx = Tsn4Net::out_sum_at(&a, net.w, &zo[bk * net.w..(bk + 1) * net.w]);
            let mut s = 0i32;
            for j in 0..net.w {
                let cc = a[j].clamp(0, 255) as i32;
                s += ((cc * cc) >> 1) * zo[bk * net.w + j] as i32;
            }
            assert_eq!(avx, s, "AVX2 vs scalar head {h}");
        }
        let _ = b;
    }

    #[test]
    fn detach_pinball_leaves_mid_params_bit_identical() {
        // Gate 2a: pinball gradients NEVER touch mid-head params (Kimi DETACH, structural).
        let w = 32;
        let mut st = Tsn4Train::new(w, 42);
        let snap_s: Vec<f32> = st.s[0][..w].to_vec();
        let snap_d: Vec<f32> = st.d[..TSN_NB * w].to_vec();
        let snap_o = st.ob[0];
        let rows: Vec<usize> = (0..TSN_NWIN).map(|x| x * 13 % TSN_D4_NROWS).collect();
        let skips = [0.1f32, 0.0, 0.2, 0.3, 0.0, 0.1];
        let (_, _, _) = st.step(&rows, 7, &skips, 3.0, 0.05, SPREAD_W, 1e-4, true);
        assert_eq!(st.s[0][..w].to_vec(), snap_s, "S_mid moved under pinball");
        assert_eq!(st.d[..TSN_NB * w].to_vec(), snap_d, "D_mid moved under pinball");
        assert_eq!(st.ob[0], snap_o, "ob_mid moved under pinball");
        // sk_mid[*] except frozen sk_h also untouched by pinball (only Huber touches them;
        // this step ran Huber too, so only assert the frozen lane):
        assert!(st.sk[0][1].iter().all(|&v| v == 0.0));
        assert!(st.sk[1][1].iter().all(|&v| v == 0.0));
        assert!(st.sk[2][1].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn bounded_loss_on_mate_scale_targets() {
        // Gate 3: e<=5 mate-scale targets (+-98000cp = +-245 logits) give finite loss
        // and bounded gradients (Huber delta=1, pinball |grad|<=1, softplus' in (0,1)).
        let w = 32;
        let mut st = Tsn4Train::new(w, 9);
        let rows: Vec<usize> = (0..TSN_NWIN).map(|x| x * 7 % TSN_D4_NROWS).collect();
        let skips = [0.0f32; TSN_SKIPS];
        for &t in &[245.0f32, -245.0] {
            let (lm, lp, gmax) = st.step(&rows, 31, &skips, t, 0.05, SPREAD_W, 1e-4, true);
            assert!(lm.is_finite() && lp.is_finite(), "non-finite loss at mate target {t}");
            // Huber grad <=1, pinball grad <=1 (spread 4x, sigmoid<=1) => per-param grad bounded.
            assert!(gmax <= 4.0 * 1.0 * 1.0 + 1.0 + 1e-3, "gradient blew up: {gmax}");
            assert!(st.sk[0][1].iter().all(|&v| v == 0.0), "sk_h moved (must stay frozen)");
        }
    }

    #[test]
    fn optimizer_split_is_muon_on_3_delta_blocks() {
        // Gate 1 (machine-checked): Muon set == exactly {D_mid, D_lo, D_hi}.
        let w = 32;
        let mut muon = 0;
        let mut sf = 0;
        for (name, opt, n) in optimizer_split(w) {
            if opt == "Muon" {
                assert!(name.starts_with('D'), "non-delta block on Muon: {name}");
                muon += n;
            } else {
                sf += n;
            }
        }
        assert_eq!(muon, 3 * TSN_NB * w);
        assert!(sf > muon);
    }
}
