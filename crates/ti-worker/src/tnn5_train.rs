//! Training, serialization, CPU evaluation, and export for TNN5 (`T5A1` and `T5B1`).

use crate::data::Rec;
use crate::export::solve;
use crate::mapper;
use crate::targets::{target_of, MATE};
use crate::trainer::{Tdat, ValStats};
use titanium::board::{Board, SQUARES};
use titanium::nnfeat::{self, DELTA_BINS, GLOBAL_K};
use titanium::nnue::Nnue;
use titanium::pat3::{self, BORDER_D4_TOTAL, D4_RADII, POOL_REGIONS};
use titanium::tnn5::{T5A_MAGIC, T5B_MAGIC};

const BLOCK: usize = 1024;
pub const T5_BUCKETS: usize = 15;
pub const T5A_WIDTH: usize = 64;
pub const T5A_L1: usize = 16;
pub const T5B_WIDTH: usize = 16;
pub const T5B32_WIDTH: usize = 32;
pub const T5B64_WIDTH: usize = 64;
pub const T5B_L1: usize = 64;
pub const T5B_L2: usize = 32;
pub const T5B_POOL_DIM: usize = POOL_REGIONS * T5B_WIDTH; // 80
/// Local (mainclean `titanium::tnn5` has no T5B3 magic yet — staged mirror).
pub const T5B3_MAGIC: &[u8; 4] = b"T5B3";
pub const T5B4_MAGIC: &[u8; 4] = b"T5B4";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tnn5Arch {
    T5A,
    T5B,
    T5B32,
    T5B64,
    /// Route A only: T5B3 SCReLU-pair, w32, l1=64, l2=32, globals=30 (K3).
    T5B3P,
    /// Route A + DW-pair: T5B4 pair64/32, globals=30, dw_pair (pdim x2).
    T5B4P,
}

impl Tnn5Arch {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "t5a" => Ok(Self::T5A),
            "t5b" => Ok(Self::T5B),
            "t5b32" | "b3-32" | "b3" => Ok(Self::T5B32),
            "t5b64" | "t5b-64" | "b3-64" | "64h" => Ok(Self::T5B64),
            "t5b3p" | "t5b3-pair" => Ok(Self::T5B3P),
            "t5b4p" | "t5b4-pair" => Ok(Self::T5B4P),
            _ => Err(format!("unknown TNN5 arch '{s}' (expected t5a, t5b, t5b32, t5b64, t5b3p, or t5b4p)")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::T5A => "t5a",
            Self::T5B => "t5b",
            Self::T5B32 => "t5b32",
            Self::T5B64 => "t5b64",
            Self::T5B3P => "t5b3p",
            Self::T5B4P => "t5b4p",
        }
    }

    pub fn is_b(self) -> bool {
        matches!(self, Self::T5B | Self::T5B32 | Self::T5B64 | Self::T5B3P | Self::T5B4P)
    }

    pub fn t5b_width(self) -> usize {
        match self {
            Self::T5B => T5B_WIDTH,
            Self::T5B32 => T5B32_WIDTH,
            Self::T5B64 => T5B64_WIDTH,
            Self::T5B3P => T5B32_WIDTH,
            Self::T5B4P => T5B32_WIDTH,
            Self::T5A => T5A_WIDTH,
        }
    }
}

#[derive(Clone)]
pub struct Tnn5Net {
    pub arch: Tnn5Arch,
    pub entries: usize,
    pub width: usize,
    pub l1: usize,
    pub l2: usize,
    pub buckets: usize,
    pub has_dis: bool,
    pub pair: bool,
    pub dw_pair: bool,
    pub globals: usize,
    pub lut: Vec<f32>,
    pub lut_b: Vec<f32>,
    pub dw: Vec<f32>,
    pub dw_b: Vec<f32>,
    pub dtab: Vec<f32>,
    pub l1_w: Vec<f32>,
    pub l1_b: Vec<f32>,
    pub l1_gw: Vec<f32>,
    pub film_g: Vec<f32>,
    pub film_b: Vec<f32>,
    pub l2_w: Vec<f32>,
    pub l2_b: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_b: Vec<f32>,
    pub dis_w: Vec<f32>,
    pub dis_b: Vec<f32>,
}

pub struct Tnn5Fwd {
    pub y: f32,
    pub bucket: usize,
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
}

fn rng_u64(state: &mut u64) -> f32 {
    let mut x = *state | 1;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
}

fn fill_uniform(len: usize, half_range: f32, state: &mut u64) -> Vec<f32> {
    (0..len).map(|_| rng_u64(state) * half_range).collect()
}

fn take_f32s(d: &[u8], p: &mut usize, n: usize) -> Result<Vec<f32>, String> {
    let end = *p + 4 * n;
    if end > d.len() {
        return Err("truncated TNN5 payload".into());
    }
    let v = d[*p..end]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    *p = end;
    Ok(v)
}

fn push_f32s(out: &mut Vec<u8>, v: &[f32]) {
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

impl Tnn5Net {
    pub fn l1_in(&self) -> usize {
        match self.arch {
            Tnn5Arch::T5A => self.width,
            Tnn5Arch::T5B4P => 2 * POOL_REGIONS * self.width,
            Tnn5Arch::T5B | Tnn5Arch::T5B32 | Tnn5Arch::T5B64 | Tnn5Arch::T5B3P => {
                POOL_REGIONS * self.width
            }
        }
    }

    pub fn out_in(&self) -> usize {
        match self.arch {
            Tnn5Arch::T5A => self.l1,
            Tnn5Arch::T5B3P | Tnn5Arch::T5B4P => 2 * (self.l1 + self.l2),
            Tnn5Arch::T5B | Tnn5Arch::T5B32 | Tnn5Arch::T5B64 => self.l1 + self.l2,
        }
    }

    pub fn new(arch: Tnn5Arch, seed: u64) -> Self {
        match arch {
            Tnn5Arch::T5A => Self::new_t5a(seed),
            Tnn5Arch::T5B | Tnn5Arch::T5B32 | Tnn5Arch::T5B64 | Tnn5Arch::T5B3P | Tnn5Arch::T5B4P => {
                Self::new_t5b_width(arch.t5b_width(), arch, seed)
            }
        }
    }

    pub fn new_t5a(seed: u64) -> Self {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let (e, w, l1, nb) = (BORDER_D4_TOTAL, T5A_WIDTH, T5A_L1, T5_BUCKETS);
        let l1_scale = 0.5 / (w as f32).sqrt();
        Self {
            arch: Tnn5Arch::T5A,
            entries: e,
            width: w,
            l1,
            l2: 0,
            buckets: nb,
            has_dis: false,
            pair: false,
            dw_pair: false,
            globals: GLOBAL_K,
            lut: fill_uniform(e * w, 0.02, &mut s),
            lut_b: vec![0.25; w],
            dw: Vec::new(),
            dw_b: Vec::new(),
            dtab: vec![0.0; DELTA_BINS * w],
            l1_w: fill_uniform(nb * l1 * w, l1_scale, &mut s),
            l1_b: vec![0.1; nb * l1],
            l1_gw: vec![0.0; nb * l1 * GLOBAL_K],
            film_g: vec![0.0; nb * DELTA_BINS * l1],
            film_b: vec![0.0; nb * DELTA_BINS * l1],
            l2_w: Vec::new(),
            l2_b: Vec::new(),
            out_w: fill_uniform(nb * l1, 0.02, &mut s),
            out_b: vec![0.0; nb],
            dis_w: vec![0.0; nb * l1],
            dis_b: vec![0.0; nb],
        }
    }

    pub fn new_t5b(seed: u64) -> Self {
        Self::new_t5b_width(T5B_WIDTH, Tnn5Arch::T5B, seed)
    }

    pub fn new_t5b_width(w: usize, arch: Tnn5Arch, seed: u64) -> Self {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let (e, l1, l2, nb) = (BORDER_D4_TOTAL, T5B_L1, T5B_L2, T5_BUCKETS);
        let pdim = POOL_REGIONS * w;
        let l1_scale = 0.5 / (pdim as f32).sqrt();
        let (pair, gk, dwp) = match arch {
            Tnn5Arch::T5B3P => (true, crate::globals30::GLOBAL_K3, false),
            Tnn5Arch::T5B4P => (true, crate::globals30::GLOBAL_K3, true),
            _ => (false, GLOBAL_K, false),
        };
        let pdim_eff = if dwp { 2 * pdim } else { pdim };
        let l2_in = if pair { 2 * l1 } else { l1 };
        let l2_scale = 0.5 / (l2_in as f32).sqrt();
        let oi = if pair { 2 * (l1 + l2) } else { l1 + l2 };
        Self {
            arch,
            entries: e,
            width: w,
            l1,
            l2,
            buckets: nb,
            has_dis: false,
            pair,
            dw_pair: dwp,
            globals: gk,
            lut: fill_uniform(e * w, 0.02, &mut s),
            lut_b: Vec::new(),
            dw: vec![0.0; D4_RADII * w],
            dw_b: vec![0.25; w],
            dtab: vec![0.0; DELTA_BINS * pdim_eff],
            l1_w: fill_uniform(nb * l1 * pdim_eff, l1_scale, &mut s),
            l1_b: vec![0.1; nb * l1],
            l1_gw: vec![0.0; nb * l1 * gk],
            film_g: vec![0.0; nb * DELTA_BINS * l1],
            film_b: vec![0.0; nb * DELTA_BINS * l1],
            l2_w: fill_uniform(nb * l2 * l2_in, l2_scale, &mut s),
            l2_b: vec![0.1; nb * l2],
            out_w: fill_uniform(nb * oi, 0.02, &mut s),
            out_b: vec![0.0; nb],
            dis_w: vec![0.0; nb * oi],
            dis_b: vec![0.0; nb],
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let flags = u32::from(self.has_dis);
        let mut out = Vec::new();
        match self.arch {
            Tnn5Arch::T5A => {
                out.extend_from_slice(T5A_MAGIC);
                for x in [self.entries, self.width, self.l1, self.buckets] {
                    out.extend_from_slice(&(x as u32).to_le_bytes());
                }
                out.extend_from_slice(&flags.to_le_bytes());
                push_f32s(&mut out, &self.lut);
                push_f32s(&mut out, &self.lut_b);
                push_f32s(&mut out, &self.dtab);
                push_f32s(&mut out, &self.l1_w);
                push_f32s(&mut out, &self.l1_b);
                push_f32s(&mut out, &self.l1_gw);
                push_f32s(&mut out, &self.film_g);
                push_f32s(&mut out, &self.film_b);
                push_f32s(&mut out, &self.out_w);
                push_f32s(&mut out, &self.out_b);
                if self.has_dis {
                    push_f32s(&mut out, &self.dis_w);
                    push_f32s(&mut out, &self.dis_b);
                }
            }
            Tnn5Arch::T5B4P => {
                out.extend_from_slice(T5B4_MAGIC);
                for x in [self.entries, self.width, self.l1, self.l2, self.buckets] {
                    out.extend_from_slice(&(x as u32).to_le_bytes());
                }
                out.extend_from_slice(&flags.to_le_bytes());
                out.extend_from_slice(&(self.globals as u32).to_le_bytes());
                push_f32s(&mut out, &self.lut);
                push_f32s(&mut out, &self.dw);
                push_f32s(&mut out, &self.dw_b);
                push_f32s(&mut out, &self.dtab);
                push_f32s(&mut out, &self.l1_w);
                push_f32s(&mut out, &self.l1_b);
                push_f32s(&mut out, &self.l1_gw);
                push_f32s(&mut out, &self.film_g);
                push_f32s(&mut out, &self.film_b);
                push_f32s(&mut out, &self.l2_w);
                push_f32s(&mut out, &self.l2_b);
                push_f32s(&mut out, &self.out_w);
                push_f32s(&mut out, &self.out_b);
                if self.has_dis {
                    push_f32s(&mut out, &self.dis_w);
                    push_f32s(&mut out, &self.dis_b);
                }
            }
            Tnn5Arch::T5B3P => {
                out.extend_from_slice(T5B3_MAGIC);
                for x in [self.entries, self.width, self.l1, self.l2, self.buckets] {
                    out.extend_from_slice(&(x as u32).to_le_bytes());
                }
                out.extend_from_slice(&flags.to_le_bytes());
                out.extend_from_slice(&(self.globals as u32).to_le_bytes());
                push_f32s(&mut out, &self.lut);
                push_f32s(&mut out, &self.dw);
                push_f32s(&mut out, &self.dw_b);
                push_f32s(&mut out, &self.dtab);
                push_f32s(&mut out, &self.l1_w);
                push_f32s(&mut out, &self.l1_b);
                push_f32s(&mut out, &self.l1_gw);
                push_f32s(&mut out, &self.film_g);
                push_f32s(&mut out, &self.film_b);
                push_f32s(&mut out, &self.l2_w);
                push_f32s(&mut out, &self.l2_b);
                push_f32s(&mut out, &self.out_w);
                push_f32s(&mut out, &self.out_b);
                if self.has_dis {
                    push_f32s(&mut out, &self.dis_w);
                    push_f32s(&mut out, &self.dis_b);
                }
            }
            Tnn5Arch::T5B | Tnn5Arch::T5B32 | Tnn5Arch::T5B64 => {
                out.extend_from_slice(T5B_MAGIC);
                for x in [self.entries, self.width, self.l1, self.l2, self.buckets] {
                    out.extend_from_slice(&(x as u32).to_le_bytes());
                }
                out.extend_from_slice(&flags.to_le_bytes());
                push_f32s(&mut out, &self.lut);
                push_f32s(&mut out, &self.dw);
                push_f32s(&mut out, &self.dw_b);
                push_f32s(&mut out, &self.dtab);
                push_f32s(&mut out, &self.l1_w);
                push_f32s(&mut out, &self.l1_b);
                push_f32s(&mut out, &self.l1_gw);
                push_f32s(&mut out, &self.film_g);
                push_f32s(&mut out, &self.film_b);
                push_f32s(&mut out, &self.l2_w);
                push_f32s(&mut out, &self.l2_b);
                push_f32s(&mut out, &self.out_w);
                push_f32s(&mut out, &self.out_b);
                if self.has_dis {
                    push_f32s(&mut out, &self.dis_w);
                    push_f32s(&mut out, &self.dis_b);
                }
            }
        }
        out
    }

    pub fn from_bytes(d: &[u8]) -> Result<Self, String> {
        if d.len() < 24 {
            return Err("TNN5 file too short".into());
        }
        let u = |off: usize| -> u32 { u32::from_le_bytes(d[off..off + 4].try_into().unwrap()) };
        if &d[0..4] == T5A_MAGIC {
            let (entries, width, l1, buckets) = (u(4) as usize, u(8) as usize, u(12) as usize, u(16) as usize);
            let flags = u(20);
            if entries != BORDER_D4_TOTAL || width != T5A_WIDTH || l1 != T5A_L1 || buckets == 0 {
                return Err(format!("T5A1 unsupported shape: e={entries} w={width} l1={l1} b={buckets}"));
            }
            let has_dis = (flags & 1) != 0;
            let mut p = 24usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let lut_b = take_f32s(d, &mut p, width)?;
            let dtab = take_f32s(d, &mut p, DELTA_BINS * width)?;
            let l1_w = take_f32s(d, &mut p, buckets * l1 * width)?;
            let l1_b = take_f32s(d, &mut p, buckets * l1)?;
            let l1_gw = take_f32s(d, &mut p, buckets * l1 * GLOBAL_K)?;
            let film_g = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let out_w = take_f32s(d, &mut p, buckets * l1)?;
            let out_b = take_f32s(d, &mut p, buckets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, buckets * l1)? } else { vec![0.0; buckets * l1] };
            let dis_b = if has_dis { take_f32s(d, &mut p, buckets)? } else { vec![0.0; buckets] };
            if p != d.len() {
                return Err("T5A1 trailing bytes".into());
            }
            Ok(Self {
                arch: Tnn5Arch::T5A,
                entries,
                width,
                l1,
                l2: 0,
                buckets,
                has_dis,
                pair: false,
                dw_pair: false,
                globals: GLOBAL_K,
                lut,
                lut_b,
                dw: Vec::new(),
                dw_b: Vec::new(),
                dtab,
                l1_w,
                l1_b,
                l1_gw,
                film_g,
                film_b,
                l2_w: Vec::new(),
                l2_b: Vec::new(),
                out_w,
                out_b,
                dis_w,
                dis_b,
            })
        } else if &d[0..4] == T5B_MAGIC {
            if d.len() < 28 {
                return Err("T5B1 header too short".into());
            }
            let (entries, width, l1, l2, buckets) = (u(4) as usize, u(8) as usize, u(12) as usize, u(16) as usize, u(20) as usize);
            let flags = u(24);
            let arch = match width {
                T5B_WIDTH => Tnn5Arch::T5B,
                T5B32_WIDTH => Tnn5Arch::T5B32,
                T5B64_WIDTH => Tnn5Arch::T5B64,
                _ => return Err(format!("T5B1 unsupported width: {width} (expected 16, 32, or 64)")),
            };
            if entries != BORDER_D4_TOTAL || l1 != T5B_L1 || l2 != T5B_L2 || buckets == 0 {
                return Err(format!("T5B1 unsupported shape: e={entries} w={width} l1={l1} l2={l2} b={buckets}"));
            }
            let has_dis = (flags & 1) != 0;
            let pdim = POOL_REGIONS * width;
            let oi = l1 + l2;
            let mut p = 28usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let dw = take_f32s(d, &mut p, D4_RADII * width)?;
            let dw_b = take_f32s(d, &mut p, width)?;
            let dtab = take_f32s(d, &mut p, DELTA_BINS * pdim)?;
            let l1_w = take_f32s(d, &mut p, buckets * l1 * pdim)?;
            let l1_b = take_f32s(d, &mut p, buckets * l1)?;
            let l1_gw = take_f32s(d, &mut p, buckets * l1 * GLOBAL_K)?;
            let film_g = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let l2_w = take_f32s(d, &mut p, buckets * l2 * l1)?;
            let l2_b = take_f32s(d, &mut p, buckets * l2)?;
            let out_w = take_f32s(d, &mut p, buckets * oi)?;
            let out_b = take_f32s(d, &mut p, buckets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, buckets * oi)? } else { vec![0.0; buckets * oi] };
            let dis_b = if has_dis { take_f32s(d, &mut p, buckets)? } else { vec![0.0; buckets] };
            if p != d.len() {
                return Err("T5B1 trailing bytes".into());
            }
            Ok(Self {
                arch,
                entries,
                width,
                l1,
                l2,
                buckets,
                has_dis,
                pair: false,
                dw_pair: false,
                globals: GLOBAL_K,
                lut,
                lut_b: Vec::new(),
                dw,
                dw_b,
                dtab,
                l1_w,
                l1_b,
                l1_gw,
                film_g,
                film_b,
                l2_w,
                l2_b,
                out_w,
                out_b,
                dis_w,
                dis_b,
            })
        } else if &d[0..4] == T5B3_MAGIC || &d[0..4] == T5B4_MAGIC {
            if d.len() < 32 {
                return Err("T5B3 header too short".into());
            }
            let (entries, width, l1, l2, buckets) =
                (u(4) as usize, u(8) as usize, u(12) as usize, u(16) as usize, u(20) as usize);
            let flags = u(24);
            let globals = u(28) as usize;
            if entries != BORDER_D4_TOTAL
                || width != T5B32_WIDTH
                || l1 != T5B_L1
                || l2 != T5B_L2
                || buckets == 0
                || globals != crate::globals30::GLOBAL_K3
            {
                return Err(format!(
                    "T5B3 mirror supports Route A only (w32 l1=64 l2=32 K3=30): e={entries} w={width} l1={l1} l2={l2} b={buckets} g={globals}"
                ));
            }
            let has_dis = (flags & 1) != 0;
            let dw_pair = &d[0..4] == T5B4_MAGIC;
            let pdim = POOL_REGIONS * width;
            let pdim_file = if dw_pair { 2 * pdim } else { pdim };
            let oi = 2 * (l1 + l2);
            let mut p = 32usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let dw = take_f32s(d, &mut p, D4_RADII * width)?;
            let dw_b = take_f32s(d, &mut p, width)?;
            let dtab = take_f32s(d, &mut p, DELTA_BINS * pdim_file)?;
            let l1_w = take_f32s(d, &mut p, buckets * l1 * pdim_file)?;
            let l1_b = take_f32s(d, &mut p, buckets * l1)?;
            let l1_gw = take_f32s(d, &mut p, buckets * l1 * globals)?;
            let film_g = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let l2_w = take_f32s(d, &mut p, buckets * l2 * (2 * l1))?;
            let l2_b = take_f32s(d, &mut p, buckets * l2)?;
            let out_w = take_f32s(d, &mut p, buckets * oi)?;
            let out_b = take_f32s(d, &mut p, buckets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, buckets * oi)? } else { vec![0.0; buckets * oi] };
            let dis_b = if has_dis { take_f32s(d, &mut p, buckets)? } else { vec![0.0; buckets] };
            if p != d.len() {
                return Err("T5B3 trailing bytes".into());
            }
            Ok(Self {
                arch: if dw_pair { Tnn5Arch::T5B4P } else { Tnn5Arch::T5B3P },
                entries,
                width,
                l1,
                l2,
                buckets,
                has_dis,
                pair: true,
                dw_pair,
                globals,
                lut,
                lut_b: Vec::new(),
                dw,
                dw_b,
                dtab,
                l1_w,
                l1_b,
                l1_gw,
                film_g,
                film_b,
                l2_w,
                l2_b,
                out_w,
                out_b,
                dis_w,
                dis_b,
            })
        } else {
            Err("unknown TNN5 magic".into())
        }
    }

    pub fn forward_full(&self, b: &Board) -> Tnn5Fwd {
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * self.buckets / 50).min(self.buckets - 1);
        let (db_us, _, glob) = nnfeat::global_features(b);

        match self.arch {
            Tnn5Arch::T5A => {
                let mut acc = [0.0f32; T5A_WIDTH];
                acc.copy_from_slice(&self.lut_b);
                for &id in &idx {
                    let row = &self.lut[id as usize * T5A_WIDTH..(id as usize + 1) * T5A_WIDTH];
                    for (a, &r) in acc.iter_mut().zip(row) {
                        *a += r;
                    }
                }
                let drow = &self.dtab[db_us * T5A_WIDTH..(db_us + 1) * T5A_WIDTH];
                for (a, &d) in acc.iter_mut().zip(drow) {
                    *a = (*a + d).clamp(0.0, 1.0);
                }

                let mut h1 = vec![0.0f32; T5A_L1];
                let fg_off = (bucket * DELTA_BINS + db_us) * T5A_L1;
                for j in 0..T5A_L1 {
                    let r = bucket * T5A_L1 + j;
                    let row = &self.l1_w[r * T5A_WIDTH..(r + 1) * T5A_WIDTH];
                    let mut s = self.l1_b[r];
                    for k in 0..T5A_WIDTH {
                        s += row[k] * acc[k];
                    }
                    let grow = &self.l1_gw[r * GLOBAL_K..(r + 1) * GLOBAL_K];
                    for k in 0..GLOBAL_K {
                        s += grow[k] * glob[k];
                    }
                    let hc = s.clamp(0.0, 1.0);
                    h1[j] = hc + hc * self.film_g[fg_off + j] + self.film_b[fg_off + j];
                }
                let orow = &self.out_w[bucket * T5A_L1..(bucket + 1) * T5A_L1];
                let mut o = self.out_b[bucket];
                for j in 0..T5A_L1 {
                    o += orow[j] * h1[j];
                }
                Tnn5Fwd { y: o, bucket, h1, h2: Vec::new() }
            }
            Tnn5Arch::T5B | Tnn5Arch::T5B32 | Tnn5Arch::T5B64 | Tnn5Arch::T5B3P | Tnn5Arch::T5B4P => {
                let w = self.width;
                let pdim_eff0 = if self.dw_pair { 2 * POOL_REGIONS * w } else { POOL_REGIONS * w };
                let (globv, gk): (Vec<f32>, usize) = if self.pair {
                    let (_, _, g30) = crate::globals30::global_features30(b);
                    (g30.to_vec(), crate::globals30::GLOBAL_K3)
                } else {
                    (glob.to_vec(), GLOBAL_K)
                };
                let pdim = POOL_REGIONS * w;
                let mut x = vec![0.0f32; SQUARES * w];
                for sq in 0..SQUARES {
                    let id = idx[sq] as usize;
                    x[sq * w..(sq + 1) * w].copy_from_slice(&self.lut[id * w..(id + 1) * w]);
                }
                let mut pools = vec![0.0f32; pdim];
                let mut pools2 = vec![0.0f32; pdim];
                let tab = pat3::tables();
                for sq in 0..SQUARES {
                    let r0 = (sq / 7) as i32;
                    let c0 = (sq % 7) as i32;
                    let mut rad_sum = vec![0.0f32; D4_RADII * w];
                    let r_lo = (r0 - 2).max(0);
                    let r_hi = (r0 + 2).min(6);
                    let c_lo = (c0 - 2).max(0);
                    let c_hi = (c0 + 2).min(6);
                    for rr in r_lo..=r_hi {
                        for cc in c_lo..=c_hi {
                            let src = (rr * 7 + cc) as usize;
                            let dr = (rr - r0).abs();
                            let dc = (cc - c0).abs();
                            let ri = match (dr.min(dc), dr.max(dc)) {
                                (0, 0) => 0,
                                (0, 1) => 1,
                                (1, 1) => 2,
                                (0, 2) => 3,
                                (1, 2) => 4,
                                _ => 5,
                            };
                            for c in 0..w {
                                rad_sum[ri * w + c] += x[src * w + c];
                            }
                        }
                    }
                    let g = tab.sq_pool_group[sq] as usize;
                    let gs = if g < 3 { 1.0 / 8.0 } else { 1.0 / 4.0 };
                    for c in 0..w {
                        let mut m = x[sq * w + c] + self.dw_b[c];
                        for ri in 0..D4_RADII {
                            m += self.dw[ri * w + c] * rad_sum[ri * w + c];
                        }
                        let y = m.clamp(0.0, 1.0);
                        pools[c] += y * (1.0 / 16.0);
                        pools[(1 + g) * w + c] += y * gs;
                        if self.dw_pair {
                            let y2 = y * y;
                            pools2[c] += y2 * (1.0 / 16.0);
                            pools2[(1 + g) * w + c] += y2 * gs;
                        }
                    }
                }
                let mut p_in = vec![0.0f32; pdim_eff0];
                let drow = &self.dtab[db_us * pdim_eff0..(db_us + 1) * pdim_eff0];
                for k in 0..pdim {
                    p_in[k] = (pools[k] + drow[k]).clamp(0.0, 1.0);
                }
                if self.dw_pair {
                    for k in 0..pdim {
                        p_in[pdim + k] = (pools2[k] + drow[pdim + k]).clamp(0.0, 1.0);
                    }
                }
                let mut h1 = vec![0.0f32; T5B_L1];
                let fg_off = (bucket * DELTA_BINS + db_us) * T5B_L1;
                for j in 0..T5B_L1 {
                    let r = bucket * T5B_L1 + j;
                    let row = &self.l1_w[r * pdim_eff0..(r + 1) * pdim_eff0];
                    let mut s = self.l1_b[r];
                    for k in 0..pdim_eff0 {
                        s += row[k] * p_in[k];
                    }
                    let grow = &self.l1_gw[r * gk..(r + 1) * gk];
                    for k in 0..gk {
                        s += grow[k] * globv[k];
                    }
                    let hc = s.clamp(0.0, 1.0);
                    h1[j] = hc + hc * self.film_g[fg_off + j] + self.film_b[fg_off + j];
                }
                let mut h1_c = [0.0f32; T5B_L1];
                for j in 0..T5B_L1 {
                    h1_c[j] = h1[j].clamp(0.0, 1.0);
                }
                // p1: legacy reads clamped h1_c into L2; pair reads [h1_c || h1_c^2].
                let mut p1 = vec![0.0f32; if self.pair { 2 * T5B_L1 } else { T5B_L1 }];
                for j in 0..T5B_L1 {
                    p1[j] = h1_c[j];
                    if self.pair {
                        p1[T5B_L1 + j] = h1_c[j] * h1_c[j];
                    }
                }
                let l2_in = p1.len();
                let mut h2 = vec![0.0f32; T5B_L2];
                for j in 0..T5B_L2 {
                    let r = bucket * T5B_L2 + j;
                    let row = &self.l2_w[r * l2_in..(r + 1) * l2_in];
                    let mut s = self.l2_b[r];
                    for k in 0..l2_in {
                        s += row[k] * p1[k];
                    }
                    h2[j] = s.clamp(0.0, 1.0);
                }
                let oi = if self.pair { 2 * (T5B_L1 + T5B_L2) } else { T5B_L1 + T5B_L2 };
                let orow = &self.out_w[bucket * oi..(bucket + 1) * oi];
                let mut o = self.out_b[bucket];
                if self.pair {
                    // Pair output reads [h1_c || h1_c^2 || h2 || h2^2] (clamped views).
                    for j in 0..T5B_L1 {
                        o += orow[j] * h1_c[j] + orow[T5B_L1 + j] * h1_c[j] * h1_c[j];
                    }
                    for j in 0..T5B_L2 {
                        o += orow[2 * T5B_L1 + j] * h2[j]
                            + orow[2 * T5B_L1 + T5B_L2 + j] * h2[j] * h2[j];
                    }
                } else {
                    for j in 0..T5B_L1 {
                        o += orow[j] * h1[j];
                    }
                    for j in 0..T5B_L2 {
                        o += orow[T5B_L1 + j] * h2[j];
                    }
                }
                Tnn5Fwd { y: o, bucket, h1, h2 }
            }
        }
    }

    pub fn forward_y(&self, b: &Board) -> f32 {
        self.forward_full(b).y
    }

    pub fn blend_from(&mut self, src: &Self, decay: f32) {
        let blend = |a: &mut [f32], b: &[f32]| {
            for (x, &y) in a.iter_mut().zip(b) {
                *x = decay * *x + (1.0 - decay) * y;
            }
        };
        blend(&mut self.lut, &src.lut);
        blend(&mut self.lut_b, &src.lut_b);
        blend(&mut self.dw, &src.dw);
        blend(&mut self.dw_b, &src.dw_b);
        blend(&mut self.dtab, &src.dtab);
        blend(&mut self.l1_w, &src.l1_w);
        blend(&mut self.l1_b, &src.l1_b);
        blend(&mut self.l1_gw, &src.l1_gw);
        blend(&mut self.film_g, &src.film_g);
        blend(&mut self.film_b, &src.film_b);
        blend(&mut self.l2_w, &src.l2_w);
        blend(&mut self.l2_b, &src.l2_b);
        blend(&mut self.out_w, &src.out_w);
        blend(&mut self.out_b, &src.out_b);
        blend(&mut self.dis_w, &src.dis_w);
        blend(&mut self.dis_b, &src.dis_b);
    }
}

pub fn evaluate_mode(net: &Tnn5Net, val: &[Rec], threads: usize, mode: usize) -> ValStats {
    let part = (val.len() + threads - 1) / threads;
    let res: Vec<(f64, f64, usize, f64)> = std::thread::scope(|s| {
        val.chunks(part.max(1))
            .map(|ch| {
                s.spawn(move || {
                    let (mut a, mut p, mut np, mut o) = (0f64, 0f64, 0usize, 0f64);
                    for r in ch {
                        let t = target_of(r);
                        let y = net.forward_y(&mapper::board_of(r, mode));
                        let e = (1.0 / (1.0 + (-y as f64).exp()) - t.target as f64).powi(2);
                        a += e;
                        if t.proven >= 0 {
                            p += e;
                            np += 1;
                        } else {
                            o += e;
                        }
                    }
                    (a, p, np, o)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect()
    });
    let (a, p, np, o) = res.iter().fold((0.0, 0.0, 0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2, x.3 + y.3));
    let n = val.len();
    ValStats {
        rows: n,
        mse: a / n as f64,
        mse_proven: if np > 0 { p / np as f64 } else { 0.0 },
        n_proven: np,
        mse_other: o / (n - np).max(1) as f64,
    }
}

pub fn evaluate(net: &Tnn5Net, val: &[Rec], threads: usize) -> ValStats {
    evaluate_mode(net, val, threads, 0)
}

pub fn d4_modes(net: &Tnn5Net, val: &[Rec], threads: usize, rows: usize) -> Vec<f64> {
    let step = (val.len() / rows.max(1)).max(1);
    let sub: Vec<Rec> = val.iter().step_by(step).copied().collect();
    (0..8).map(|mode| evaluate_mode(net, &sub, threads, mode).mse).collect()
}

/// Function-preserving Net2Net width expansion for T5B1 (`w1 -> w2`, e.g. `32 -> 64`):
/// duplicates frontend channels (`lut`, `dw`, `dw_b`, `dtab`) and splits outgoing `l1_w`
/// weights as `w * (1 / copies + jitter)` where per-group `jitter` sums to `0`, keeping step-0
/// predictions identical (`0.0e0` delta up to float rounding) while breaking gradient symmetry.
pub fn upscale_t5b(net: &Tnn5Net, w2: usize, split_jitter: f32) -> Result<Tnn5Net, String> {
    if !net.arch.is_b() {
        return Err(format!("upscale-t5b requires T5B1 net (got {})", net.arch.name()));
    }
    let w1 = net.width;
    if w2 <= w1 || w2 % w1 != 0 {
        return Err(format!("upscale-t5b: target width {w2} must be a multiple > {w1}"));
    }
    let arch2 = match w2 {
        T5B32_WIDTH => Tnn5Arch::T5B32,
        T5B64_WIDTH => Tnn5Arch::T5B64,
        _ => return Err(format!("upscale-t5b: unsupported target width {w2} (expected 32 or 64)")),
    };
    let copies = w2 / w1;
    let expand_cols = |src: &[f32], rows: usize| -> Vec<f32> {
        let mut dst = Vec::with_capacity(rows * w2);
        for r in 0..rows {
            let row = &src[r * w1..(r + 1) * w1];
            for _ in 0..copies {
                dst.extend_from_slice(row);
            }
        }
        dst
    };

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = net.clone();
    out.arch = arch2;
    out.width = w2;
    out.lut = expand_cols(&net.lut, net.entries);
    out.dw = expand_cols(&net.dw, D4_RADII);
    out.dw_b = expand_cols(&net.dw_b, 1);

    let pdim1 = POOL_REGIONS * w1;
    let pdim2 = POOL_REGIONS * w2;
    let mut dtab = vec![0.0f32; DELTA_BINS * pdim2];
    for db in 0..DELTA_BINS {
        for reg in 0..POOL_REGIONS {
            let s = &net.dtab[db * pdim1 + reg * w1..db * pdim1 + (reg + 1) * w1];
            for k in 0..copies {
                dtab[db * pdim2 + reg * w2 + k * w1..db * pdim2 + reg * w2 + (k + 1) * w1].copy_from_slice(s);
            }
        }
    }
    out.dtab = dtab;

    let inv = 1.0f32 / copies as f32;
    let n_l1_rows = net.buckets * net.l1;
    let mut l1_w = vec![0.0f32; n_l1_rows * pdim2];
    let mut shifts = vec![0.0f32; copies];
    for r in 0..n_l1_rows {
        for reg in 0..POOL_REGIONS {
            let s = &net.l1_w[r * pdim1 + reg * w1..r * pdim1 + (reg + 1) * w1];
            for c in 0..w1 {
                let mut sum_j = 0.0f32;
                for k in 0..copies {
                    let j = rng_u64(&mut state) * split_jitter;
                    shifts[k] = j;
                    sum_j += j;
                }
                let mean_j = sum_j * inv;
                for k in 0..copies {
                    l1_w[r * pdim2 + reg * w2 + k * w1 + c] = s[c] * (inv + shifts[k] - mean_j);
                }
            }
        }
    }
    out.l1_w = l1_w;
    Ok(out)
}

/// Route-A warm-start converter: T5B1 (w32, l1=64, l2=32, globals=6) ->
/// T5B3 pair (same l1/l2, globals=30). `w_c = w_old`, `w_sq = 0` on every
/// expanded fan-in; new global columns zero. Step-0 graft quality is an
/// approximate identity (legacy unclamped-FiLM output read vs pair clamped
/// read) — measured RMS 36.8 cp / Pearson 0.981 in the engine proof bench.
/// Usage: `ti train convert5 --in <t5b1.tnn> --out <t5b3.tnn>`
/// Parity dump: hub CPU forward (f32) + hub-local int30 globals on strided
/// `.tdat` rows. TSV: idx, y_cpu, g0..g29 (int30). Companion to the engine
/// dump bench (same stride rule: row i * (total/n)).
/// Usage: `ti train parity5dump --net F.tnn --tdat F.tdat --n 2048`
pub fn run_parity5dump(args: &[String]) -> std::process::ExitCode {
    use std::io::{Read, Seek, SeekFrom};
    let f = |n: &str| crate::flag_str(args, n);
    let (Some(net_p), Some(tdat_p)) = (f("--net"), f("--tdat")) else {
        eprintln!("usage: ti train parity5dump --net F.tnn --tdat F.tdat [--n 2048]");
        return std::process::ExitCode::FAILURE;
    };
    let n_req = crate::flag_u64(args, "--n").unwrap_or(2048) as usize;
    let bytes = match std::fs::read(&net_p) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("parity5dump: {net_p}: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let net = match Tnn5Net::from_bytes(&bytes) {
        Ok(net) => net,
        Err(e) => {
            eprintln!("parity5dump: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let mut file = match std::fs::File::open(&tdat_p) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("parity5dump: {tdat_p}: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let total = (file.metadata().map(|m| m.len()).unwrap_or(0) / 48) as usize;
    let stride = (total / n_req.max(1)).max(1);
    let mut rec = [0u8; 48];
    let mut out = String::from("idx\ty_cpu");
    for k in 0..30 {
        out.push_str(&format!("\tg{k}"));
    }
    out.push('\n');
    let mut done = 0usize;
    let mut i = 0usize;
    while done < n_req && i * stride < total {
        if file.seek(SeekFrom::Start((i * stride * 48) as u64)).is_err() || file.read_exact(&mut rec).is_err() {
            break;
        }
        i += 1;
        let r = crate::data::Rec::from_bytes(&rec);
        let b = mapper::board_of(&r, 0);
        let y = net.forward_y(&b);
        let (_, _, g) = crate::globals30::global_features_int30(&b);
        out.push_str(&format!("{done}\t{y:.9}"));
        for v in g {
            out.push_str(&format!("\t{v}"));
        }
        out.push('\n');
        done += 1;
    }
    print!("{out}");
    std::process::ExitCode::SUCCESS
}

/// DW-pair graft converter: T5B3P (pair, K3=30) -> T5B4P (pair + DW-pair).
/// dtab rows widen pdim -> 2*pdim ([old | 0]); l1_w fan-in widens likewise.
/// Step-0 identical outputs by construction (zero second-half fan-in).
/// Usage: `ti train convert6 --in <t5b3p.tnn> --out <t5b4p.tnn>`
pub fn run_convert6(args: &[String]) -> std::process::ExitCode {
    let f = |n: &str| crate::flag_str(args, n);
    let (Some(inp), Some(out)) = (f("--in"), f("--out")) else {
        eprintln!("usage: ti train convert6 --in <t5b3p.tnn> --out <t5b4p.tnn>");
        return std::process::ExitCode::FAILURE;
    };
    let r: Result<(), String> = (|| {
        let bytes = std::fs::read(&inp).map_err(|e| format!("{inp}: {e}"))?;
        let src = Tnn5Net::from_bytes(&bytes)?;
        if src.arch != Tnn5Arch::T5B3P || !src.pair || src.dw_pair || src.width != T5B32_WIDTH || src.l1 != T5B_L1 || src.l2 != T5B_L2 {
            return Err(format!(
                "convert6 requires T5B3P w32 l1={} l2={} (got arch {} w{} l1={} l2={} pair={} dw_pair={})",
                T5B_L1, T5B_L2, src.arch.name(), src.width, src.l1, src.l2, src.pair, src.dw_pair
            ));
        }
        let (nb, l1) = (src.buckets, src.l1);
        let pdim = POOL_REGIONS * src.width;
        let mut dst = src.clone();
        dst.arch = Tnn5Arch::T5B4P;
        dst.dw_pair = true;
        // dtab: [DELTA_BINS][pdim] -> [DELTA_BINS][2*pdim] ([old | 0] per row)
        let mut dtab = vec![0.0f32; DELTA_BINS * 2 * pdim];
        for db in 0..DELTA_BINS {
            dtab[db * 2 * pdim..db * 2 * pdim + pdim].copy_from_slice(&src.dtab[db * pdim..(db + 1) * pdim]);
        }
        dst.dtab = dtab;
        // l1_w: fan-in pdim -> 2*pdim ([old | 0] per row)
        let mut l1w = vec![0.0f32; nb * l1 * 2 * pdim];
        for rr in 0..nb * l1 {
            l1w[rr * 2 * pdim..rr * 2 * pdim + pdim].copy_from_slice(&src.l1_w[rr * pdim..(rr + 1) * pdim]);
        }
        dst.l1_w = l1w;
        let buf = dst.to_bytes();
        let back = Tnn5Net::from_bytes(&buf)?;
        assert!(back.dw_pair && back.arch == Tnn5Arch::T5B4P && back.l1_w.len() == dst.l1_w.len());
        std::fs::write(&out, &buf).map_err(|e| format!("{out}: {e}"))?;
        println!(
            "[convert6] {} ({} B, sha256 {}) -> {} ({} B, sha256 {})",
            inp,
            bytes.len(),
            crate::hash::file_label(&inp),
            out,
            buf.len(),
            crate::hash::file_label(&out)
        );
        Ok(())
    })();
    match r {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("convert6: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

pub fn run_convert5(args: &[String]) -> std::process::ExitCode {
    let f = |n: &str| crate::flag_str(args, n);
    let (Some(inp), Some(out)) = (f("--in"), f("--out")) else {
        eprintln!("usage: ti train convert5 --in <t5b1.tnn> --out <t5b3.tnn>");
        return std::process::ExitCode::FAILURE;
    };
    let r: Result<(), String> = (|| {
        let bytes = std::fs::read(&inp).map_err(|e| format!("{inp}: {e}"))?;
        let src = Tnn5Net::from_bytes(&bytes)?;
        if src.pair || !src.arch.is_b() || src.width != T5B32_WIDTH || src.l1 != T5B_L1 || src.l2 != T5B_L2 {
            return Err(format!(
                "convert5 Route A requires T5B1 w32 l1={T5B_L1} l2={T5B_L2} (got arch {} w{} l1={} l2={} pair={})",
                src.arch.name(),
                src.width,
                src.l1,
                src.l2,
                src.pair
            ));
        }
        let (nb, l1, l2) = (src.buckets, src.l1, src.l2);
        let gk3 = crate::globals30::GLOBAL_K3;
        let mut dst = src.clone();
        dst.arch = Tnn5Arch::T5B3P;
        dst.pair = true;
        dst.globals = gk3;
        // l1_gw: 6 -> 30 cols (first 6 verbatim, rest zero; DIV3[0..6] = legacy divisors)
        let mut gw = vec![0.0f32; nb * l1 * gk3];
        for n in 0..nb * l1 {
            gw[n * gk3..n * gk3 + GLOBAL_K].copy_from_slice(&src.l1_gw[n * GLOBAL_K..(n + 1) * GLOBAL_K]);
        }
        dst.l1_gw = gw;
        // l2_w fan-in: l1 -> 2*l1 ([old | 0])
        let mut l2w = vec![0.0f32; nb * l2 * 2 * l1];
        for r in 0..nb * l2 {
            l2w[r * 2 * l1..r * 2 * l1 + l1].copy_from_slice(&src.l2_w[r * l1..(r + 1) * l1]);
        }
        dst.l2_w = l2w;
        // out/dis rows: [p1(l1) | p2(l2)] -> [p1c(l1) | 0 | p2c(l2) | 0]
        let expand = |old: &[f32]| -> Vec<f32> {
            let mut o = vec![0.0f32; nb * 2 * (l1 + l2)];
            for n in 0..nb {
                let s = n * (l1 + l2);
                let d = n * 2 * (l1 + l2);
                o[d..d + l1].copy_from_slice(&old[s..s + l1]);
                o[d + 2 * l1..d + 2 * l1 + l2].copy_from_slice(&old[s + l1..s + l1 + l2]);
            }
            o
        };
        dst.out_w = expand(&src.out_w);
        dst.dis_w = expand(&src.dis_w);
        let buf = dst.to_bytes();
        // Round-trip self-check through the mirror parser (shapes must hold).
        let back = Tnn5Net::from_bytes(&buf)?;
        assert!(back.pair && back.globals == gk3 && back.out_w.len() == dst.out_w.len());
        std::fs::write(&out, &buf).map_err(|e| format!("{out}: {e}"))?;
        println!(
            "[convert5] {} ({} B, sha256 {}) -> {} ({} B, sha256 {})",
            inp,
            bytes.len(),
            crate::hash::file_label(&inp),
            out,
            buf.len(),
            crate::hash::file_label(&out)
        );
        Ok(())
    })();
    match r {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("convert5: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

pub fn run_upscale_t5b(args: &[String]) -> std::process::ExitCode {
    let r = (|| -> Result<(), String> {
        let f = |n: &str| crate::flag_str(args, n);
        let net_p = f("--net").ok_or("--net <in.tnn> required")?;
        let out_p = f("--out").ok_or("--out <out.tnn> required")?;
        let w2 = crate::flag_u64(args, "--width").unwrap_or(T5B64_WIDTH as u64) as usize;
        let noise = crate::flag_f64(args, "--noise").unwrap_or(0.05) as f32;
        let net = Tnn5Net::from_bytes(&std::fs::read(&net_p).map_err(|e| format!("{net_p}: {e}"))?)?;
        let big = upscale_t5b(&net, w2, noise)?;
        if let Some(val_stem) = f("--val") {
            let rows = crate::flag_u64(args, "--rows").unwrap_or(20_000) as usize;
            let threads = crate::flag_u64(args, "--threads").unwrap_or(6) as usize;
            let val = crate::trainer::load_val(&mut Tdat::open(&val_stem)?, rows)?;
            let a = evaluate(&net, &val, threads);
            let b = evaluate(&big, &val, threads);
            println!(
                "[upscale-t5b] W {} -> {} (jitter {noise}); val mse on {} rows: orig {:.8} upscaled {:.8} delta {:+.2e}",
                net.width,
                w2,
                val.len(),
                a.mse,
                b.mse,
                b.mse - a.mse
            );
        }
        if let Some(parent) = std::path::Path::new(&out_p).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        std::fs::write(&out_p, big.to_bytes()).map_err(|e| e.to_string())?;
        println!(
            "[upscale-t5b] wrote {out_p} ({} B) sha256 {}",
            std::fs::metadata(&out_p).map(|m| m.len()).unwrap_or(0),
            crate::hash::file_label(&out_p)
        );
        Ok(())
    })();
    match r {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("upscale-t5b: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

pub fn refit_dis(net: &mut Tnn5Net, train: &mut Tdat, rows: usize, l2: f64) -> Result<(), String> {
    let nb = net.buckets;
    let dim = net.out_in();
    let nblk = (train.rows / BLOCK).max(1);
    let blocks = (rows / BLOCK).max(1).min(nblk);
    let mut a: Vec<Vec<Vec<f64>>> = vec![vec![vec![0f64; dim + 1]; dim + 1]; nb];
    let mut v: Vec<Vec<f64>> = vec![vec![0f64; dim + 1]; nb];
    let (mut cnt, mut sy2) = (vec![0usize; nb], vec![0f64; nb]);
    let mut buf = Vec::with_capacity(BLOCK);
    let mut used = 0usize;
    for i in 0..blocks {
        buf.clear();
        train.read_block((i * nblk / blocks) * BLOCK, BLOCK, &mut buf)?;
        for r in &buf {
            if r.cp.abs() >= (MATE - 2000.0) {
                continue;
            }
            let f = net.forward_full(&mapper::board_of(r, 0));
            let delta = ((400.0 * f.y - r.cp).abs().min(2000.0) / 400.0) as f64;
            let mut x = Vec::with_capacity(dim + 1);
            if net.pair {
                // Pair layout [h1_c || h1_c^2 || h2 || h2^2]; h2 is already clamped.
                for &t in &f.h1 {
                    x.push(t.clamp(0.0, 1.0) as f64);
                }
                for &t in &f.h1 {
                    let c = t.clamp(0.0, 1.0);
                    x.push((c * c) as f64);
                }
                x.extend(f.h2.iter().map(|&t| t as f64));
                x.extend(f.h2.iter().map(|&t| (t * t) as f64));
            } else {
                x.extend(f.h1.iter().map(|&t| t as f64));
                x.extend(f.h2.iter().map(|&t| t as f64));
            }
            x.push(1.0);
            let b = f.bucket;
            for p in 0..=dim {
                if x[p] != 0.0 {
                    for q in 0..=dim {
                        a[b][p][q] += x[p] * x[q];
                    }
                    v[b][p] += x[p] * delta;
                }
            }
            cnt[b] += 1;
            sy2[b] += delta * delta;
            used += 1;
        }
    }
    net.dis_w = vec![0f32; nb * dim];
    net.dis_b = vec![0f32; nb];
    net.has_dis = true;
    for b in 0..nb {
        if cnt[b] < 50 {
            net.dis_b[b] = 0.5;
            println!("  bucket {b:2}: only {} samples, baseline 0.5", cnt[b]);
            continue;
        }
        let w = solve(&a[b], &v[b], l2);
        for k in 0..dim {
            net.dis_w[b * dim + k] = w[k] as f32;
        }
        net.dis_b[b] = w[dim] as f32;
        let pred_err = (sy2[b] - w.iter().zip(&v[b]).map(|(x, y)| x * y).sum::<f64>()).max(0.0);
        println!(
            "  bucket {b:2}: n {:6} target rmse {:.1} cp -> fit rmse {:.1} cp",
            cnt[b],
            400.0 * (sy2[b] / cnt[b] as f64).sqrt(),
            400.0 * (pred_err / cnt[b] as f64).sqrt()
        );
    }
    println!("[export-tnn5] refit done from {used} non-proven rows across {} blocks", blocks);
    Ok(())
}

pub fn export_tnn5(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let net_path = f("--net").ok_or("--net <trained.tnn> required")?;
    let data = f("--data").ok_or("--data <stem> required")?;
    let out = f("--out").ok_or("--out <final.tnn> required")?;
    let rows = crate::flag_u64(args, "--rows").unwrap_or(200_000) as usize;
    let l2 = crate::flag_f64(args, "--l2").unwrap_or(1.0);
    let src_bytes = std::fs::read(&net_path).map_err(|e| format!("{net_path}: {e}"))?;
    let src_sha = crate::hash::short_hex(&src_bytes);
    let mut net = Tnn5Net::from_bytes(&src_bytes)?;
    let rec = crate::prov::lookup(&net_path);
    let val_dir = f("--val-dir").unwrap_or_else(|| "data/nnue/packed".into());
    let (val_stem, val_rows) = match &rec {
        Some(e) => (format!("{val_dir}/{}", e.on), e.rows),
        None if crate::has_flag(args, "--no-record") => (
            f("--val").ok_or("--no-record needs --val <stem>")?,
            crate::flag_u64(args, "--val-rows").unwrap_or(131072) as usize,
        ),
        None => {
            return Err(format!(
                "no {} line matches {net_path} (sha {src_sha}). Fetch the run dir or pass --no-record --val <stem>",
                crate::prov::RECORD
            ));
        }
    };
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let rw: Option<crate::targets::Rw> =
        crate::targets::parse_rw(f("--result-weight-phase"), f("--result-weight-buckets"))?;
    let tw = crate::flag_f64(args, "--teacher-weight").unwrap_or(0.0) as f32;
    let teacher_tnn5: Option<Tnn5Net> = match f("--teacher") {
        Some(tp) if tw > 0.0 => Some(Tnn5Net::from_bytes(&std::fs::read(&tp).map_err(|e| format!("{tp}: {e}"))?)?),
        _ => None,
    };
    let mut val = {
        let mut vf = Tdat::open(&val_stem)?;
        crate::trainer::load_val(&mut vf, val_rows)?
    };
    if rw.is_some() || teacher_tnn5.is_some() {
        let part = (val.len() / threads.max(1)).max(1);
        let t_ref = teacher_tnn5.as_ref();
        std::thread::scope(|s| {
            for ch in val.chunks_mut(part) {
                s.spawn(move || {
                    for r in ch {
                        let ty = if r.cp.abs() < crate::targets::MATE - crate::targets::MATE_BOUND_PLIES {
                            t_ref.map(|tn| tn.forward_y(&mapper::board_of(r, 0)))
                        } else {
                            None
                        };
                        *r = crate::targets::val_target_row(*r, rw, ty, tw);
                    }
                });
            }
        });
    }
    let v_src = evaluate(&net, &val, threads).mse;
    match &rec {
        Some(e) if (v_src - e.val).abs() > 2e-6 => {
            return Err(format!(
                "{net_path}: val on {val_stem} ({val_rows} rows) is {v_src:.6} != recorded {:.6} ({})",
                e.val, e.line
            ));
        }
        Some(e) => println!("[export-tnn5] provenance OK: {} | re-measured val {v_src:.6}", e.line),
        None => println!(
            "[export-tnn5] NO RECORD (--no-record): source sha {src_sha}, val {v_src:.6} on {val_stem} ({val_rows} rows)"
        ),
    }

    let mut train = Tdat::open(&data)?;
    if args.iter().any(|a| a == "--keep-dis") && net.has_dis {
        println!("[export-tnn5] --keep-dis: disagreement head kept as trained");
    } else {
        println!("[export-tnn5] refitting dis head ({}) of {net_path} on ~{rows} rows, ridge l2 {l2}", net.arch.name());
        refit_dis(&mut net, &mut train, rows, l2)?;
    }

    let m = |v: &[f32]| v.iter().fold(0f32, |a, &x| a.max(x.abs()));
    println!(
        "[export-tnn5] arch {} max|w| lut {:.3} dw {:.3} dtab {:.3} l1 {:.3} l1gw {:.3} filmg {:.3} filmb {:.3} l2 {:.3} out {:.3} dis {:.3}",
        net.arch.name(),
        m(&net.lut),
        m(&net.dw),
        m(&net.dtab),
        m(&net.l1_w),
        m(&net.l1_gw),
        m(&net.film_g),
        m(&net.film_b),
        m(&net.l2_w),
        m(&net.out_w),
        m(&net.dis_w),
    );
    if let Some(parent) = std::path::Path::new(&out).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    std::fs::write(&out, net.to_bytes()).map_err(|e| e.to_string())?;
    println!(
        "[export-tnn5] wrote {out} ({} B) sha256 {}",
        std::fs::metadata(&out).map(|x| x.len()).unwrap_or(0),
        crate::hash::file_label(&out)
    );

    // The pinned titanium rev (mainclean patch) predates the pair/DW-pair nets and
    // rejects T5B3/T5B4 files. For pair archs, skip the in-hub engine verify LOUDLY
    // (the exp engine bench is the real load/forward proof before any gate);
    // non-pair archs still fail hard on rejection.
    let eng = match Nnue::load(&out) {
        Ok(e) => Some(e),
        Err(e) if net.pair => {
            println!("[export-tnn5] WARNING: pinned titanium rev cannot load pair arch {} ({e}); engine verify SKIPPED in hub - verify {out} with the exp engine before gating", net.arch.name());
            None
        }
        Err(e) => return Err(format!("ENGINE REJECTED TNN5: {e}")),
    };
    let mut t2 = Tdat::open(&data)?;
    let mut rows_v = Vec::new();
    let nblk = (t2.rows / BLOCK).max(1);
    for i in 0..8 {
        t2.read_block((i * nblk / 8) * BLOCK + 17, 256, &mut rows_v)?;
    }
    let (mut wf, mut wq, mut wd) = (0f32, 0f32, 0i32);
    let dim = net.out_in();
    for r in &rows_v {
        let Some(eng) = eng.as_ref() else { break };
        let b = mapper::board_of(r, 0);
        let fw = net.forward_full(&b);
        wf = wf.max((fw.y - eng.forward_f32(&b, 0.0)).abs());
        let (cp, dis) = eng.eval_with_dis(&b, 0);
        wq = wq.max((400.0 * fw.y - cp as f32).abs());
        let row = &net.dis_w[fw.bucket * dim..(fw.bucket + 1) * dim];
        // Pair nets: dis features are [h1_c || h1_c^2 || h2 || h2^2] (h2 already clamped).
        let feat: Vec<f32> = if net.pair {
            let mut v = Vec::with_capacity(dim);
            for &t in &fw.h1 {
                v.push(t.clamp(0.0, 1.0));
            }
            for &t in &fw.h1 {
                let c = t.clamp(0.0, 1.0);
                v.push(c * c);
            }
            v.extend(fw.h2.iter().cloned());
            v.extend(fw.h2.iter().map(|&t| t * t));
            v
        } else {
            fw.h1.iter().chain(fw.h2.iter()).cloned().collect()
        };
        let d: f32 = row.iter().zip(feat.iter()).map(|(a, b)| a * b).sum::<f32>() + net.dis_b[fw.bucket];
        let want = ((400.0 * d.max(0.0)).round() as i32).clamp(0, 30000);
        wd = wd.max((want - dis).abs());
    }
    if eng.is_some() {
        println!(
            "[export-tnn5] ENGINE LOADS IT. {} rows: hub vs engine f32 max {:.1e}; quantised eval vs f32 max {:.1} cp; dis head hub vs engine max {} cp",
            rows_v.len(),
            wf,
            wq,
            wd
        );
    } else {
        println!("[export-tnn5] ENGINE VERIFY SKIPPED (pair arch, pinned titanium rev) - exp-engine load proof required before gating");
    }
    if wf > 1e-3 {
        return Err("hub forward != engine f32 forward on the exported TNN5 file".into());
    }
    let v_out = evaluate(&net, &val, threads).mse;
    println!("[export-tnn5] val {v_src:.6} -> {v_out:.6}");
    crate::prov::write_prov(
        &out,
        &[
            ("out_sha", crate::hash::file_label(&out)),
            ("source", net_path),
            ("source_sha", src_sha),
            ("record", rec.as_ref().map(|e| e.line.clone()).unwrap_or_else(|| "NONE (--no-record)".into())),
            ("val", format!("{val_stem} rows {val_rows}")),
            ("val_source", format!("{v_src:.6}")),
            ("val_out", format!("{v_out:.6}")),
            ("calibrate", "false".into()),
            ("hub", env!("CARGO_PKG_VERSION").into()),
        ],
    )?;
    println!("[export-tnn5] wrote {out}.prov");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use titanium::tnn5::Tnn5;

    fn sample_boards() -> Vec<Board> {
        let mut out = vec![Board::start()];
        let mut s = 0x517cc1b7_27220a95u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mask49 = (1u64 << 49) - 1;
        for i in 0..32 {
            let a = next() & mask49;
            let b = next() & mask49 & !a;
            if a != 0 && b != 0 {
                out.push(Board::from_occ(a, b, 0, (i & 1) as u8));
            }
        }
        out
    }

    fn perturb(net: &mut Tnn5Net) {
        for (i, x) in net.lut.iter_mut().enumerate() {
            *x += ((i % 7) as f32 - 3.0) * 0.01;
        }
        for (i, x) in net.dw.iter_mut().enumerate() {
            *x = ((i % 5) as f32 - 2.0) * 0.08;
        }
        for (i, x) in net.dtab.iter_mut().enumerate() {
            *x = ((i % 9) as f32 - 4.0) * 0.03;
        }
        for (i, x) in net.l1_gw.iter_mut().enumerate() {
            *x = ((i % 7) as f32 - 3.0) * 0.04;
        }
        for (i, x) in net.film_g.iter_mut().enumerate() {
            *x = ((i % 5) as f32 - 2.0) * 0.05;
        }
        for (i, x) in net.film_b.iter_mut().enumerate() {
            *x = ((i % 3) as f32 - 1.0) * 0.04;
        }
        for (i, x) in net.dis_w.iter_mut().enumerate() {
            *x = ((i % 11) as f32 - 5.0) * 0.02;
        }
        for (i, x) in net.dis_b.iter_mut().enumerate() {
            *x = 0.25 + (i % 3) as f32 * 0.05;
        }
        net.has_dis = true;
    }

    #[test]
    fn t5a_and_t5b_bytes_roundtrip_and_engine_f32_parity() {
        let boards = sample_boards();
        for arch in [Tnn5Arch::T5A, Tnn5Arch::T5B] {
            for do_perturb in [false, true] {
                let mut net = Tnn5Net::new(arch, 17);
                if do_perturb {
                    perturb(&mut net);
                }
                let bytes = net.to_bytes();
                assert!(Tnn5::is_tnn5_magic(&bytes));
                let rt = Tnn5Net::from_bytes(&bytes).expect("from_bytes");
                assert_eq!(rt.to_bytes(), bytes);
                let eng = Tnn5::parse(&bytes).expect("engine parse");
                for b in &boards {
                    let fw = net.forward_full(b);
                    let ey = eng.forward_f32(b);
                    assert!(
                        (fw.y - ey).abs() < 1e-5,
                        "arch {:?} perturb {} hub={} eng={}",
                        arch,
                        do_perturb,
                        fw.y,
                        ey
                    );
                    let (_, dis) = eng.forward_with_dis(b);
                    assert!(dis >= 0);
                }
            }
        }
    }

    #[test]
    fn t5a_and_t5b_dis_refit_smoke() {
        for arch in [Tnn5Arch::T5A, Tnn5Arch::T5B] {
            let mut net = Tnn5Net::new(arch, 29);
            perturb(&mut net);
            net.has_dis = true;
            let bytes = net.to_bytes();
            let eng = Tnn5::parse(&bytes).expect("engine parse");
            let b = Board::start();
            let fw = net.forward_full(&b);
            let (_, dis) = eng.forward_with_dis(&b);
            let dim = net.out_in();
            let row = &net.dis_w[fw.bucket * dim..(fw.bucket + 1) * dim];
            let d: f32 = row
                .iter()
                .zip(fw.h1.iter().chain(fw.h2.iter()))
                .map(|(a, b)| a * b)
                .sum::<f32>()
                + net.dis_b[fw.bucket];
            let want = ((400.0 * d.max(0.0)).round() as i32).clamp(0, 30000);
            assert!((want - dis).abs() <= 20, "arch {:?} want={} dis={}", arch, want, dis);
        }
    }

    #[test]
    fn t5b32_and_t5b64_roundtrip_and_upscale_parity() {
        let boards = sample_boards();
        for arch in [Tnn5Arch::T5B32, Tnn5Arch::T5B64] {
            let mut net = Tnn5Net::new(arch, 31);
            perturb(&mut net);
            let bytes = net.to_bytes();
            let rt = Tnn5Net::from_bytes(&bytes).expect("from_bytes");
            assert_eq!(rt.width, arch.t5b_width());
            assert_eq!(rt.to_bytes(), bytes);
            for b in &boards {
                assert!((net.forward_y(b) - rt.forward_y(b)).abs() < 1e-6);
            }
        }

        let mut base = Tnn5Net::new(Tnn5Arch::T5B32, 41);
        perturb(&mut base);
        let big = upscale_t5b(&base, 64, 0.05).expect("upscale 32->64");
        assert_eq!(big.arch, Tnn5Arch::T5B64);
        assert_eq!(big.width, 64);
        let mut same = true;
        for (a, b) in big.l1_w[..32].iter().zip(&big.l1_w[32..64]) {
            if (a - b).abs() > 1e-6 {
                same = false;
                break;
            }
        }
        assert!(!same, "upscale_t5b must break channel symmetry in l1_w");
        for b in &boards {
            let dy = (base.forward_y(b) - big.forward_y(b)).abs();
            assert!(dy < 1e-5, "step-0 Net2Net parity mismatch: dy={dy}");
        }
    }
}
