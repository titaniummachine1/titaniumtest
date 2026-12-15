//! `ti data pack`: v9 npz -> fixed-record `.tdat` (+ `.kata`, `.aux` so nothing is lost) + manifest.
//! Streams every column through its own deflate reader; memory stays at a few chunks.
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::process::ExitCode;

use flate2::read::DeflateDecoder;

pub const REC: usize = 48;
pub const KATA_REC: usize = 16;
pub const AUX_REC: usize = 12;

/// One `.tdat` record, decoded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rec {
    pub occ0: u64,
    pub occ1: u64,
    pub outcome: f32,
    pub cp: f32,
    pub wsum: f32,
    pub p3: f32,
    pub cp5k: f32,
    pub zx: i32,
    pub stm: u8,
    pub teacher_kind: u8,
    pub proof_kind: u8,
    pub relabel_src: u8,
    pub ti_clash: u8,
    /// Packed 12-bit moves in bytes 45..47 (D2373 schema): 0 = unset (legacy zero-filled),
    /// clone(d) = (62<<6)|d, jump(o,d) = (o<<6)|d, pass = 0xFFF. See pack12/unpack12.
    pub best_mv: u16,
    pub played_mv: u16,
}

/// Pack a move into 12 bits: clone = (62<<6)|to, jump = (from<<6)|to, pass = 0xFFF, unset sentinel caller-side = 0.
pub fn pack12(from: i16, to: u8, is_clone: bool, is_pass: bool) -> u16 {
    if is_pass {
        return 0xFFF;
    }
    if is_clone {
        return ((62u16) << 6) | to as u16;
    }
    (((from.max(0) as u16) << 6) | to as u16) & 0xFFF
}

/// Unpack 12-bit move: (from or -1 for clone, to, is_clone, is_pass). 0 = unset.
pub fn unpack12(p: u16) -> (i16, u8, bool, bool) {
    if p == 0 {
        return (-2, 0, false, false);
    }
    if p == 0xFFF {
        return (63, 63, false, true);
    }
    let from = (p >> 6) as i16;
    let to = (p & 63) as u8;
    if from == 62 {
        (-1, to, true, false)
    } else {
        (from, to, false, false)
    }
}

/// Pack a UAI move token ("g1f3" / "0000") into 12 bits; "" -> 0 (unset).
pub fn pack_uai12(tok: &str) -> u16 {
    let b = tok.as_bytes();
    if b.len() < 4 || tok == "0000" {
        return if tok == "0000" { 0xFFF } else { 0 };
    }
    let sq = |c: u8, r: u8| -> i32 { ((r - b'1') as i32) * 7 + (c - b'a') as i32 };
    let (f, t) = (sq(b[0], b[1]), sq(b[2], b[3]));
    if !(0..49).contains(&f) || !(0..49).contains(&t) {
        return 0;
    }
    let (fr, fc) = (f / 7, f % 7);
    let (tr, tc) = (t / 7, t % 7);
    let cheb = (fr - tr).abs().max(fc - tc).abs();
    pack12(f as i16, t as u8, cheb == 1, false)
}

impl Rec {
    pub fn to_bytes(&self) -> [u8; REC] {
        let mut b = [0u8; REC];
        b[0..8].copy_from_slice(&self.occ0.to_le_bytes());
        b[8..16].copy_from_slice(&self.occ1.to_le_bytes());
        b[16..20].copy_from_slice(&self.outcome.to_le_bytes());
        b[20..24].copy_from_slice(&self.cp.to_le_bytes());
        b[24..28].copy_from_slice(&self.wsum.to_le_bytes());
        b[28..32].copy_from_slice(&self.p3.to_le_bytes());
        b[32..36].copy_from_slice(&self.cp5k.to_le_bytes());
        b[36..40].copy_from_slice(&self.zx.to_le_bytes());
        b[40] = self.stm;
        b[41] = self.teacher_kind;
        b[42] = self.proof_kind;
        b[43] = self.relabel_src;
        b[44] = self.ti_clash;
        let moves24 = self.best_mv as u32 | ((self.played_mv as u32) << 12);
        b[45] = (moves24 & 0xFF) as u8;
        b[46] = ((moves24 >> 8) & 0xFF) as u8;
        b[47] = ((moves24 >> 16) & 0xFF) as u8;
        b
    }
    pub fn from_bytes(b: &[u8]) -> Rec {
        let u = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let f = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        Rec {
            occ0: u(0),
            occ1: u(8),
            outcome: f(16),
            cp: f(20),
            wsum: f(24),
            p3: f(28),
            cp5k: f(32),
            zx: i32::from_le_bytes(b[36..40].try_into().unwrap()),
            stm: b[40],
            teacher_kind: b[41],
            proof_kind: b[42],
            relabel_src: b[43],
            ti_clash: b[44],
            best_mv: (u32::from_le_bytes([b[45], b[46], b[47], 0]) & 0xFFF) as u16,
            played_mv: ((u32::from_le_bytes([b[45], b[46], b[47], 0]) >> 12) & 0xFFF) as u16,
        }
    }
}

struct ZipEntry {
    name: String,
    method: u16,
    csize: u64,
    lho: u64,
}

fn rd_u16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}
fn rd_u32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn rd_u64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

fn zip_entries(path: &str) -> Result<Vec<ZipEntry>, String> {
    let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let len = f.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
    let tail_n = len.min(1 << 16) as usize;
    f.seek(SeekFrom::Start(len - tail_n as u64)).map_err(|e| e.to_string())?;
    let mut tail = vec![0u8; tail_n];
    f.read_exact(&mut tail).map_err(|e| e.to_string())?;
    let eocd = (0..=tail_n.saturating_sub(22))
        .rev()
        .find(|&i| rd_u32(&tail, i) == 0x0605_4b50)
        .ok_or("zip: no end-of-central-directory")?;
    let mut count = rd_u16(&tail, eocd + 10) as u64;
    let mut cd_off = rd_u32(&tail, eocd + 16) as u64;
    if cd_off == 0xFFFF_FFFF || count == 0xFFFF {
        let loc = (0..eocd).rev().find(|&i| rd_u32(&tail, i) == 0x0706_4b50).ok_or("zip64 locator missing")?;
        let z64 = rd_u64(&tail, loc + 8);
        f.seek(SeekFrom::Start(z64)).map_err(|e| e.to_string())?;
        let mut h = [0u8; 56];
        f.read_exact(&mut h).map_err(|e| e.to_string())?;
        if rd_u32(&h, 0) != 0x0606_4b50 {
            return Err("zip64 eocd bad".into());
        }
        count = rd_u64(&h, 32);
        cd_off = rd_u64(&h, 48);
    }
    f.seek(SeekFrom::Start(cd_off)).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for _ in 0..count {
        let mut h = [0u8; 46];
        f.read_exact(&mut h).map_err(|e| e.to_string())?;
        if rd_u32(&h, 0) != 0x0201_4b50 {
            return Err("zip: bad central header".into());
        }
        let method = rd_u16(&h, 10);
        let mut csize = rd_u32(&h, 20) as u64;
        let mut usize_ = rd_u32(&h, 24) as u64;
        let (nl, el, cl) = (rd_u16(&h, 28) as usize, rd_u16(&h, 30) as usize, rd_u16(&h, 32) as usize);
        let mut lho = rd_u32(&h, 42) as u64;
        let mut name = vec![0u8; nl];
        f.read_exact(&mut name).map_err(|e| e.to_string())?;
        let mut extra = vec![0u8; el];
        f.read_exact(&mut extra).map_err(|e| e.to_string())?;
        let mut skip = vec![0u8; cl];
        f.read_exact(&mut skip).map_err(|e| e.to_string())?;
        let mut p = 0;
        while p + 4 <= extra.len() {
            let (id, sz) = (rd_u16(&extra, p), rd_u16(&extra, p + 2) as usize);
            if id == 1 {
                let mut q = p + 4;
                if usize_ == 0xFFFF_FFFF {
                    usize_ = rd_u64(&extra, q);
                    q += 8;
                }
                if csize == 0xFFFF_FFFF {
                    csize = rd_u64(&extra, q);
                    q += 8;
                }
                if lho == 0xFFFF_FFFF {
                    lho = rd_u64(&extra, q);
                }
            }
            p += 4 + sz;
        }
        let _ = usize_;
        out.push(ZipEntry { name: String::from_utf8_lossy(&name).into_owned(), method, csize, lho });
    }
    Ok(out)
}

/// Streaming reader of one `.npy` column inside the npz.
pub struct Col {
    rd: Box<dyn Read>,
    pub rows: usize,
    pub width: usize,
    pub elem: usize,
}

fn open_col(path: &str, e: &ZipEntry) -> Result<Col, String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(e.lho)).map_err(|e| e.to_string())?;
    let mut lh = [0u8; 30];
    f.read_exact(&mut lh).map_err(|e| e.to_string())?;
    if rd_u32(&lh, 0) != 0x0403_4b50 {
        return Err("zip: bad local header".into());
    }
    let data = e.lho + 30 + rd_u16(&lh, 26) as u64 + rd_u16(&lh, 28) as u64;
    f.seek(SeekFrom::Start(data)).map_err(|e| e.to_string())?;
    let raw = BufReader::with_capacity(1 << 20, f).take(e.csize);
    let mut rd: Box<dyn Read> = match e.method {
        0 => Box::new(raw),
        8 => Box::new(DeflateDecoder::new(raw)),
        m => return Err(format!("zip method {m}")),
    };
    let mut m = [0u8; 10];
    rd.read_exact(&mut m).map_err(|e| e.to_string())?;
    if &m[0..6] != b"\x93NUMPY" {
        return Err(format!("{}: not npy", e.name));
    }
    if m[6] != 1 {
        return Err("npy v2+ unsupported".into());
    }
    let hl = rd_u16(&m, 8) as usize;
    let mut hdr = vec![0u8; hl];
    rd.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    let h = String::from_utf8_lossy(&hdr).into_owned();
    if h.contains("'fortran_order': True") {
        return Err("fortran order unsupported".into());
    }
    let descr = h.split("'descr':").nth(1).and_then(|s| s.split('\'').nth(1)).ok_or("no descr")?;
    let elem = match descr {
        "<u8" | "<i8" => 8,
        "<f4" | "<i4" | "<u4" => 4,
        "<f2" | "<i2" | "<u2" => 2,
        "|u1" | "|i1" => 1,
        d => return Err(format!("dtype {d}")),
    };
    let shape = h
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split('(').nth(1))
        .and_then(|s| s.split(')').next())
        .ok_or("no shape")?;
    let dims: Vec<usize> = shape.split(',').filter_map(|t| t.trim().parse().ok()).collect();
    let rows = *dims.first().ok_or("empty shape")?;
    // D517: N-d arrays (Kata tdata: binaryInputNCHWPacked N x 22 x 7, policyTargetsNCMove N x 2 x 50): width = product of the rest
    let width = dims[1..].iter().product::<usize>().max(1);
    Ok(Col { rd, rows, width, elem })
}

impl Col {
    fn row_bytes(&self) -> usize {
        self.width * self.elem
    }
    pub fn read(&mut self, n: usize, buf: &mut Vec<u8>) -> Result<(), String> {
        buf.resize(n * self.row_bytes(), 0);
        self.rd.read_exact(buf).map_err(|e| e.to_string())
    }
}

pub struct Npz {
    path: String,
    entries: Vec<ZipEntry>,
}

impl Npz {
    pub fn open(path: &str) -> Result<Npz, String> {
        Ok(Npz { path: path.to_string(), entries: zip_entries(path)? })
    }
    pub fn col(&self, key: &str) -> Result<Col, String> {
        let want = format!("{key}.npy");
        // D517: KataGo tdata names its members without the .npy suffix
        let e = self.entries.iter().find(|e| e.name == want || e.name == key).ok_or(format!("column {key} missing"))?;
        open_col(&self.path, e)
    }
}

const CHUNK: usize = 1 << 18;

fn wsum_u8(b: &[u8]) -> u64 {
    b.iter().fold(0u64, |a, &x| a.wrapping_add(x as u64))
}
fn wsum_u64(b: &[u8]) -> u64 {
    b.chunks_exact(8).fold(0u64, |a, c| a.wrapping_add(u64::from_le_bytes(c.try_into().unwrap())))
}
fn wsum_u32(b: &[u8]) -> u64 {
    b.chunks_exact(4).fold(0u64, |a, c| a.wrapping_add(u32::from_le_bytes(c.try_into().unwrap()) as u64))
}

/// Column order after occ0/occ1; indexes into `bufs`.
const NAMES: [&str; 16] = [
    "outcome_p", "titanium_cp", "wsum", "teacher_p3", "titanium_cp_5k", "zx_score", // 0..6 (4 B each)
    "stm", "teacher_kind", "proof_kind", "relabel_src", "ti_clash", // 6..11 (1 B each)
    "kata_td_win", "kata_td_draw", // 11,12 (8 B per row)
    "titanium_cp_old", "titanium_cp_v8", "zx_nodes", // 13..16 (4 B each)
];

/// Pack one npz. Returns (rows, manifest json). `wrapping_sums` are per-column sums mod 2^64 so a
/// reader can prove the pack equals the source (python: `int(col.astype(np.uint64).sum())` per dtype view).
pub fn pack(npz_path: &str, out_stem: &str) -> Result<(usize, String), String> {
    let z = Npz::open(npz_path)?;
    let mut c_occ0 = z.col("occ0")?;
    let mut c_occ1 = z.col("occ1")?;
    let rows = c_occ0.rows;
    let mut cols: Vec<Col> = Vec::new();
    for n in NAMES {
        let c = z.col(n)?;
        if c.rows != rows {
            return Err(format!("{n}: {} rows != {rows}", c.rows));
        }
        cols.push(c);
    }
    let mk = |ext: &str| -> Result<BufWriter<File>, String> {
        Ok(BufWriter::new(File::create(format!("{out_stem}.{ext}")).map_err(|e| e.to_string())?))
    };
    let (mut w_t, mut w_k, mut w_a) = (mk("tdat")?, mk("kata")?, mk("aux")?);
    let mut sums = [0u64; 18];
    let (mut b0, mut b1) = (Vec::new(), Vec::new());
    let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); cols.len()];
    let mut done = 0;
    while done < rows {
        let n = CHUNK.min(rows - done);
        c_occ0.read(n, &mut b0)?;
        c_occ1.read(n, &mut b1)?;
        for (c, b) in cols.iter_mut().zip(bufs.iter_mut()) {
            c.read(n, b)?;
        }
        sums[0] = sums[0].wrapping_add(wsum_u64(&b0));
        sums[1] = sums[1].wrapping_add(wsum_u64(&b1));
        for k in (0..6).chain(13..16) {
            sums[2 + k] = sums[2 + k].wrapping_add(wsum_u32(&bufs[k]));
        }
        for k in 6..11 {
            sums[2 + k] = sums[2 + k].wrapping_add(wsum_u8(&bufs[k]));
        }
        for i in 0..n {
            let f4 = |k: usize| f32::from_le_bytes(bufs[k][i * 4..i * 4 + 4].try_into().unwrap());
            let r = Rec {
                occ0: u64::from_le_bytes(b0[i * 8..i * 8 + 8].try_into().unwrap()),
                occ1: u64::from_le_bytes(b1[i * 8..i * 8 + 8].try_into().unwrap()),
                outcome: f4(0),
                cp: f4(1),
                wsum: f4(2),
                p3: f4(3),
                cp5k: f4(4),
                zx: i32::from_le_bytes(bufs[5][i * 4..i * 4 + 4].try_into().unwrap()),
                stm: bufs[6][i],
                teacher_kind: bufs[7][i],
                proof_kind: bufs[8][i],
                relabel_src: bufs[9][i],
                ti_clash: bufs[10][i],
                best_mv: 0,
                played_mv: 0,
            };
            w_t.write_all(&r.to_bytes()).map_err(|e| e.to_string())?;
            w_k.write_all(&bufs[11][i * 8..i * 8 + 8]).map_err(|e| e.to_string())?;
            w_k.write_all(&bufs[12][i * 8..i * 8 + 8]).map_err(|e| e.to_string())?;
            for k in 13..16 {
                w_a.write_all(&bufs[k][i * 4..i * 4 + 4]).map_err(|e| e.to_string())?;
            }
        }
        done += n;
    }
    for w in [&mut w_t, &mut w_k, &mut w_a] {
        w.flush().map_err(|e| e.to_string())?;
    }
    let mut keys: Vec<&str> = vec!["occ0", "occ1"];
    keys.extend(NAMES.iter());
    let body: Vec<String> = keys
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 13 && *i != 14)
        .map(|(i, k)| format!("\"{k}\":{}", sums[i]))
        .collect();
    let json = format!(
        "{{\"src\":\"{}\",\"rows\":{rows},\"rec\":{REC},\"kata_rec\":{KATA_REC},\"aux_rec\":{AUX_REC},\"wrapping_sums\":{{{}}}}}",
        npz_path.replace('\\', "/"),
        body.join(",")
    );
    std::fs::write(format!("{out_stem}.manifest.json"), &json).map_err(|e| e.to_string())?;
    Ok((rows, json))
}

pub fn run_data(args: &[String]) -> ExitCode {
    match args.first().map(String::as_str) {
        Some("pack") => {
            let (Some(src), Some(out)) = (crate::flag_str(args, "--npz"), crate::flag_str(args, "--out")) else {
                eprintln!("usage: ti data pack --npz <v9.npz> --out <stem>   (writes stem.tdat/.kata/.aux/.manifest.json)");
                return ExitCode::FAILURE;
            };
            let t = std::time::Instant::now();
            match pack(&src, &out) {
                Ok((rows, json)) => {
                    println!("packed {rows} rows in {:.1}s -> {out}.tdat ({} B)", t.elapsed().as_secs_f64(), rows * REC);
                    println!("{json}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("data pack: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("check-targets") => crate::targets::run_check(args),
        Some("check-leak") => crate::leak::run_check(args),
        Some("stats") => run_stats(args),
        Some("sample") => run_sample(args),
        Some("mix") => run_mix(args),
        Some("chains") => crate::gamedata::run_chains(args),
        Some("lambda") => crate::gamedata::run_lambda(args),
        Some("proof-wdl") => crate::gamedata::run_proof_wdl(args),
        Some("diff") => crate::gamedata::run_diff(args),
        Some("patch") => crate::gamedata::run_patch(args),
        Some("proof-upgrade") => crate::gamedata::run_proof_upgrade(args),
        Some("ltc-merge") => crate::gamedata::run_ltc_merge(args),
        Some("keys") => crate::gamedata::run_keys(args),
        Some("proof-check") => crate::gamedata::run_proof_check(args),
        Some("chain-audit") => crate::gamedata::run_chain_audit(args),
        Some("pack-games") => crate::gamedata::run_pack_games(args),
        Some("games-stat") => crate::gamedata::run_games_stat(args),
        Some("games-tdat") => crate::gamedata::run_games_tdat(args),
        Some("append") => crate::gamedata::run_append(args),
        Some("split") => crate::gamedata::run_split(args),
        Some("fp") => crate::gamedata::run_fp(args),
        Some("bestmove") => crate::gamedata::run_bestmove(args),
        Some("stitch") => crate::gamedata::run_stitch(args),
        Some("queue-relabel") => crate::gamedata::run_queue_relabel(args),
        Some("gen-best") => crate::genbest::run(args),
        Some("slice-policy") => crate::slicepol::run_slice_policy(args),
        Some("split-targets") => crate::gamedata::run_split_targets(args),
        Some("compact-d4") => crate::gamedata::run_compact_d4(args),
        Some("kata-book") => run_kata_book(args),
        Some("extract-proven") => run_extract_proven(args),
        _ => {
            eprintln!("usage: ti data <pack|sample|mix|stats|kata-book|extract-proven|check-targets|check-leak|chains|lambda|chain-audit|pack-games|games-stat|games-tdat|ltc-merge|bestmove|slice-policy> ...");
            ExitCode::FAILURE
        }
    }
}

pub fn write_tdat_and_manifest(out_stem: &str, src_desc: &str, recs: &[Rec]) -> Result<(), String> {
    if let Some(parent) = std::path::Path::new(out_stem).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let tmp = format!("{out_stem}.tdat.tmp");
    {
        let f = File::create(&tmp).map_err(|e| format!("{tmp}: {e}"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for r in recs {
            w.write_all(&r.to_bytes()).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    let final_p = format!("{out_stem}.tdat");
    std::fs::rename(&tmp, &final_p).map_err(|e| format!("rename {tmp} -> {final_p}: {e}"))?;
    write_tdat_manifest(out_stem, src_desc, recs.len())
}

pub fn write_tdat_manifest(out_stem: &str, src_desc: &str, rows: usize) -> Result<(), String> {
    let json = format!(
        "{{\"src\":{},\"rows\":{rows},\"rec\":{REC}}}",
        crate::json_str(src_desc)
    );
    std::fs::write(format!("{out_stem}.manifest.json"), json).map_err(|e| e.to_string())
}

fn split_input_spec(s: &str) -> (&str, Option<usize>) {
    if let Some((head, tail)) = s.rsplit_once(':') {
        if !head.is_empty() && !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(n) = tail.parse::<usize>() {
                return (head, Some(n));
            }
        }
    }
    (s, None)
}

/// `ti data sample --data <stem> --out <out_stem> [--rows N] [--empties-min E] [--empties-max E] [--force]`
pub fn run_sample(args: &[String]) -> ExitCode {
    let Some(data) = crate::flag_str(args, "--data") else {
        eprintln!("usage: ti data sample --data <stem> --out <out_stem> [--rows N] [--empties-min E] [--empties-max E] [--force]");
        return ExitCode::FAILURE;
    };
    let Some(out_stem) = crate::flag_str(args, "--out") else {
        eprintln!("usage: ti data sample --data <stem> --out <out_stem> ...");
        return ExitCode::FAILURE;
    };
    let force = crate::has_flag(args, "--force");
    let out_tdat = format!("{out_stem}.tdat");
    if !force && std::path::Path::new(&out_tdat).exists() {
        eprintln!("data sample: {out_tdat} already exists (pass --force to overwrite)");
        return ExitCode::FAILURE;
    }
    let emin = crate::flag_u64(args, "--empties-min").unwrap_or(0) as u32;
    let emax = crate::flag_u64(args, "--empties-max").unwrap_or(49) as u32;
    if emin > emax || emax > 49 {
        eprintln!("data sample: invalid empties range {emin}..={emax}");
        return ExitCode::FAILURE;
    }
    let mut t = match crate::trainer::Tdat::open(&data) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("data sample: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(parent) = std::path::Path::new(&out_stem).parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("data sample: mkdir: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    let req_rows = crate::flag_u64(args, "--rows").map(|v| v as usize);
    let tmp = format!("{out_stem}.tdat.tmp");
    let mut w = BufWriter::with_capacity(1 << 20, match File::create(&tmp) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("data sample: create {tmp}: {e}");
            return ExitCode::FAILURE;
        }
    });
    let t0 = std::time::Instant::now();
    let mut written = 0usize;
    let mut buf = Vec::with_capacity(1 << 16);

    if emin == 0 && emax == 49 {
        let want = req_rows.unwrap_or(1_228_800).min(t.rows);
        const BLK: usize = 1024;
        if want < t.rows && t.rows >= BLK && want >= BLK {
            let nblk = t.rows / BLK;
            let blocks = (want / BLK).max(1).min(nblk);
            for i in 0..blocks {
                buf.clear();
                let start = (i * nblk / blocks) * BLK;
                if let Err(e) = t.read_block(start, BLK, &mut buf) {
                    eprintln!("data sample: read: {e}");
                    return ExitCode::FAILURE;
                }
                for r in &buf {
                    if let Err(e) = w.write_all(&r.to_bytes()) {
                        eprintln!("data sample: write: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                written += buf.len();
            }
        } else {
            let mut s = 0usize;
            let mut picked = 0usize;
            while s < t.rows && picked < want {
                buf.clear();
                if let Err(e) = t.read_block(s, 1 << 16, &mut buf) {
                    eprintln!("data sample: read: {e}");
                    return ExitCode::FAILURE;
                }
                for r in &buf {
                    let row_idx = s;
                    s += 1;
                    let target_idx = ((picked as u128 * t.rows as u128) / want.max(1) as u128) as usize;
                    if row_idx == target_idx {
                        if let Err(e) = w.write_all(&r.to_bytes()) {
                            eprintln!("data sample: write: {e}");
                            return ExitCode::FAILURE;
                        }
                        written += 1;
                        picked += 1;
                        if picked >= want {
                            break;
                        }
                    }
                }
            }
        }
    } else {
        // Pass 1: count matches in range emin..=emax
        let mut matches = 0usize;
        let mut s = 0usize;
        while s < t.rows {
            buf.clear();
            if let Err(e) = t.read_block(s, 1 << 16, &mut buf) {
                eprintln!("data sample: scan: {e}");
                return ExitCode::FAILURE;
            }
            s += buf.len();
            for r in &buf {
                let ne = crate::mapper::board_of(r, 0).empty().count_ones();
                if ne >= emin && ne <= emax {
                    matches += 1;
                }
            }
        }
        let want = req_rows.map(|v| v.min(matches)).unwrap_or(matches);
        if matches == 0 || want == 0 {
            eprintln!("data sample: 0 rows matched empties {emin}..={emax}");
            let _ = std::fs::remove_file(&tmp);
            return ExitCode::FAILURE;
        }
        // Pass 2: deterministic strided pick over matching rows
        let mut t2 = crate::trainer::Tdat::open(&data).unwrap();
        s = 0;
        let mut seen = 0usize;
        let mut picked = 0usize;
        while s < t2.rows && picked < want {
            buf.clear();
            if let Err(e) = t2.read_block(s, 1 << 16, &mut buf) {
                eprintln!("data sample: read pass2: {e}");
                return ExitCode::FAILURE;
            }
            s += buf.len();
            for r in &buf {
                let ne = crate::mapper::board_of(r, 0).empty().count_ones();
                if ne >= emin && ne <= emax {
                    let target_idx = ((picked as u128 * matches as u128) / want as u128) as usize;
                    if seen == target_idx {
                        if let Err(e) = w.write_all(&r.to_bytes()) {
                            eprintln!("data sample: write: {e}");
                            return ExitCode::FAILURE;
                        }
                        written += 1;
                        picked += 1;
                        if picked >= want {
                            break;
                        }
                    }
                    seen += 1;
                }
            }
        }
    }

    if let Err(e) = w.flush() {
        eprintln!("data sample: flush: {e}");
        return ExitCode::FAILURE;
    }
    drop(w);
    if std::path::Path::new(&out_tdat).exists() {
        let _ = std::fs::remove_file(&out_tdat);
    }
    if let Err(e) = std::fs::rename(&tmp, &out_tdat) {
        eprintln!("data sample: rename: {e}");
        return ExitCode::FAILURE;
    }
    let src_desc = format!("{data} [empties {emin}..={emax}]");
    if let Err(e) = write_tdat_manifest(&out_stem, &src_desc, written) {
        eprintln!("data sample: manifest: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "data sample: {} -> {out_tdat} ({written} rows, {:.1} MB, empties {emin}..={emax}) in {:.1}s",
        data,
        (written * REC) as f64 / 1_048_576.0,
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}

/// `ti data mix --inputs <stemA[:maxA],stemB[:maxB],...> --out <out_stem> [--no-shuffle] [--seed 7] [--force]`
pub fn run_mix(args: &[String]) -> ExitCode {
    let Some(inputs_str) = crate::flag_str(args, "--inputs") else {
        eprintln!("usage: ti data mix --inputs <stem[:limit],...> --out <out_stem> [--no-shuffle] [--seed 7] [--force]");
        return ExitCode::FAILURE;
    };
    let Some(out_stem) = crate::flag_str(args, "--out") else {
        eprintln!("usage: ti data mix --inputs ... --out <out_stem>");
        return ExitCode::FAILURE;
    };
    let force = crate::has_flag(args, "--force");
    let out_tdat = format!("{out_stem}.tdat");
    if !force && std::path::Path::new(&out_tdat).exists() {
        eprintln!("data mix: {out_tdat} already exists (pass --force to overwrite)");
        return ExitCode::FAILURE;
    }
    let shuffle = !crate::has_flag(args, "--no-shuffle");
    let seed = crate::flag_u64(args, "--seed").unwrap_or(7) | 1;

    let mut all: Vec<Rec> = Vec::new();
    let mut parts_desc = Vec::new();
    for spec in inputs_str.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (stem, limit) = split_input_spec(spec);
        let mut t = match crate::trainer::Tdat::open(stem) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("data mix: {e}");
                return ExitCode::FAILURE;
            }
        };
        let want = limit.map(|n| n.min(t.rows)).unwrap_or(t.rows);
        let mut picked = 0usize;
        let mut s = 0usize;
        let mut seen = 0usize;
        let mut buf = Vec::with_capacity(1 << 16);
        while s < t.rows && picked < want {
            buf.clear();
            if let Err(e) = t.read_block(s, 1 << 16, &mut buf) {
                eprintln!("data mix: read {stem}: {e}");
                return ExitCode::FAILURE;
            }
            s += buf.len();
            for r in &buf {
                let target_idx = ((picked as u128 * t.rows as u128) / want.max(1) as u128) as usize;
                if want == t.rows || seen == target_idx {
                    all.push(*r);
                    picked += 1;
                    if picked >= want {
                        break;
                    }
                }
                seen += 1;
            }
        }
        parts_desc.push(format!("{stem}:{picked}"));
    }
    if all.is_empty() {
        eprintln!("data mix: 0 rows total");
        return ExitCode::FAILURE;
    }
    if shuffle {
        let mut rng = seed;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for i in (1..all.len()).rev() {
            let j = (next_u64() % (i as u64 + 1)) as usize;
            all.swap(i, j);
        }
    }
    if std::path::Path::new(&out_tdat).exists() {
        let _ = std::fs::remove_file(&out_tdat);
    }
    if let Err(e) = write_tdat_and_manifest(&out_stem, &parts_desc.join("+"), &all) {
        eprintln!("data mix: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "data mix: {} -> {out_tdat} ({} rows, {:.1} MB, shuffle={shuffle})",
        parts_desc.join(" + "),
        all.len(),
        (all.len() * REC) as f64 / 1_048_576.0
    );
    ExitCode::SUCCESS
}

#[inline]
fn unpack_kata_plane(row: &[u8], c: usize) -> u64 {
    let mut x = 0u64;
    for i in 0..49 {
        if (row[c * 7 + i / 8] >> (7 - i % 8)) & 1 == 1 {
            x |= 1u64 << i;
        }
    }
    x
}

fn format_kata_book_line(own: u64, opp: u64, blk: u64, sel: u64, min_emp: u32, max_emp: u32) -> Option<(u64, u32, String)> {
    const CORNERS: [usize; 8] = [0, 1, 7, 8, 40, 41, 47, 48];
    if blk != 0 || sel != 0 || own == 0 || opp == 0 || (own & opp) != 0 {
        return None;
    }
    let b = titanium::Board::from_occ(own, opp, 0, 0);
    if b.bz_over() {
        return None;
    }
    let empties = b.empty().count_ones();
    if !(min_emp..=max_emp).contains(&empties) {
        return None;
    }
    let occ = own | opp;
    let stones = occ.count_ones();
    if stones <= 16 && CORNERS.iter().all(|&sq| (occ >> sq) & 1 == 0) {
        return None;
    }
    let dk = crate::gamedata::d4_key(own, opp, 0);
    Some((dk, empties, b.to_string()))
}

/// `ti data kata-book --dir <kata_raw> --out <out.book> [--min-empties 18] [--max-empties 44] [--limit 250000] [--seed 20261207] [--force]`
pub fn run_kata_book(args: &[String]) -> ExitCode {
    use std::collections::HashSet;
    let Some(dir) = crate::flag_str(args, "--dir") else {
        eprintln!("usage: ti data kata-book --dir <kata_raw> --out <out.book> [--min-empties 18] [--max-empties 44] [--limit 250000] [--seed 20261207] [--force]");
        return ExitCode::FAILURE;
    };
    let Some(out_path) = crate::flag_str(args, "--out") else {
        eprintln!("usage: ti data kata-book --dir <kata_raw> --out <out.book>");
        return ExitCode::FAILURE;
    };
    let force = crate::has_flag(args, "--force");
    if !force && std::path::Path::new(&out_path).exists() {
        eprintln!("data kata-book: {out_path} exists (pass --force)");
        return ExitCode::FAILURE;
    }
    let min_emp = crate::flag_u64(args, "--min-empties").unwrap_or(18) as u32;
    let max_emp = crate::flag_u64(args, "--max-empties").unwrap_or(44) as u32;
    let limit = crate::flag_u64(args, "--limit").unwrap_or(250_000) as usize;
    let seed = crate::flag_u64(args, "--seed").unwrap_or(20261207) | 1;

    let mut files = Vec::new();
    crate::policy::npz_files(std::path::Path::new(&dir), &mut files);
    files.sort();
    if files.is_empty() {
        eprintln!("data kata-book: no .npz files found under {dir}");
        return ExitCode::FAILURE;
    }
    let mut rng = seed;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for i in (1..files.len()).rev() {
        let j = (next_u64() % (i as u64 + 1)) as usize;
        files.swap(i, j);
    }

    let t0 = std::time::Instant::now();
    let per_file_cap = (limit.saturating_mul(2) / files.len()).max(64);
    let mut seen_d4: HashSet<u64> = HashSet::with_capacity(limit.min(2_000_000));
    let mut lines: Vec<String> = Vec::with_capacity(limit);
    let mut emp_hist = [0u64; 50];
    let (mut scanned_files, mut scanned_rows, mut skipped_npz) = (0usize, 0u64, 0usize);
    let mut bb = Vec::new();
    let mut pass_cap = per_file_cap;

    'outer: for pass in 0..2 {
        for p in &files {
            if lines.len() >= limit {
                break 'outer;
            }
            let ps = p.to_string_lossy();
            let Ok(z) = Npz::open(&ps) else { skipped_npz += 1; continue };
            let Ok(mut cb) = z.col("binaryInputNCHWPacked") else { skipped_npz += 1; continue };
            if cb.width * cb.elem != 154 || cb.read(cb.rows, &mut bb).is_err() {
                skipped_npz += 1;
                continue;
            }
            if pass == 0 {
                scanned_files += 1;
            }
            let n = cb.rows;
            let stride = if pass == 0 && n > pass_cap { n / pass_cap } else { 1 }.max(1);
            let off = ((next_u64() as usize) % stride).min(n.saturating_sub(1));
            let mut r = off;
            let mut took = 0usize;
            while r < n && lines.len() < limit && (pass == 1 || took < pass_cap) {
                scanned_rows += 1;
                let row = &bb[r * 154..(r + 1) * 154];
                let own = unpack_kata_plane(row, 1);
                let opp = unpack_kata_plane(row, 2);
                let blk = unpack_kata_plane(row, 3);
                let sel = unpack_kata_plane(row, 4);
                if let Some((dk, emp, line)) = format_kata_book_line(own, opp, blk, sel, min_emp, max_emp) {
                    if seen_d4.insert(dk) {
                        lines.push(line);
                        emp_hist[(emp as usize).min(49)] += 1;
                        took += 1;
                    }
                }
                r += stride;
            }
        }
        pass_cap = usize::MAX;
    }

    if lines.is_empty() {
        eprintln!("data kata-book: 0 valid boards extracted from {scanned_files} npz files");
        return ExitCode::FAILURE;
    }
    let body = format!("{}\n", lines.join("\n"));
    if let Err(e) = crate::book::check(&body) {
        eprintln!("data kata-book: generated book failed book::check: {e}");
        return ExitCode::FAILURE;
    }
    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let tmp = format!("{out_path}.tmp");
    if let Err(e) = std::fs::write(&tmp, body.as_bytes()) {
        eprintln!("data kata-book: write {tmp}: {e}");
        return ExitCode::FAILURE;
    }
    if std::path::Path::new(&out_path).exists() {
        let _ = std::fs::remove_file(&out_path);
    }
    if let Err(e) = std::fs::rename(&tmp, &out_path) {
        eprintln!("data kata-book: rename {tmp} -> {out_path}: {e}");
        return ExitCode::FAILURE;
    }
    let b1 = emp_hist[18..=29].iter().sum::<u64>();
    let b2 = emp_hist[30..=39].iter().sum::<u64>();
    let b3 = emp_hist[40..=49].iter().sum::<u64>();
    println!(
        "data kata-book: {} unique D4 boards -> {out_path} ({} files scanned, {} npz skipped, {} rows checked, empties 18-29={b1} 30-39={b2} 40+={b3}) in {:.1}s",
        lines.len(),
        scanned_files,
        skipped_npz,
        scanned_rows,
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}

/// `ti data extract-proven --data <in_stem> --out <out_stem> [--min-pk 1] [--no-dedup-d4] [--force]`
/// Extract ONLY certified endgame proofs (`proof_kind >= min_pk` and `|cp| >= 98000`) from an older
/// packed `.tdat`, leaving all tainted/unproven rows behind (with optional D4 deduplication keeping
/// the highest `(proof_kind, wsum)` entry per D4 class).
pub fn run_extract_proven(args: &[String]) -> ExitCode {
    use std::collections::HashMap;
    let Some(data) = crate::flag_str(args, "--data") else {
        eprintln!("usage: ti data extract-proven --data <in_stem> --out <out_stem> [--min-pk 1] [--no-dedup-d4] [--force]");
        return ExitCode::FAILURE;
    };
    let Some(out_stem) = crate::flag_str(args, "--out") else {
        eprintln!("usage: ti data extract-proven --data <in_stem> --out <out_stem>");
        return ExitCode::FAILURE;
    };
    let force = crate::has_flag(args, "--force");
    let out_tdat = format!("{out_stem}.tdat");
    if !force && std::path::Path::new(&out_tdat).exists() {
        eprintln!("data extract-proven: {out_tdat} exists (pass --force)");
        return ExitCode::FAILURE;
    }
    let min_pk = crate::flag_u64(args, "--min-pk").unwrap_or(1).clamp(1, 255) as u8;
    let dedup_d4 = !crate::has_flag(args, "--no-dedup-d4");

    let mut t = match crate::trainer::Tdat::open(&data) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("data extract-proven: {e}");
            return ExitCode::FAILURE;
        }
    };
    let t0 = std::time::Instant::now();
    let mut buf = Vec::with_capacity(1 << 16);
    let mut kept: Vec<Rec> = Vec::new();
    let mut by_d4: HashMap<u64, usize> = HashMap::new();
    let (mut scanned, mut matched, mut deduped) = (0usize, 0usize, 0usize);
    let mut s = 0usize;
    while s < t.rows {
        buf.clear();
        if let Err(e) = t.read_block(s, 1 << 16, &mut buf) {
            eprintln!("data extract-proven: read: {e}");
            return ExitCode::FAILURE;
        }
        s += buf.len();
        for &r in &buf {
            scanned += 1;
            if r.proof_kind < min_pk || r.cp.abs() < 98_000.0 || (r.occ0 & r.occ1) != 0 || (r.occ0 | r.occ1) == 0 {
                continue;
            }
            matched += 1;
            if dedup_d4 {
                let dk = crate::gamedata::d4_key(r.occ0, r.occ1, r.stm);
                if let Some(&idx) = by_d4.get(&dk) {
                    deduped += 1;
                    let cur = kept[idx];
                    if r.proof_kind > cur.proof_kind || (r.proof_kind == cur.proof_kind && r.wsum > cur.wsum) {
                        kept[idx] = r;
                    }
                    continue;
                }
                by_d4.insert(dk, kept.len());
            }
            kept.push(r);
        }
    }
    if kept.is_empty() {
        eprintln!("data extract-proven: 0 proven rows matched in {data}");
        return ExitCode::FAILURE;
    }
    if std::path::Path::new(&out_tdat).exists() {
        let _ = std::fs::remove_file(&out_tdat);
    }
    let desc = format!("{data} [proof_kind>={min_pk}, dedup_d4={dedup_d4}]");
    if let Err(e) = write_tdat_and_manifest(&out_stem, &desc, &kept) {
        eprintln!("data extract-proven: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "data extract-proven: {} -> {out_tdat} ({} rows from {matched} proven / {scanned} scanned, {deduped} D4-collapsed, {:.1} MB) in {:.1}s",
        data,
        kept.len(),
        (kept.len() * REC) as f64 / 1_048_576.0,
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rec_roundtrip() {
        let r = Rec { occ0: 0x1234_5678_9abc_def0, occ1: 7, outcome: 0.5, cp: -123.5, wsum: 2.0, p3: 0.25, cp5k: 9.0, zx: -31990, stm: 1, teacher_kind: 2, proof_kind: 3, relabel_src: 2, ti_clash: 1, best_mv: 0, played_mv: 0, };
        assert_eq!(Rec::from_bytes(&r.to_bytes()), r);
    }
    #[test]
    fn val_v9_packs_when_present() {
        let p = "C:/gitProjects/titanium-ataxx/data/nnue/modal_up/final_val_v9.npz";
        if !std::path::Path::new(p).exists() {
            return;
        }
        let out = std::env::temp_dir().join("ti_pack_test");
        let (rows, _) = pack(p, out.to_str().unwrap()).unwrap();
        assert_eq!(rows, 601_957);
        assert_eq!(std::fs::metadata(format!("{}.tdat", out.display())).unwrap().len(), (rows * REC) as u64);
    }

    #[test]
    fn split_input_spec_parses_limits_and_windows_paths() {
        assert_eq!(split_input_spec("a:100"), ("a", Some(100)));
        assert_eq!(split_input_spec("C:/dir/train_v9:50000"), ("C:/dir/train_v9", Some(50000)));
        assert_eq!(split_input_spec("C:/dir/train_v9"), ("C:/dir/train_v9", None));
        assert_eq!(split_input_spec("a:notnum"), ("a:notnum", None));
    }

    #[test]
    fn sample_and_mix_write_valid_tdat_and_manifests() {
        let dir = std::env::temp_dir().join(format!("ti_data_sample_mix_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mk_rec = |stones: u32, cp: f32| Rec {
            occ0: if stones == 0 { 0 } else { (1u64 << stones) - 1 },
            occ1: 0,
            outcome: 1.0,
            cp,
            wsum: 1.0,
            p3: 0.5,
            cp5k: cp,
            zx: 0,
            stm: 0,
            teacher_kind: 1,
            proof_kind: 0,
            relabel_src: 0,
            ti_clash: 0,
            best_mv: 0,
            played_mv: 0,
        };
        let a_recs = vec![
            mk_rec(40, 10.0), mk_rec(42, 20.0), mk_rec(44, 30.0), mk_rec(43, 40.0), mk_rec(41, 50.0),
            mk_rec(10, -10.0), mk_rec(12, -20.0), mk_rec(15, -30.0),
        ];
        let b_recs = vec![mk_rec(20, 100.0), mk_rec(21, 200.0), mk_rec(22, 300.0)];

        let stem_a = dir.join("a").to_string_lossy().into_owned();
        let stem_b = dir.join("b").to_string_lossy().into_owned();
        let stem_s = dir.join("samp").to_string_lossy().into_owned();
        let stem_m = dir.join("mix").to_string_lossy().into_owned();
        write_tdat_and_manifest(&stem_a, "srcA", &a_recs).unwrap();
        write_tdat_and_manifest(&stem_b, "srcB", &b_recs).unwrap();

        let args_s: Vec<String> = [
            "--data", &stem_s_arg(&stem_a), "--out", &stem_s,
            "--empties-min", "4", "--empties-max", "10", "--rows", "3", "--force",
        ].iter().map(|s| s.to_string()).collect();
        fn stem_s_arg(s: &str) -> &str { s }
        assert_eq!(run_sample(&args_s), ExitCode::SUCCESS);

        let manifest_s = std::fs::read_to_string(format!("{stem_s}.manifest.json")).unwrap();
        assert!(manifest_s.contains("\"rows\":3,"), "manifest: {manifest_s}");
        assert_eq!(std::fs::metadata(format!("{stem_s}.tdat")).unwrap().len(), (3 * REC) as u64);
        let mut ts = crate::trainer::Tdat::open(&stem_s).unwrap();
        let mut out_s = Vec::new();
        ts.read_block(0, 10, &mut out_s).unwrap();
        assert_eq!(out_s.len(), 3);
        for r in &out_s {
            let ne = crate::mapper::board_of(r, 0).empty().count_ones();
            assert!((4..=10).contains(&ne), "unexpected empties {ne}");
        }

        let mix_in = format!("{stem_s}:2,{stem_b}:2");
        let args_m: Vec<String> = [
            "--inputs", &mix_in, "--out", &stem_m, "--no-shuffle", "--force",
        ].iter().map(|s| s.to_string()).collect();
        assert_eq!(run_mix(&args_m), ExitCode::SUCCESS);
        let manifest_m = std::fs::read_to_string(format!("{stem_m}.manifest.json")).unwrap();
        assert!(manifest_m.contains("\"rows\":4,"), "manifest: {manifest_m}");
        assert_eq!(std::fs::metadata(format!("{stem_m}.tdat")).unwrap().len(), (4 * REC) as u64);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kata_book_unpack_and_filter_respects_rules() {
        let mut row = [0u8; 154];
        // Plane 1 (own) bit 0 and bit 48; Plane 2 (opp) bit 6 and bit 42 -> standard startpos
        row[1 * 7 + 0] = 1 << 7; // sq 0
        row[1 * 7 + 6] = 1 << 7; // sq 48
        row[2 * 7 + 0] = 1 << 1; // sq 6
        row[2 * 7 + 5] = 1 << 5; // sq 42 (5*8+2 -> 7-2 = 5)
        let own = unpack_kata_plane(&row, 1);
        let opp = unpack_kata_plane(&row, 2);
        let st = titanium::Board::start();
        assert_eq!(own, st.occ[0]);
        assert_eq!(opp, st.occ[1]);
        // Blocked / stage-1 selection rejected; normal range 18..45 accepted + book::check passes.
        assert!(format_kata_book_line(own, opp, 1, 0, 18, 45).is_none());
        assert!(format_kata_book_line(own, opp, 0, 1, 18, 45).is_none());
        let (_, emp, line) = format_kata_book_line(own, opp, 0, 0, 18, 45).expect("startpos valid at emp 45");
        assert_eq!(emp, 45);
        assert!(crate::book::check(&format!("{line}\n")).is_ok());
    }

    #[test]
    fn extract_proven_filters_poison_and_dedups_d4() {
        let dir = std::env::temp_dir().join(format!("ti_extract_proven_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let b0 = titanium::Board::start().make(titanium::Move { from: 0, to: 1 });
        let b1 = titanium::Board::start().make(titanium::Move { from: 48, to: 47 });
        let mut r_unproven = Rec { occ0: b0.occ[0], occ1: b0.occ[1], outcome: 0.5, cp: 99990.0, wsum: 1.0, p3: 0.0, cp5k: 0.0, zx: 0, stm: b0.turn, teacher_kind: 2, proof_kind: 0, relabel_src: 200, ti_clash: 0, best_mv: 0, played_mv: 0, };
        let mut r_p1 = r_unproven;
        r_p1.proof_kind = 1;
        let mut r_p6 = r_unproven;
        r_p6.occ0 = b1.occ[0];
        r_p6.occ1 = b1.occ[1];
        r_p6.proof_kind = 6; // D4 twin of b0 with higher proof_kind -> wins collapse
        r_unproven.cp = 50.0; // unproven normal row -> filtered out
        let mut r_uncert_mate = r_unproven;
        r_uncert_mate.cp = 99990.0; // pk == 0 mate -> filtered out

        let in_stem = dir.join("in").to_string_lossy().into_owned();
        let out_stem = dir.join("out").to_string_lossy().into_owned();
        write_tdat_and_manifest(&in_stem, "test", &[r_unproven, r_uncert_mate, r_p1, r_p6]).unwrap();

        let args: Vec<String> = ["--data", &in_stem, "--out", &out_stem, "--force"].iter().map(|s| s.to_string()).collect();
        assert_eq!(run_extract_proven(&args), ExitCode::SUCCESS);
        let mut t = crate::trainer::Tdat::open(&out_stem).unwrap();
        assert_eq!(t.rows, 1);
        let mut out = Vec::new();
        t.read_block(0, 4, &mut out).unwrap();
        assert_eq!(out[0].proof_kind, 6);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// `ti data stats --data <stem>`: what is in a packed dataset (source of the labels, how many carry a 5k-search eval, proofs).
pub fn run_stats(args: &[String]) -> ExitCode {
    use std::collections::BTreeMap;
    let Some(stem) = crate::flag_str(args, "--data") else {
        eprintln!("usage: ti data stats --data <stem>");
        return ExitCode::FAILURE;
    };
    let mut t = match crate::trainer::Tdat::open(&stem) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("data stats: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut by: BTreeMap<(u8, u8, u8), [u64; 5]> = BTreeMap::new(); // rows, proven, has_cp5k, zx!=0, ti_clash
    let (mut buf, mut s) = (Vec::new(), 0usize);
    let (mut sum_gap, mut n_gap) = (0f64, 0u64);
    let mut emp = [[0u64; 3]; 50]; // per empties: rows, proof-labelled, 5k search found a forced result
    while s < t.rows {
        buf.clear();
        if t.read_block(s, 1 << 16, &mut buf).is_err() {
            break;
        }
        s += buf.len();
        for r in &buf {
            let ne = (crate::mapper::board_of(r, 0).empty().count_ones() as usize).min(49);
            emp[ne][0] += 1;
            if r.cp.abs() >= 98_000.0 {
                emp[ne][1] += 1;
            }
            if r.cp5k.abs() >= 98_000.0 {
                emp[ne][2] += 1;
            }
            let e = by.entry((r.teacher_kind, r.proof_kind, r.relabel_src)).or_default();
            e[0] += 1;
            if r.cp.abs() >= 98_000.0 {
                e[1] += 1;
            }
            if r.cp5k != 0.0 {
                e[2] += 1;
                if r.cp.abs() < 98_000.0 {
                    sum_gap += (r.cp - r.cp5k).abs().min(1500.0) as f64;
                    n_gap += 1;
                }
            }
            if r.zx != 0 {
                e[3] += 1;
            }
            if r.ti_clash != 0 {
                e[4] += 1;
            }
        }
    }
    println!("{stem}: {} rows", t.rows);
    println!("teacher_kind proof_kind relabel_src |       rows   proven(|cp|>=98000)   cp5k!=0     zx!=0  ti_clash");
    let mut tot = [0u64; 5];
    for ((a, b, c), e) in &by {
        println!("{a:>12} {b:>10} {c:>11} | {:>10} {:>10} {:>14} {:>9} {:>9}", e[0], e[1], e[2], e[3], e[4]);
        for i in 0..5 {
            tot[i] += e[i];
        }
    }
    println!("total {} rows: proven {} ({:.1}%), cp5k present {} ({:.1}%), zx {}, clash {}; mean |cp - cp5k| (capped 1500) on non-proven rows with both: {:.1} cp", tot[0], tot[1], 100.0 * tot[1] as f64 / tot[0] as f64, tot[2], 100.0 * tot[2] as f64 / tot[0] as f64, tot[3], tot[4], sum_gap / n_gap.max(1) as f64);
    println!("empties |       rows  proof-labelled (%)   5k-search-found-forced (%)");
    for (ne, e) in emp.iter().enumerate().filter(|(_, e)| e[0] > 0) {
        println!("{ne:>7} | {:>10} {:>10} ({:>5.1})  {:>10} ({:>5.1})", e[0], e[1], 100.0 * e[1] as f64 / e[0] as f64, e[2], 100.0 * e[2] as f64 / e[0] as f64);
    }
    ExitCode::SUCCESS
}
