//! KataAtaxx Stage-A dataset builder (D2380/D2381): parses KataGo-fork .tar of .npz
//! self-play chunks (`data/kata_raw/`) into pol3 soft-target transition frames.
//! Format ground truth (fork source, verified 2026-12-14):
//! - `binaryInputNCHWPacked` (50000,22,7) uint8: packBits MSB-first bitstream over
//!   49 squares row-major (trainingwrite.cpp:236); planes 0=on-board, 1=stm stones,
//!   2=opp stones, 3=chosen source (stage-1 rows), 4+ zero (nninputs.cpp fillRowV7).
//! - Rows are sequential: stage0 row then stage1 row (same board, plane3=source);
//!   `globalInputNC[:,0]=1` marks stage-1 rows. `policyTargetsNCMove` int16 visit
//!   counts: [0]=stage0 (50: 49 squares + pass), [1]=stage1 dest dist for chosen source.
//! Output frames (pol3 Stage-A items): parent stm-relative planes, child planes,
//! per-legal-move soft targets (clones: stage0[d]/N; jumps from chosen o* only:
//! stage0[o*]*stage1[d] normalized over clones+o*-jumps; unchosen origins masked).
//! Frame: [u32 len][p_me u64][p_opp u64][c_me u64][c_opp u64][u16 n][(packed12 u16, prob f32) x n] pad4.
//! Fallback rows (~12%): parent := child planes (dirty = playable semantics downstream).
//! Usage: ti train kata-build --tar-dir <dir> --out <kata_stage_a.bin> [--max-pos N]

use std::io::{Read, Write};
use titanium::Board;

fn tar_entries<F: FnMut(&str, u64, &mut dyn Read)>(r: &mut dyn Read, mut f: F) -> Result<(), String> {
    loop {
        let mut h = [0u8; 512];
        match r.read_exact(&mut h) {
            Ok(()) => {}
            Err(_) => break,
        }
        if h.iter().all(|&b| b == 0) {
            break;
        }
        let name = String::from_utf8_lossy(&h[0..100]).trim_end_matches('\0').to_string();
        let size_str = String::from_utf8_lossy(&h[124..136]).trim_end_matches('\0').trim().to_string();
        let size: u64 = u64::from_str_radix(size_str.trim_start_matches('0').if_empty("0"), 8).unwrap_or(0);
        let prefix = String::from_utf8_lossy(&h[345..500]).trim_end_matches('\0').to_string();
        let full = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
        let typeflag = h[156];
        let mut take = r.take(size);
        if typeflag == b'0' || typeflag == 0 {
            f(&full, size, &mut take);
        }
        let rem = size % 512;
        if rem != 0 {
            let mut sink = [0u8; 512];
            r.read_exact(&mut sink[..512 - rem as usize]).map_err(|e| e.to_string())?;
        }
        if matches!(typeflag, b'L' | b'K') {
            // longname/link entries: payload already consumed above
        }
    }
    Ok(())
}

trait IfEmpty {
    fn if_empty<'a>(&'a self, alt: &'a str) -> &'a str;
}
impl IfEmpty for str {
    fn if_empty<'a>(&'a self, alt: &'a str) -> &'a str {
        if self.is_empty() { alt } else { self }
    }
}

/// Minimal zip reader for KataGo .npz (stored + deflate entries, npy payloads).
fn zip_entries(data: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p + 30 <= data.len() {
        if &data[p..p + 4] != b"PK\x03\x04" {
            break;
        }
        let method = u16::from_le_bytes(data[p + 8..p + 10].try_into().unwrap()) as usize;
        let csize = u32::from_le_bytes(data[p + 18..p + 22].try_into().unwrap()) as usize;
        let nlen = u16::from_le_bytes(data[p + 26..p + 28].try_into().unwrap()) as usize;
        let elen = u16::from_le_bytes(data[p + 28..p + 30].try_into().unwrap()) as usize;
        let name = String::from_utf8_lossy(&data[p + 30..p + 30 + nlen]).to_string();
        let start = p + 30 + nlen + elen;
        let payload = &data[start..start + csize];
        let raw = match method {
            0 => payload.to_vec(),
            8 => {
                use flate2::read::DeflateDecoder;
                let mut dec = DeflateDecoder::new(payload);
                let mut v = Vec::new();
                dec.read_to_end(&mut v).map_err(|e| e.to_string())?;
                v
            }
            m => return Err(format!("unsupported zip method {m}")),
        };
        out.push((name, raw));
        p = start + csize;
    }
    Ok(out)
}

/// Parse a .npy payload: returns (shape, descr, data bytes after header).
fn parse_npy(d: &[u8]) -> Result<(Vec<usize>, String, &[u8]), String> {
    if &d[0..6] != b"\x93NUMPY" {
        return Err("not npy".into());
    }
    let v = d[6];
    let (hlen, hoff) = if v == 1 {
        (u16::from_le_bytes(d[8..10].try_into().unwrap()) as usize, 10)
    } else {
        (u32::from_le_bytes(d[8..12].try_into().unwrap()) as usize, 12)
    };
    let header = String::from_utf8_lossy(&d[hoff..hoff + hlen]).to_string();
    let descr = header
        .split('\'')
        .nth(1)
        .ok_or("npy descr missing")?
        .to_string();
    let shape_str = header.split('(').nth(1).and_then(|s| s.split(')').next()).unwrap_or("");
    let shape: Vec<usize> = shape_str.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    Ok((shape, descr, &d[hoff + hlen..]))
}

fn unpack_planes(packed: &[u8], pl: usize) -> u64 {
    // 7 bytes per plane, MSB-first bitstream over 49 squares row-major (packBits)
    let base = pl * 7;
    let mut bb = 0u64;
    for k in 0..49 {
        let byte = packed[base + k / 8];
        if (byte >> (7 - (k % 8))) & 1 == 1 {
            bb |= 1u64 << k;
        }
    }
    bb
}

struct Row {
    me: u64,
    opp: u64,
    src_plane3: u64,
    stage1: bool,
    pol0: Vec<i32>,
    pol1: Vec<i32>,
    has_pol1: bool,
}

fn parse_npz(data: &[u8]) -> Result<Vec<Row>, String> {
    let entries = zip_entries(data)?;
    let get = |name: &str| entries.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_slice()).ok_or_else(|| format!("npz missing {name}"));
    let (bshape, _, bdata) = parse_npy(get("binaryInputNCHWPacked.npy")?)?;
    let n = bshape[0];
    let (_pshape, _, pdata) = parse_npy(get("policyTargetsNCMove.npy")?)?;
    let (gshape, _, gdata) = parse_npy(get("globalInputNC.npy")?)?;
    let npl = bshape[1];
    let pol_stride = pdata.len() / n / 2; // 2 channels x 50
    let gstride = gdata.len() / n / 4;
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let base = i * npl * 7;
        let packed = &bdata[base..base + npl * 7];
        let stage1 = {
            let goff = i * gstride * 4;
            f32::from_le_bytes(gdata[goff..goff + 4].try_into().unwrap()) > 0.5
        };
        let pol0: Vec<i32> = (0..pol_stride).map(|j| i16::from_le_bytes(pdata[(i * 2 * pol_stride + j) * 2..(i * 2 * pol_stride + j) * 2 + 2].try_into().unwrap()) as i32).collect();
        let pol1: Vec<i32> = (0..pol_stride).map(|j| i16::from_le_bytes(pdata[(i * 2 * pol_stride + pol_stride + j) * 2..(i * 2 * pol_stride + pol_stride + j) * 2 + 2].try_into().unwrap()) as i32).collect();
        let has_pol1 = pol1.iter().any(|&x| x != 0);
        rows.push(Row {
            me: unpack_planes(packed, 1),
            opp: unpack_planes(packed, 2),
            src_plane3: unpack_planes(packed, 3),
            stage1,
            pol0,
            pol1,
            has_pol1,
        });
    }
    Ok(rows)
}

fn changed_squares(parent: &Row, child: &Row) -> u64 {
    // stm-relative planes: absolute occupancy parent = me|opp (both rows), child same union.
    // color-changed squares: parent me now in child opp (positions 1&2) etc.
    let occ_p = parent.me | parent.opp;
    let occ_c = child.me | child.opp;
    (occ_p ^ occ_c) | (parent.me & child.opp) | (parent.opp & child.me)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let tar_dir = f("--tar-dir").ok_or("--tar-dir <dir> required")?;
    let out_path = f("--out").ok_or("--out <kata_stage_a.bin> required")?;
    let max_pos: usize = crate::flag_u64(args, "--max-pos").unwrap_or(u64::MAX) as usize;
    let fallback_every: usize = crate::flag_u64(args, "--fallback-every").unwrap_or(8) as usize;
    let mut tars: Vec<std::path::PathBuf> = Vec::new();
    for e in std::fs::read_dir(&tar_dir).map_err(|e| format!("{tar_dir}: {e}"))? {
        let p = e.map_err(|e| e.to_string())?.path();
        if p.extension().map(|x| x == "tar").unwrap_or(false) {
            tars.push(p);
        }
    }
    tars.sort();
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&out_path).map_err(|e| format!("{out_path}: {e}"))?);
    use std::io::Write as _;
    let (mut npos, mut nfallback, mut npz_files) = (0usize, 0usize, 0usize);
    let mut emit = |parent: &Row, child: &Row, pol0: &[i32], pol1: &[i32], fallback: bool, out: &mut dyn Write| -> Result<(), String> {
        // legal moves of child board (stm = child.me color0 in local frame: me=occ0, opp=occ1, turn=0)
        let b = Board::from_occ(child.me, child.opp, 0, 0);
        let empty = b.empty();
        let chosen_src: Option<usize> = if fallback {
            None
        } else {
            let s = child.src_plane3;
            if s.count_ones() == 1 { Some(s.trailing_zeros() as usize) } else { None }
        };
        let total0: i64 = pol0.iter().map(|&x| x.max(0) as i64).sum();
        if total0 <= 0 {
            return Ok(());
        }
        let mut items: Vec<(u16, f32)> = Vec::new();
        let mut seen_clone = [false; 49];
        let ms = b.legal_moves();
        // normalization: clones use stage0 mass; chosen-origin jumps redistribute stage0[o*] by stage1.
        let p1sum: i64 = pol1.iter().map(|&x| x.max(0) as i64).sum();
        for m in ms.iter() {
            if m.is_pass() {
                let p = pol0.get(49).copied().unwrap_or(0).max(0) as f32 / total0 as f32;
                items.push((0xFFF, p));
                continue;
            }
            if m.is_clone() {
                if seen_clone[m.to as usize] {
                    continue;
                }
                seen_clone[m.to as usize] = true;
                let p = pol0.get(m.to as usize).copied().unwrap_or(0).max(0) as f32 / total0 as f32;
                items.push((crate::data::pack12(-1, m.to, true, false), p));
            } else {
                // jumps: only chosen origin o* contributes (mask; see D2381)
                if fallback || chosen_src != Some(m.from as usize) {
                    continue;
                }
                let s0 = pol0.get(m.from as usize).copied().unwrap_or(0).max(0) as f32;
                let p1 = pol1.get(m.to as usize).copied().unwrap_or(0).max(0) as f32;
                let p = if p1sum > 0 { s0 / total0 as f32 * (p1 / p1sum as f32) } else { 0.0 };
                items.push((crate::data::pack12(m.from as i16, m.to, false, false), p));
            }
        }
        let _ = empty;
        // frame
        let mut body = Vec::with_capacity(40 + items.len() * 6);
        body.extend_from_slice(&parent.me.to_le_bytes());
        body.extend_from_slice(&parent.opp.to_le_bytes());
        body.extend_from_slice(&child.me.to_le_bytes());
        body.extend_from_slice(&child.opp.to_le_bytes());
        body.extend_from_slice(&(items.len() as u16).to_le_bytes());
        body.push(if fallback { 1 } else { 0 });
        body.push(0);
        for &(mv, p) in &items {
            body.extend_from_slice(&mv.to_le_bytes());
            body.extend_from_slice(&p.to_le_bytes());
        }
        while body.len() % 4 != 0 {
            body.push(0);
        }
        out.write_all(&(body.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        out.write_all(&body).map_err(|e| e.to_string())?;
        Ok(())
    };
    'tars: for tp in &tars {
        let mut tf = std::fs::File::open(tp).map_err(|e| format!("{}: {e}", tp.display()))?;
        let mut err: Option<String> = None;
        tar_entries(&mut tf, |name, _size, rdr| {
            if err.is_some() || npos >= max_pos {
                return;
            }
            if !name.ends_with(".npz") {
                return;
            }
            let mut buf = Vec::new();
            if rdr.read_to_end(&mut buf).is_err() {
                return;
            }
            let rows = match parse_npz(&buf) {
                Ok(x) => x,
                Err(e) => {
                    err = Some(e);
                    return;
                }
            };
            npz_files += 1;
            // walk positions: stage0 rows are positions; following stage1 row (same board) supplies o*+pol1.
            let mut i = 0usize;
            while i < rows.len() {
                if rows[i].stage1 {
                    i += 1;
                    continue;
                }
                let child = &rows[i];
                // stage1 partner = next row if stage1 (same board expected)
                let (pol1, chosen): (&[i32], Option<usize>) = if i + 1 < rows.len() && rows[i + 1].stage1 {
                    let s = rows[i + 1].src_plane3;
                    let o = if s.count_ones() == 1 { Some(s.trailing_zeros() as usize) } else { None };
                    (&rows[i + 1].pol1, o)
                } else {
                    (&[][..], None)
                };
                let _ = chosen;
                // parent = previous stage0 row (board transition); fallback if none / every Nth
                let prev_stage0 = (0..i).rev().find(|&j| !rows[j].stage1);
                let use_fallback = prev_stage0.is_none() || (npos % fallback_every.max(1)) == 0;
                let parent_ref: &Row = match (use_fallback, prev_stage0) {
                    (true, _) => child,
                    (false, Some(pi)) => &rows[pi],
                    (false, None) => child,
                };
                // sanity: stage1 partner board must equal child board (same ply) else treat as no partner
                let partner_ok = i + 1 < rows.len() && rows[i + 1].stage1 && rows[i + 1].me == child.me && rows[i + 1].opp == child.opp;
                let (p1slice, _o) = if partner_ok { (pol1, chosen) } else { (&[][..], None) };
                let mut child_clone = Row {
                    me: child.me,
                    opp: child.opp,
                    src_plane3: if partner_ok { rows[i + 1].src_plane3 } else { 0 },
                    stage1: false,
                    pol0: child.pol0.clone(),
                    pol1: p1slice.to_vec(),
                    has_pol1: !p1slice.is_empty(),
                };
                if emit(parent_ref, &child_clone, &child.pol0, p1slice, use_fallback, &mut out).is_err() {
                    // build errors are fatal below via err channel pattern; keep simple: record first
                    err = Some("emit failed".into());
                    return;
                }
                let _ = &mut child_clone;
                if use_fallback {
                    nfallback += 1;
                }
                npos += 1;
                if npos >= max_pos {
                    break;
                }
                i += 1;
            }
        })?;
        if let Some(e) = err {
            return Err(format!("{}: {e}", tp.display()));
        }
        eprintln!("[kata] {} done: {npos} positions ({nfallback} fallback) from {npz_files} npz files", tp.display());
        if npos >= max_pos {
            break 'tars;
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    eprintln!("[kata] wrote {out_path}: {npos} positions ({nfallback} fallback) from {npz_files} npz files");
    Ok(())
}
