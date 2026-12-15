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

/// Compact canonical root-q position (Stage-B streaming, D2471): one record per
/// position; moves stored packed (packed12, Q, soft pi*), scalar features and the
/// 8x D4 expansion are derived at collation time (occ transforms once per
/// (position, orientation), moves remapped via MAPS lookup).
struct CompactPos {
    occ0: u64,
    occ1: u64,
    blk: u64,
    turn: u8,
    bucket: u8,
    parent_eval: f32,
    fallback: bool,
    dirty: u64,
    qmax: i16,
    moves: Box<[(u16, i16, f32)]>,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn shuffle_with(v: &mut [usize], seed: u64) {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    if v.len() > 1 {
        for i in (1..v.len()).rev() {
            v.swap(i, (next() % (i as u64 + 1)) as usize);
        }
    }
}

/// Load root-q frames into compact canonical positions (soft targets computed once).
fn load_rootq_compact(path: &str, tau: f32, max_pos: usize, nn: &titanium::nnue::Nnue) -> Result<Vec<CompactPos>, String> {
    use std::io::Read as _;
    let mut f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut data = Vec::new();
    f.read_to_end(&mut data).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    let mut p = 0usize;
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
        let st = (c0 | c1).count_ones();
        if st < 5 || st >= 49 {
            continue;
        }
        let child = Board::from_occ(c0, c1, 0, ct);
        let dirty = box1((c0 ^ p0) | (c1 ^ p1));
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
        let moves: Vec<(u16, i16, f32)> = qlist
            .iter()
            .enumerate()
            .filter(|(_, &(mv, _))| crate::data::unpack12(mv).1 < 49)
            .map(|(i, &(mv, q))| (mv, q.clamp(-30000, 30000) as i16, (weights[i] / z) as f32))
            .collect();
        if moves.is_empty() {
            continue;
        }
        let bucket = pol3_bucket(c0, c1, 0, child.empty().count_ones() as usize);
        let pe = nn.eval_with_dis(&child, 0).0 as f32;
        out.push(CompactPos {
            occ0: c0,
            occ1: c1,
            blk: 0,
            turn: ct,
            bucket,
            parent_eval: pe,
            fallback,
            dirty,
            qmax: qmax.clamp(-30000, 30000) as i16,
            moves: moves.into_boxed_slice(),
        });
        if out.len() >= max_pos {
            break;
        }
    }
    Ok(out)
}

fn compact_move_scalars(b: &Board, from_t: i16, to_t: u8, is_clone: bool) -> (u8, u8, u8, u8) {
    let empty = b.empty();
    let opp = b.occ[(b.turn ^ 1) as usize];
    let flips = (box1(1u64 << to_t) & opp).count_ones() as u8;
    let from_holes = if is_clone || from_t < 0 { 0 } else { (box1(1u64 << from_t.max(0) as u8) & empty).count_ones() as u8 };
    let (fr, fc) = if from_t >= 0 { ((from_t / 7) as i32, (from_t % 7) as i32) } else { (0, 0) };
    let (tr, tc) = ((to_t / 7) as i32, (to_t % 7) as i32);
    let cheb = if from_t >= 0 { (fr - tr).abs().max(fc - tc).abs() as u8 } else { 1 };
    let dest_holes = (box1(1u64 << to_t) & empty).count_ones() as u8;
    (flips, from_holes, dest_holes, cheb)
}

/// Canonical (unexpanded) items for one compact position (val metrics).
fn compact_pos_items(pos: &CompactPos, pos_id: u32, out: &mut Vec<PolItem>) {
    let b = Board::from_occ(pos.occ0, pos.occ1, pos.blk, pos.turn);
    for &(mv, q, soft) in pos.moves.iter() {
        let (from, to, is_clone, _pass) = crate::data::unpack12(mv);
        let from_c = if is_clone { -1 } else { from };
        let (flips, from_holes, dest_holes, cheb) = compact_move_scalars(&b, from_c, to, is_clone);
        out.push(PolItem {
            pos_id,
            occ0: pos.occ0,
            occ1: pos.occ1,
            blk: pos.blk,
            turn: pos.turn,
            from: from_c,
            to,
            is_jump: !is_clone,
            flips,
            from_holes,
            dest_holes,
            cheb,
            recapture: flips,
            target: q == pos.qmax,
            fallback: pos.fallback,
            dest_dirty: (pos.dirty >> to) & 1 == 1,
            soft,
            wt: 1.0,
            bucket: pos.bucket,
            parent_eval: pos.parent_eval,
        });
    }
}

/// Expand one compact position into all 8 D4 orientations (occ transformed once
/// per (position, mode); moves remapped via MAPS).
fn expand_compact_into(pos: &CompactPos, pos_id: u32, out: &mut Vec<PolItem>) {
    for mode in 0..8usize {
        let occ0 = crate::geom::transform_bb(pos.occ0, mode);
        let occ1 = crate::geom::transform_bb(pos.occ1, mode);
        let blk = crate::geom::transform_bb(pos.blk, mode);
        let b = Board::from_occ(occ0, occ1, blk, pos.turn);
        let map = &crate::mapper::MAPS[mode];
        for &(mv, q, soft) in pos.moves.iter() {
            let (from, to, is_clone, _pass) = crate::data::unpack12(mv);
            let to_t = map[to as usize];
            let from_t = if is_clone { -1i16 } else { map[from.max(0) as usize] as i16 };
            let (flips, from_holes, dest_holes, cheb) = compact_move_scalars(&b, from_t, to_t, is_clone);
            out.push(PolItem {
                pos_id,
                occ0,
                occ1,
                blk,
                turn: pos.turn,
                from: from_t,
                to: to_t,
                is_jump: !is_clone,
                flips,
                from_holes,
                dest_holes,
                cheb,
                recapture: flips,
                target: q == pos.qmax,
                fallback: pos.fallback,
                dest_dirty: (pos.dirty >> to) & 1 == 1,
                soft,
                wt: 1.0,
                bucket: pos.bucket,
                parent_eval: pos.parent_eval,
            });
        }
    }
}

/// Expand a group of same-position canonical items (occ transformed once per mode).
fn expand_grouped_into(items: &[PolItem], out: &mut Vec<PolItem>) {
    if items.is_empty() {
        return;
    }
    let r0 = &items[0];
    for mode in 0..8usize {
        let occ0 = crate::geom::transform_bb(r0.occ0, mode);
        let occ1 = crate::geom::transform_bb(r0.occ1, mode);
        let blk = crate::geom::transform_bb(r0.blk, mode);
        let map = &crate::mapper::MAPS[mode];
        for r in items {
            out.push(PolItem {
                occ0,
                occ1,
                blk,
                from: if r.from >= 0 { map[r.from as usize] as i16 } else { -1 },
                to: map[r.to as usize],
                ..*r
            });
        }
    }
}

fn pv0_string(b: &Board, best: u16) -> String {
    let sqname = |sq: u8| -> String {
        let c = (b'a' + sq % 7) as char;
        let r = (b'1' + sq / 7) as char;
        format!("{c}{r}")
    };
    if best == 0xFFF {
        return "pass".to_string();
    }
    let (from, to, is_clone, _) = crate::data::unpack12(best);
    if is_clone {
        let src = (box1(1u64 << to) & b.occ[b.turn as usize]).trailing_zeros() as u8;
        format!("{}{}", sqname(src), sqname(to))
    } else {
        format!("{}{}", sqname(from as u8), sqname(to))
    }
}

/// Collect capped val items from a dedicated val .tdat (strided across the whole
/// file; parent from .chains when present, sequential prev-row otherwise).
fn collect_val_tdat(stem: &str, sidecar: Option<&std::path::Path>, nn: &titanium::nnue::Nnue, cap_pos: usize) -> Result<Vec<PolItem>, String> {
    use std::io::{BufReader, Read};
    let tdat_path = if stem.ends_with(".tdat") { stem.to_string() } else { format!("{stem}.tdat") };
    let total = (std::fs::metadata(&tdat_path).map_err(|e| e.to_string())?.len() / 48) as usize;
    let stride = (total / cap_pos.max(1)).max(1);
    let chains_path = format!("{}.chains", stem.trim_end_matches(".tdat"));
    let chains: Vec<crate::gamedata::Chain> = if std::path::Path::new(&chains_path).exists() {
        crate::gamedata::read_chains(&chains_path)?.1
    } else {
        Vec::new()
    };
    let mut rdr = BufReader::with_capacity(1 << 20, std::fs::File::open(&tdat_path).map_err(|e| e.to_string())?);
    let mut sdr: Option<BufReader<std::fs::File>> = match sidecar {
        Some(p) => Some(BufReader::with_capacity(1 << 20, std::fs::File::open(p).map_err(|e| e.to_string())?)),
        None => None,
    };
    let mut out: Vec<PolItem> = Vec::new();
    let mut prev: Option<Board> = None;
    let mut chain_idx = 0usize;
    let mut in_chain = 0usize;
    let mut rec = [0u8; 48];
    for row in 0..total {
        rdr.read_exact(&mut rec).map_err(|e| e.to_string())?;
        let mut sentry: Option<i16> = None;
        let best = if let Some(sd) = sdr.as_mut() {
            let mut e4 = [0u8; 4];
            sd.read_exact(&mut e4).map_err(|e| e.to_string())?;
            sentry = Some(i16::from_le_bytes(e4[2..4].try_into().unwrap()));
            u16::from_le_bytes(e4[0..2].try_into().unwrap())
        } else {
            let m24 = u32::from_le_bytes([rec[45], rec[46], rec[47], 0]);
            (m24 & 0xFFF) as u16
        };
        if !chains.is_empty() {
            while chain_idx < chains.len() && in_chain >= chains[chain_idx].len as usize {
                chain_idx += 1;
                in_chain = 0;
                prev = None;
            }
        }
        let o0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
        let o1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        let board = Board::from_occ(o0, o1, 0, rec[40]);
        let st = (o0 | o1).count_ones();
        if row % stride == 0 && best != 0 && st >= 5 && st < 49 {
            let pv0 = pv0_string(&board, best);
            let parent = if chains.is_empty() { None } else if in_chain > 0 { prev } else { None };
            let mut items: Vec<PolItem> = Vec::new();
            crate::pol2_train::items_for_parent(&board, parent.as_ref(), &pv0, row as u32, &mut items);
            let bk = pol3_bucket(o0, o1, 0, board.empty().count_ones() as usize);
            let pe = match sentry {
                Some(cp) => cp as f32,
                None => nn.eval_with_dis(&board, 0).0 as f32,
            };
            for it in &mut items {
                it.bucket = bk;
                it.parent_eval = pe;
            }
            out.extend(items);
            if out.len() >= cap_pos * 64 {
                break;
            }
        }
        prev = Some(board);
        in_chain += 1;
    }
    Ok(out)
}

#[derive(Clone)]
enum Pol3Source {
    Mem { rows: Arc<Vec<PolItem>>, expanded: bool },
    RootQ { pos: Arc<Vec<CompactPos>> },
    Tdat {
        stem: String,
        sidecar: Option<std::path::PathBuf>,
        nn: Arc<titanium::nnue::Nnue>,
        total_rows: usize,
        max_rows: usize,
        chains: Arc<Vec<crate::gamedata::Chain>>,
    },
}

#[derive(Clone)]
struct Pol3Reader {
    source: Pol3Source,
    seed: u64,
    epoch: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

fn tdat_pass(
    stem: &str,
    sidecar: Option<&std::path::Path>,
    nn: &titanium::nnue::Nnue,
    chains: &[crate::gamedata::Chain],
    eff_rows: usize,
    epoch_seed: u64,
    skip_rows: usize,
    f: &mut dyn FnMut(&[PolItem]) -> bool,
) -> bool {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    let tdat_path = if stem.ends_with(".tdat") { stem.to_string() } else { format!("{stem}.tdat") };
    let mut rdr = BufReader::with_capacity(4 << 20, std::fs::File::open(&tdat_path).expect("tdat open"));
    let mut pf = std::fs::File::open(&tdat_path).expect("tdat parent open");
    let mut sdr: Option<BufReader<std::fs::File>> = sidecar.map(|p| BufReader::with_capacity(1 << 20, std::fs::File::open(p).expect("sidecar open")));
    const BLOCK: usize = 4096;
    let n_blocks = (eff_rows + BLOCK - 1) / BLOCK;
    let mut border: Vec<usize> = (0..n_blocks).collect();
    shuffle_with(&mut border, epoch_seed);
    let mut rowbuf = vec![0u8; BLOCK * 48];
    let mut sidebuf = vec![0u8; BLOCK * 4];
    let mut buf: Vec<PolItem> = Vec::with_capacity(8192);
    let mut pos_items: Vec<PolItem> = Vec::new();
    let mut emitted = 0usize;
    for &blk in &border {
        let start = blk * BLOCK;
        let count = BLOCK.min(eff_rows - start);
        rdr.seek(SeekFrom::Start((start as u64) * 48)).expect("seek tdat");
        rdr.read_exact(&mut rowbuf[..count * 48]).expect("read tdat block");
        if let Some(sd) = sdr.as_mut() {
            sd.seek(SeekFrom::Start((start as u64) * 4)).expect("seek sidecar");
            sd.read_exact(&mut sidebuf[..count * 4]).expect("read sidecar block");
        }
        for j in 0..count {
            let row = start + j;
            if emitted < skip_rows {
                emitted += 1;
                continue;
            }
            emitted += 1;
            let rec = &rowbuf[j * 48..(j + 1) * 48];
            let o0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            let o1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
            let turn = rec[40];
            let (best, side_cp) = if sdr.is_some() {
                let e = &sidebuf[j * 4..(j + 1) * 4];
                (u16::from_le_bytes(e[0..2].try_into().unwrap()), Some(i16::from_le_bytes(e[2..4].try_into().unwrap())))
            } else {
                let m24 = u32::from_le_bytes([rec[45], rec[46], rec[47], 0]);
                ((m24 & 0xFFF) as u16, None)
            };
            let st = (o0 | o1).count_ones();
            if best == 0 || st < 5 || st >= 49 {
                continue;
            }
            let board = Board::from_occ(o0, o1, 0, turn);
            let parent: Option<Board> = if chains.is_empty() {
                None
            } else {
                let ci = chains.partition_point(|c| (c.start as usize) <= row);
                if ci == 0 {
                    None
                } else {
                    let ch = &chains[ci - 1];
                    let cs = ch.start as usize;
                    if row > cs && row < cs + (ch.len as usize) {
                        if j > 0 {
                            // Parent row is the previous row in this same block buffer.
                            let pb = &rowbuf[(j - 1) * 48..j * 48];
                            Some(Board::from_occ(u64::from_le_bytes(pb[0..8].try_into().unwrap()), u64::from_le_bytes(pb[8..16].try_into().unwrap()), 0, pb[40]))
                        } else {
                            let mut pb = [0u8; 48];
                            pf.seek(SeekFrom::Start(((row - 1) as u64) * 48)).expect("seek parent");
                            pf.read_exact(&mut pb).expect("read parent");
                            Some(Board::from_occ(u64::from_le_bytes(pb[0..8].try_into().unwrap()), u64::from_le_bytes(pb[8..16].try_into().unwrap()), 0, pb[40]))
                        }
                    } else {
                        None
                    }
                }
            };
            let pv0 = pv0_string(&board, best);
            pos_items.clear();
            crate::pol2_train::items_for_parent(&board, parent.as_ref(), &pv0, row as u32, &mut pos_items);
            if pos_items.is_empty() {
                continue;
            }
            let bk = pol3_bucket(o0, o1, 0, board.empty().count_ones() as usize);
            let pe = match side_cp {
                Some(cp) => cp as f32,
                None => nn.eval_with_dis(&board, 0).0 as f32,
            };
            for it in &mut pos_items {
                it.bucket = bk;
                it.parent_eval = pe;
            }
            expand_grouped_into(&pos_items, &mut buf);
            if buf.len() >= 8192 {
                if f(&buf) {
                    return true;
                }
                buf.clear();
            }
        }
    }
    if !buf.is_empty() && f(&buf) {
        return true;
    }
    false
}

impl bullet_trainer::reader::DataReader<PolItem> for Pol3Reader {
    fn read_chunks<F: FnMut(&[PolItem]) -> bool>(&self, skip_count: usize, mut f: F) {
        match &self.source {
            Pol3Source::Mem { rows, expanded } => {
                let mut s = (self.seed ^ (skip_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
                let mut next = move || {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    s
                };
                let n = rows.len();
                let mut idx: Vec<usize> = (0..n).collect();
                loop {
                    for i in (1..n).rev() {
                        idx.swap(i, (next() % (i as u64 + 1)) as usize);
                    }
                    let mut buf: Vec<PolItem> = Vec::with_capacity(8192);
                    for chunk in idx.chunks(8192) {
                        buf.clear();
                        if *expanded {
                            buf.extend(chunk.iter().map(|&i| rows[i]));
                        } else {
                            for &i in chunk {
                                expand_grouped_into(std::slice::from_ref(&rows[i]), &mut buf);
                            }
                        }
                        if f(&buf) {
                            return;
                        }
                    }
                }
            }
            Pol3Source::RootQ { pos } => {
                let n_pos = pos.len();
                const BLOCK: usize = 4096;
                let n_blocks = (n_pos + BLOCK - 1) / BLOCK;
                loop {
                    let ep = self.epoch.load(std::sync::atomic::Ordering::Relaxed);
                    let mut border: Vec<usize> = (0..n_blocks).collect();
                    shuffle_with(&mut border, splitmix64(self.seed ^ ep.wrapping_mul(0x9E3779B97F4A7C15)));
                    let mut buf: Vec<PolItem> = Vec::with_capacity(8192);
                    let mut emitted = 0usize;
                    let mut stop = false;
                    'outer: for &blk in &border {
                        let start = blk * BLOCK;
                        let end = (start + BLOCK).min(n_pos);
                        for pi in start..end {
                            if emitted < skip_count {
                                emitted += 1;
                                continue;
                            }
                            emitted += 1;
                            expand_compact_into(&pos[pi], pi as u32, &mut buf);
                            if buf.len() >= 8192 {
                                if f(&buf) {
                                    stop = true;
                                    break 'outer;
                                }
                                buf.clear();
                            }
                        }
                    }
                    if stop {
                        return;
                    }
                    if !buf.is_empty() && f(&buf) {
                        return;
                    }
                    self.epoch.store(ep + 1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            Pol3Source::Tdat { stem, sidecar, nn, total_rows, max_rows, chains } => {
                let eff = (*total_rows).min(*max_rows);
                loop {
                    let ep = self.epoch.load(std::sync::atomic::Ordering::Relaxed);
                    let seed = splitmix64(self.seed ^ ep.wrapping_mul(0x9E3779B97F4A7C15));
                    if tdat_pass(stem, sidecar.as_deref(), nn, chains, eff, seed, skip_count, &mut f) {
                        return;
                    }
                    self.epoch.store(ep + 1, std::sync::atomic::Ordering::Relaxed);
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
    let ids_cache: Arc<std::sync::Mutex<std::collections::HashMap<(u64, u64, u64, u8), [u16; 49]>>> =
        Arc::new(std::sync::Mutex::new(std::collections::HashMap::with_capacity(8192)));
    let mapper = ModelInputsMapper::build(
        &inputs,
        move |r: &PolItem, _step, ((((((((((ed, es), odoh), osoh), cheap), flipoh), distoh), jf), target), wt), bucket)| {
            let b = Board::from_occ(r.occ0, r.occ1, r.blk, r.turn);
            // Per-position tuple-ID cache (D2471/Gemini Q2): items of one position are
            // consecutive in reader emission, so BorderD4 extraction runs once per
            // (position, orientation) instead of once per move (~55x redundant work).
            let key = (r.occ0, r.occ1, r.blk, r.turn);
            let mut ids = [0u16; 49];
            {
                let mut c = ids_cache.lock().unwrap();
                match c.get(&key) {
                    Some(v) => ids = *v,
                    None => {
                        titanium::pat3::extract_49_border_d4(b.occ[0], b.occ[1], &mut ids);
                        if c.len() >= 65536 {
                            c.clear();
                        }
                        c.insert(key, ids);
                    }
                }
            }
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
    let defn = ModelDefinition::build(&inputs, move |b, ((((((((((ed, es), odoh), osoh), cheap), flipoh), distoh), jf), target), wt), bucket)| {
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
        let st = (c0 | c1).count_ones();
        if st < 5 || st >= 49 {
            continue;
        }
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
    let mut rows: Vec<(u64, u64, u8, u16)> = Vec::with_capacity(total.min(max_pos.saturating_add(1)));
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
            if rows.len() > max_pos.saturating_add(65536) {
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
        let st = (o0 | o1).count_ones();
        if best == 0 || st < 5 || st >= 49 {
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

pub(crate) fn resolve_pol3_max_pos(explicit: Option<u64>, experiment: &Option<String>) -> Result<usize, String> {
    if experiment.is_none() && explicit.is_some() {
        return Err("standard pol3 trains on the FULL dataset; --max-pos is refused without --experiment NAME + explicit user approval (LAWS A13)".into());
    }
    Ok(explicit.map(|v| v as usize).unwrap_or(usize::MAX))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |n: &str| crate::flag_str(args, n);
    let games_s = f("--games").unwrap_or_default();
    let trunk_path = f("--trunk").ok_or("--trunk <t5b4p_routea.tnn> required")?;
    let out = f("--out").ok_or("--out <dir> required")?;
    let experiment = f("--experiment");
    let qat_mode = args.iter().any(|a| a == "--qat");
    let max_pos = resolve_pol3_max_pos(crate::flag_u64(args, "--max-pos"), &experiment)?;
    let bs = crate::flag_u64(args, "--bs").unwrap_or(4096) as usize;
    let lr0 = crate::flag_f64(args, "--lr").unwrap_or(2e-3) as f32;
    let seed = crate::flag_u64(args, "--seed").unwrap_or(7);
    let max_epochs = crate::flag_u64(args, "--max-epochs").unwrap_or(if qat_mode { 3 } else { 40 }) as usize;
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
    let nn = std::sync::Arc::new(titanium::nnue::Nnue::load(&trunk_path).map_err(|e| format!("load trunk net {trunk_path}: {e}"))?);
    let games_empty = games_s.trim().is_empty();
    let rootq_only = f("--rootq").is_some() && f("--tdat").is_none() && games_empty;
    let tdat_only = f("--tdat").is_some() && f("--rootq").is_none() && games_empty;
    let paths: Vec<String> = games_s.split(',').map(|s| s.trim().to_string()).collect();
    let mut all_games = if rootq_only || tdat_only { Vec::new() } else if paths.iter().any(|p| !p.is_empty()) { load_items(&paths, max_pos)? } else { Vec::new() };
    stamp_v2(&mut all_games, &nn);
    let tau = crate::flag_f64(args, "--tau").unwrap_or(30.0) as f32;
    // --rootq accepts a comma-separated list of frame files (shards); pos_id is
    // offset per file so position groups stay contiguous for stamp/split.
    let mut rootq_items: Vec<PolItem> = Vec::new();
    if let Some(p) = f("--rootq").filter(|_| !rootq_only && !tdat_only) {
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
    let mut tdat_items: Vec<PolItem> = match f("--tdat").filter(|_| !tdat_only) {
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
    let qseed = if qat_mode { seed ^ 0x51ab } else { seed };
    // Source selection (D2464/D2471): single-source streaming modes (root-q compact
    // RAM / tdat disk stream + on-the-fly per-position 8x D4) vs the legacy blended
    // in-RAM path (games and/or both sources, expand upfront).
    let (reader, val_rows, n_train, n_all): (Pol3Reader, Vec<PolItem>, usize, usize) = if rootq_only {
        let mut train_pos: Vec<CompactPos> = Vec::new();
        let mut val_pos: Vec<CompactPos> = Vec::new();
        for path in f("--rootq").unwrap().split(',').filter(|s| !s.is_empty()) {
            let poss = load_rootq_compact(path, tau, max_pos, &nn)?;
            for p in poss {
                let h = splitmix64(p.occ0 ^ p.occ1.wrapping_mul(0x100000001b3) ^ (p.turn as u64).wrapping_mul(0x9E3779B97F4A7C15));
                if h % 20 == 0 { val_pos.push(p) } else { train_pos.push(p) }
            }
        }
        let n_train: usize = train_pos.iter().map(|p| p.moves.len() * 8).sum();
        let stride = (val_pos.len() / 20_000).max(1);
        let mut val_rows: Vec<PolItem> = Vec::new();
        for (vi, p) in val_pos.iter().enumerate().filter(|(i, _)| i % stride == 0) {
            compact_pos_items(p, vi as u32, &mut val_rows);
        }
        let n_all = train_pos.len() + val_pos.len();
        (
            Pol3Reader { source: Pol3Source::RootQ { pos: Arc::new(train_pos) }, seed: qseed, epoch: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)) },
            val_rows,
            n_train,
            n_all,
        )
    } else if tdat_only {
        let stem = f("--tdat").unwrap();
        let sidecar = f("--best-sidecar").map(std::path::PathBuf::from);
        let val_tdat = f("--val-tdat").ok_or("--tdat streaming mode needs --val-tdat <stem> (dedicated val file, D2471)")?;
        let val_sidecar = f("--val-sidecar").map(std::path::PathBuf::from);
        let val_rows = collect_val_tdat(&val_tdat, val_sidecar.as_deref(), &nn, 50_000)?;
        let tdat_path = if stem.ends_with(".tdat") { stem.clone() } else { format!("{stem}.tdat") };
        let total_rows = (std::fs::metadata(&tdat_path).map_err(|e| e.to_string())?.len() / 48) as usize;
        let chains_path = format!("{}.chains", stem.trim_end_matches(".tdat"));
        let chains: Vec<crate::gamedata::Chain> = if std::path::Path::new(&chains_path).exists() {
            crate::gamedata::read_chains(&chains_path)?.1
        } else {
            Vec::new()
        };
        let eff = total_rows.min(max_pos);
        let n_train = eff * 55 * 8;
        (
            Pol3Reader {
                source: Pol3Source::Tdat { stem, sidecar, nn: nn.clone(), total_rows, max_rows: max_pos, chains: Arc::new(chains) },
                seed: qseed,
                epoch: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            },
            val_rows,
            n_train,
            eff,
        )
    } else {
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
        (
            Pol3Reader { source: Pol3Source::Mem { rows: Arc::new(train_rows), expanded: true }, seed: qseed, epoch: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)) },
            val_rows,
            n_train,
            n_all,
        )
    };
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
    // reader bound by the source match above (streaming or legacy Mem).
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

#[cfg(test)]
mod tests {
    use super::resolve_pol3_max_pos;

    #[test]
    fn pol3_standard_path_uses_full_dataset_and_refuses_max_pos() {
        assert_eq!(resolve_pol3_max_pos(None, &None).unwrap(), usize::MAX);
        let err = resolve_pol3_max_pos(Some(1_000_000), &None).unwrap_err();
        assert!(err.contains("--max-pos"), "got: {err}");
        assert_eq!(
            resolve_pol3_max_pos(Some(1000), &Some("smoke".into())).unwrap(),
            1000
        );
    }
}
