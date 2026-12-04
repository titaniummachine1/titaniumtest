//! `ti data slice-policy`: asymmetric cut-node policy slicing (D2124/D2132/D2138).
//! Reads armD roots TSV(s) in deterministic order, keep-first dedupes on exact
//! canonical `(occ0, occ1)` (mover-first D4 form, `turn` is identically 0),
//! drops malformed / mate-scale / pass / single-move rows, then writes the
//! four Stage-1 arm slices plus the full distribution report the spec gates on.
//! Single-threaded: keep-first order must be deterministic.
//!
//! Usage: ti data slice-policy --in A.tsv[,B.tsv,...] --out-dir DIR
//!          [--arm-d-max-cp 530] [--phase-cap N] [--combined STEM.tsv]
//! A row lands in every arm whose band includes it (bands nest: A ⊇ B ⊇ C ⊇ D
//! except D's upper cap). mate-scale rows (|score| >= 98000) never train.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::ExitCode;

const MATE_CP: i32 = 98_000;
const ARM_B_FLOOR_CP: i64 = -249;
const ARM_C_FLOOR_CP: i64 = 0;

/// Stones phase bucket: [0,10), [10,20), [20,30), [30,40), [40,50].
fn phase_bucket(stones: u32) -> usize {
    ((stones / 10).min(4)) as usize
}

/// Bitmask of arms a kept row belongs to: bit0=A, bit1=B, bit2=C, bit3=D.
fn arm_mask(score_cp: i64, max_cp: i64) -> u8 {
    let mut m = 0x01u8; // A: every non-mate row
    if score_cp >= ARM_B_FLOOR_CP {
        m |= 0x02;
    }
    if score_cp >= ARM_C_FLOOR_CP {
        m |= 0x04;
        if score_cp <= max_cp {
            m |= 0x08;
        }
    }
    m
}

/// Parsed label row (only the columns the slicer needs).
struct SliceRow {
    occ0: u64,
    occ1: u64,
    turn: u8,
    stones: u32,
    score: i64,
    code: u64,
}

fn parse_row(c: &[&str]) -> Option<SliceRow> {
    if c.len() != 16 {
        return None;
    }
    Some(SliceRow {
        occ0: u64::from_str_radix(c[2].trim(), 16).ok()?,
        occ1: u64::from_str_radix(c[3].trim(), 16).ok()?,
        turn: c[4].trim().parse::<u8>().ok().filter(|&t| t <= 1)?,
        stones: c[5].trim().parse::<u32>().ok()?,
        score: c[6].trim().parse::<i64>().ok()?,
        code: c[11].trim().parse::<u64>().ok()?,
    })
}

/// Legal-move count on the row's board. `blockers` is NOT in the TSV, so this
/// uses blockers=0 (an upper bound, matching `ltc.rs`' own reconstruction);
/// positions kept by this check may still be trivial, which the score bands
/// and phase audit catch downstream.
fn legal_move_count(r: &SliceRow) -> usize {
    let b = titanium::Board::from_occ(r.occ0, r.occ1, 0, r.turn);
    b.legal_moves().len()
}

pub fn run_slice_policy(args: &[String]) -> ExitCode {
    let f = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let Some(inputs) = f("--in") else {
        eprintln!("usage: ti data slice-policy --in A.tsv[,B.tsv,...] --out-dir DIR [--arm-d-max-cp 530] [--phase-cap N] [--combined STEM.tsv]");
        return ExitCode::FAILURE;
    };
    let Some(out_dir) = f("--out-dir") else {
        eprintln!("usage: ti data slice-policy --in A.tsv[,B.tsv,...] --out-dir DIR [--arm-d-max-cp 530] [--phase-cap N] [--combined STEM.tsv]");
        return ExitCode::FAILURE;
    };
    let max_cp = f("--arm-d-max-cp").and_then(|v| v.parse::<i64>().ok()).unwrap_or(530);
    let phase_cap = f("--phase-cap").and_then(|v| v.parse::<u64>().ok()).unwrap_or(u64::MAX);
    let combined_path: Option<String> = f("--combined");
    let files: Vec<&str> = inputs.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    if files.is_empty() {
        eprintln!("slice-policy: no input files");
        return ExitCode::FAILURE;
    }
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("slice-policy: cannot create {out_dir}: {e}");
        return ExitCode::FAILURE;
    }

    // ---- pass 1: score distribution + vocabulary (streaming, no row retention)
    let mut scores: Vec<i32> = Vec::new();
    let mut stones_all = [0u64; 5];
    let mut n_malformed = 0u64;
    let mut n_rows = 0u64;
    for path in &files {
        let fh = match fs::File::open(path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("slice-policy: cannot open {path}: {e}");
                return ExitCode::FAILURE;
            }
        };
        for (li, line) in BufReader::new(fh).lines().enumerate() {
            let line = match line {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("slice-policy: read error {path}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if li == 0 && line.starts_with("game\t") {
                continue;
            }
            n_rows += 1;
            let c: Vec<&str> = line.split('\t').collect();
            let Some(r) = parse_row(&c) else {
                n_malformed += 1;
                continue;
            };
            if r.score.unsigned_abs() as i64 > i32::MAX as i64 {
                n_malformed += 1;
                continue;
            }
            scores.push(r.score as i32);
            stones_all[phase_bucket(r.stones)] += 1;
        }
    }
    scores.sort_unstable();
    let pct = |p: f64| -> i32 {
        if scores.is_empty() {
            return 0;
        }
        scores[((scores.len() - 1) as f64 * p).round() as usize]
    };
    println!("slice-policy: pass 1: {n_rows} rows (malformed {n_malformed})");
    println!(
        "slice-policy: score percentiles: min={} p5={} p10={} p25={} p50={} p75={} p90={} p95={} p99={} max={}",
        scores.first().copied().unwrap_or(0),
        pct(0.05),
        pct(0.10),
        pct(0.25),
        pct(0.50),
        pct(0.75),
        pct(0.90),
        pct(0.95),
        pct(0.99),
        scores.last().copied().unwrap_or(0),
    );
    println!(
        "slice-policy: stones buckets(all): {}",
        stones_all.iter().enumerate().map(|(i, n)| format!("b{i}={n}")).collect::<Vec<_>>().join(" ")
    );

    // ---- pass 2: keep-first dedupe + hard drops + arm writes
    let names = ["slice_A.tsv", "slice_B.tsv", "slice_C.tsv", "slice_D.tsv"];
    let mut outs: Vec<BufWriter<fs::File>> = Vec::new();
    for nm in names {
        let p = format!("{out_dir}/{nm}");
        let fh = match fs::File::create(&p) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("slice-policy: cannot write {p}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut w = BufWriter::with_capacity(1 << 20, fh);
        if let Err(e) = writeln!(w, "game\tply\tocc0\tocc1\tturn\tstones\tscore\tdepth\tnodes\tms\tmove\tcode\ttier\treason\tdecision\trolled_from") {
            eprintln!("slice-policy: header write failed: {e}");
            return ExitCode::FAILURE;
        }
        outs.push(w);
    }
    let mut combined: Option<BufWriter<fs::File>> = match combined_path {
        Some(p) => {
            let fh = match fs::File::create(&p) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("slice-policy: cannot write {p}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut w = BufWriter::with_capacity(1 << 20, fh);
            if let Err(e) = writeln!(w, "game\tply\tocc0\tocc1\tturn\tstones\tscore\tdepth\tnodes\tms\tmove\tcode\ttier\treason\tdecision\trolled_from") {
                eprintln!("slice-policy: combined header write failed: {e}");
                return ExitCode::FAILURE;
            }
            Some(w)
        }
        None => None,
    };
    let mut n_combined = 0u64;
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    let (mut n_dup, mut n_mate) = (0u64, 0u64);
    let (mut n_code0, mut n_single) = (0u64, 0u64);
    let mut n_kept = 0u64;
    let mut arm_n = [0u64; 4];
    let mut arm_stones = [[0u64; 5]; 4];
    let mut arm_capped = [0u64; 4];
    for path in &files {
        let fh = match fs::File::open(path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("slice-policy: cannot reopen {path}: {e}");
                return ExitCode::FAILURE;
            }
        };
        for (li, line) in BufReader::new(fh).lines().enumerate() {
            let line = match line {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("slice-policy: read error {path}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if li == 0 && line.starts_with("game\t") {
                continue;
            }
            let c: Vec<&str> = line.split('\t').collect();
            let Some(r) = parse_row(&c) else { continue };
            if !seen.insert((r.occ0, r.occ1)) {
                n_dup += 1;
                continue;
            }
            if let Some(w) = &mut combined {
                if let Err(e) = writeln!(w, "{line}") {
                    eprintln!("slice-policy: combined write failed: {e}");
                    return ExitCode::FAILURE;
                }
                n_combined += 1;
            }
            if r.score.abs() >= MATE_CP as i64 {
                n_mate += 1;
                continue;
            }
            if r.code == 0 {
                n_code0 += 1;
                continue;
            }
            if legal_move_count(&r) <= 1 {
                n_single += 1;
                continue;
            }
            n_kept += 1;
            let mask = arm_mask(r.score, max_cp);
            let b = phase_bucket(r.stones);
            for (a, bit) in [0x01u8, 0x02, 0x04, 0x08].iter().enumerate() {
                if mask & bit != 0 {
                    if arm_stones[a][b] >= phase_cap {
                        arm_capped[a] += 1;
                        continue;
                    }
                    arm_stones[a][b] += 1;
                    arm_n[a] += 1;
                    if let Err(e) = writeln!(outs[a], "{line}") {
                        eprintln!("slice-policy: write failed: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
        }
    }
    for mut w in outs {
        if let Err(e) = w.flush() {
            eprintln!("slice-policy: flush failed: {e}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(mut w) = combined {
        if let Err(e) = w.flush() {
            eprintln!("slice-policy: combined flush failed: {e}");
            return ExitCode::FAILURE;
        }
        println!("slice-policy: combined sanitized roots: {n_combined} rows");
    }
    println!("slice-policy: dedup dropped {n_dup} (keep-first on exact occ0/occ1)");
    println!("slice-policy: hard drops: mate-scale {n_mate}, code==0 {n_code0}, legal<=1 {n_single}");
    println!("slice-policy: kept {n_kept} rows -> A={} B={} C={} D={} (capped {})", arm_n[0], arm_n[1], arm_n[2], arm_n[3], arm_capped.iter().sum::<u64>());
    for (a, nm) in ["A", "B", "C", "D"].iter().enumerate() {
        println!(
            "slice-policy: arm {nm}: n={} stones {}",
            arm_n[a],
            arm_stones[a].iter().enumerate().map(|(i, n)| format!("b{i}={n}")).collect::<Vec<_>>().join(" ")
        );
    }
    println!("slice-policy: wrote {out_dir}/slice_{{A,B,C,D}}.tsv");
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(score: &str, code: &str) -> Vec<String> {
        // game ply occ0 occ1 turn stones score depth nodes ms move code tier reason decision rolled
        ["0", "31", "0000000000000001", "0000000000000002", "0", "40", score, "9", "4000", "100", "c3d4", code, "ARMD", "R3_accel", "keep", "-"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }
    fn cols(v: &[String]) -> Vec<&str> {
        v.iter().map(|s| s.as_str()).collect()
    }
    #[test]
    fn arm_bands_nest_and_cap() {
        assert_eq!(arm_mask(-300, 530) & 0x0E, 0); // lost: A only
        assert_eq!(arm_mask(-249, 530) & 0x0E, 0x02); // B floor
        assert_eq!(arm_mask(0, 530), 0x0F); // C + D
        assert_eq!(arm_mask(530, 530), 0x0F); // D cap inclusive
        assert_eq!(arm_mask(531, 530), 0x07); // above cap: A+B+C, no D
        assert_eq!(arm_mask(-1, 530), 0x03); // A+B
    }
    #[test]
    fn parse_rejects_malformed() {
        assert!(parse_row(&["only", "three", "cols"]).is_none());
        assert!(parse_row(&cols(&row("notanumber", "46"))).is_none());
        let good = row("+73", "46");
        let r = parse_row(&cols(&good)).expect("valid row");
        assert_eq!((r.score, r.code, r.turn), (73, 46, 0));
    }
    #[test]
    fn phase_buckets_cover_stones() {
        assert_eq!((phase_bucket(0), phase_bucket(46), phase_bucket(49)), (0, 4, 4));
    }
    #[test]
    fn legal_moves_seen_on_open_board() {
        let r = SliceRow { occ0: (1u64 << 10) | (1u64 << 20), occ1: 1u64 << 30, turn: 0, stones: 3, score: 10, code: 1 };
        assert!(legal_move_count(&r) > 1);
    }
}
