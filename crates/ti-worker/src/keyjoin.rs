//! D1694: read-only key join of label slices against a packed dataset (no writes, no merges).
//!
//! Answers, for LTC (Titanium 1 s) and Zataxx annotation slices:
//!   * how many positions are already in the head of the base, absent, or inside the held-out tail,
//!   * how much of the base's 40-47 and 48+ stone rows those hits cover,
//!   * mean/median |cp_new - cp_old| on the LTC hits (the row's cp is the base's current label).
//!
//!   ti keyjoin --base train_v20 [--tail 1528091] [--ltc F.tsv] [--zx "a.tsv,b.tsv"]
use std::collections::HashSet;

fn occ_key(o0: u64, o1: u64) -> u64 {
    crate::gamedata::pos_key(o0, o1, 0)
}

fn parse_hex(s: &str) -> Option<u64> {
    u64::from_str_radix(s.trim(), 16).ok()
}

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let base = f("--base").ok_or("usage: ti keyjoin --base STEM [--tail N] [--ltc F.tsv] [--zx \"a.tsv,b.tsv\"]")?;
    let tail_rows = f("--tail").and_then(|v| v.parse::<u64>().ok()).unwrap_or(1_528_091);

    let path = if base.ends_with(".tdat") { base.clone() } else { format!("{base}.tdat") };
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let n = bytes.len() / 48;
    if n == 0 {
        return Err(format!("{path}: empty or not 48-byte records"));
    }
    let head = n.saturating_sub(tail_rows as usize);

    // key -> (cp, stones) for the head; tail keys only need membership
    let mut headmap: Vec<(u64, f32, u8)> = Vec::with_capacity(head);
    let mut tailset: HashSet<u64> = HashSet::with_capacity(tail_rows as usize);
    let (mut h40, mut h48) = (0u64, 0u64);
    for i in 0..n {
        let r = &bytes[i * 48..i * 48 + 48];
        let o0 = u64::from_le_bytes(r[0..8].try_into().unwrap());
        let o1 = u64::from_le_bytes(r[8..16].try_into().unwrap());
        let cp = f32::from_le_bytes(r[20..24].try_into().unwrap());
        let k = occ_key(o0, o1);
        if i < head {
            let st = (o0 | o1).count_ones() as u8;
            if st >= 40 {
                if st >= 48 { h48 += 1 } else { h40 += 1 }
            }
            headmap.push((k, cp, st));
        } else {
            tailset.insert(k);
        }
    }
    headmap.sort_unstable_by_key(|x| x.0);
    eprintln!("keyjoin: {} rows = head {} + tail {}", n, head, n - head);
    println!("base head rows at >= 40 stones: 40-47 = {h40} | 48+ = {h48}");

    let lookup = |k: u64| -> Option<(f32, u8)> {
        match headmap.binary_search_by_key(&k, |x| x.0) {
            Ok(i) => Some((headmap[i].1, headmap[i].2)),
            Err(_) => None,
        }
    };

    let report = |tag: &str, keys: &[(u64, Option<i32>, u8, String)], diff: bool| {
        let (mut present, mut absent, mut intail) = (0u64, 0u64, 0u64);
        let (mut hit40, mut hit48) = (0u64, 0u64);
        let mut dcps: Vec<f32> = Vec::new();
        for (k, cp_new, st, _) in keys {
            if let Some((cp_old, _)) = lookup(*k) {
                present += 1;
                if *st >= 48 { hit48 += 1 } else { hit40 += 1 }
                if diff {
                    if let Some(cn) = cp_new {
                        dcps.push((*cn as f32 - cp_old).abs());
                    }
                }
            } else if tailset.contains(k) {
                intail += 1;
            } else {
                absent += 1;
            }
        }
        let pct = |h: u64, tot: u64| if tot == 0 { 0.0 } else { 100.0 * h as f64 / tot as f64 };
        println!("\n{tag}: {} rows -> present {present}, absent {absent}, in held-out tail {intail}",
            keys.len());
        println!("  coverage of base endgame rows: 40-47 {hit40} = {:.3}% of {h40} | 48+ {hit48} = {:.3}% of {h48}",
            pct(hit40, h40), pct(hit48, h48));
        if diff && !dcps.is_empty() {
            dcps.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = dcps.iter().sum::<f32>() / dcps.len() as f32;
            let med = dcps[dcps.len() / 2];
            let p90 = dcps[(dcps.len() * 9) / 10];
            let big = dcps.iter().filter(|d| **d >= 500.0).count();
            println!("  |cp_new - cp_old|: mean {mean:.1} | median {med:.1} | p90 {p90:.1} | >=500 cp: {big} ({:.1}%)",
                100.0 * big as f32 / dcps.len() as f32);
        }
    };

    if let Some(p) = f("--ltc") {
        let txt = std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?;
        let mut keys = Vec::new();
        for line in txt.lines().skip(1) {
            let c: Vec<&str> = line.split('\t').collect();
            if c.len() < 7 { continue }
            let (Some(o0), Some(o1)) = (parse_hex(c[2]), parse_hex(c[3])) else { continue };
            let st: u8 = c[5].parse().unwrap_or(0);
            let sc: i32 = c[6].parse().unwrap_or(0);
            keys.push((occ_key(o0, o1), Some(sc), st, c[10].to_string()));
        }
        report("LTC (Titanium 1 s)", &keys, true);
    }

    if let Some(spec) = f("--zx") {
        let mut keys = Vec::new();
        for p in spec.split(',').filter(|s| !s.is_empty()) {
            let txt = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
            for line in txt.lines().skip(1) {
                let c: Vec<&str> = line.split('\t').collect();
                if c.len() < 7 { continue }
                if c[6] != "drop" { continue } // proven rows are already merged as proof_kind 6
                let (Some(o0), Some(o1)) = (parse_hex(c[0]), parse_hex(c[1])) else { continue };
                let st: u8 = c[4].parse().unwrap_or(0);
                keys.push((occ_key(o0, o1), None, st, String::new()));
            }
        }
        report("Zataxx drops", &keys, false);
    }
    Ok(())
}
