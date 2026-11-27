//! D1700: `ti hunt-guard` — the auto-switch of the hybrid labeller (Zataxx -> Titanium).
//!
//! Tails the live `*.zxlabels.tsv` capture of ONE proof-hunt batch and keeps a rolling window of the
//! last `--window` attempted candidate positions (`kind` = proof | drop). When the window is FULL and
//! the prove rate is below `--min-rate`, it writes the hunt's STOP file (default `C:/gitProjects/STOP_ALL`),
//! which `ti proof-lines` honours within seconds and the batch driver checks between batches.
//! A full window is required before the first decision, so cold-start variance cannot trip the switch.
//!
//!   ti hunt-guard --zx FILE.zxlabels.tsv [--window 1000] [--min-rate 0.5] [--stop FILE] [--poll-ms 2000]
//!
//! The file is tailed incrementally (byte offset + partial-line buffer); nothing is rewritten.
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub fn run(args: &[String]) -> Result<(), String> {
    let f = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let zx = f("--zx").ok_or(
        "usage: ti hunt-guard --zx FILE.zxlabels.tsv [--window 1000] [--min-rate 0.5] [--stop FILE] [--poll-ms 2000]",
    )?;
    let window = f("--window").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1000).max(1);
    let min_rate = f("--min-rate").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.5);
    let stop = f("--stop").unwrap_or_else(|| "C:/gitProjects/STOP_ALL".into());
    let poll = f("--poll-ms").and_then(|v| v.parse::<u64>().ok()).unwrap_or(2000).max(100);
    let report = format!("{}.report.txt", zx.trim_end_matches(".zxlabels.tsv"));
    eprintln!("hunt-guard: {zx} | window {window} | min rate {min_rate:.2} | stop {stop} | poll {poll} ms");
    let mut pos = 0u64;
    let mut rest = String::new();
    let mut w: VecDeque<u8> = VecDeque::with_capacity(window);
    let (mut seen, mut proofs) = (0u64, 0u64);
    let mut idle = 0u32;
    loop {
        let p = Path::new(&zx);
        if !p.exists() {
            std::thread::sleep(std::time::Duration::from_millis(poll));
            continue;
        }
        let mut fh = std::fs::File::open(p).map_err(|e| format!("{zx}: {e}"))?;
        fh.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut buf = String::new();
        fh.read_to_string(&mut buf).map_err(|e| e.to_string())?;
        if !buf.is_empty() {
            pos += buf.len() as u64;
            idle = 0;
            rest.push_str(&buf);
            let mut lines: Vec<String> = rest.split('\n').map(|s| s.to_string()).collect();
            rest = lines.pop().unwrap_or_default();
            for line in lines {
                let t = line.trim();
                if t.is_empty() || t.starts_with("occ0") {
                    continue;
                }
                let c: Vec<&str> = t.split('\t').collect();
                if c.len() < 7 {
                    continue;
                }
                let ok = match c[6] {
                    "proof" => 1u8,
                    "drop" => 0u8,
                    _ => continue,
                };
                seen += 1;
                proofs += ok as u64;
                w.push_back(ok);
                while w.len() > window {
                    w.pop_front();
                }
                if w.len() == window {
                    let rate = w.iter().map(|&x| x as u64).sum::<u64>() as f64 / window as f64;
                    if seen % 200 == 0 {
                        eprintln!(
                            "hunt-guard: {seen} positions ({proofs} proofs, {:.1}% overall) | last-{window} rate {:.3}",
                            if seen == 0 { 0.0 } else { 100.0 * proofs as f64 / seen as f64 },
                            rate
                        );
                    }
                    if rate < min_rate {
                        std::fs::write(&stop, b"").map_err(|e| format!("{stop}: {e}"))?;
                        eprintln!(
                            "hunt-guard: STOP — last-{window} prove rate {:.3} < {:.2} after {seen} positions -> {stop}",
                            rate, min_rate
                        );
                        return Ok(());
                    }
                }
            }
            continue;
        }
        idle += 1;
        if idle >= 3 && Path::new(&report).exists() {
            eprintln!("hunt-guard: {report} exists and the capture stopped growing ({idle} idle polls); exiting");
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(poll));
    }
}
