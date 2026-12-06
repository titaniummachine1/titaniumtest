//! LAWS A14 (user D1305-D1307): every job stops SAFELY when asked and keeps its progress.
//!
//! Stop files (either one stops the job):
//!   * `<run dir>/STOP`            -- stop this one run (the run's output / save folder)
//!   * `C:/gitProjects/STOP_ALL`   -- stop everything (`docs/analysis/stop_all.ps1` creates it, waits, then removes it);
//!     override the path with the environment variable `TI_STOP_ALL` (tests).
//! Pause files (D2255, user 2026-12-05): a timed pause, NOT a stop. The file's content is the
//! ISO-8601 / `YYYY-MM-DD HH:MM[:SS]` timestamp when work may continue:
//!   * `<run dir>/PAUSE`           -- pause this one run
//!   * `C:/gitProjects/PAUSE_ALL`  -- pause everything (override with `TI_PAUSE_ALL`, tests)
//! While now < timestamp the job parks (it starts no new unit of work); at/after the timestamp
//! the job itself deletes the pause file, logs RESUME and continues the SAME run. STOP wins
//! over PAUSE. A missing/unparseable timestamp is treated as far future (fail-safe: a broken
//! pause file never silently resumes; remove the file or write a valid timestamp).
//! Trainers save their best weights + a full checkpoint and exit; gates start no new pair, keep every finished game and
//! still write their summary; generators start no new game. Checkpoints are written atomically (tmp + rename), so a power
//! cut during a write never leaves a broken file.
use std::path::{Path, PathBuf};

pub const STOP_ALL_DEFAULT: &str = "C:/gitProjects/STOP_ALL";
pub const PAUSE_ALL_DEFAULT: &str = "C:/gitProjects/PAUSE_ALL";

pub fn stop_all_path() -> PathBuf {
    std::env::var("TI_STOP_ALL").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(STOP_ALL_DEFAULT))
}

/// Some(file that asked for the stop) when the job must stop now.
pub fn requested(run_dir: Option<&Path>) -> Option<String> {
    let all = stop_all_path();
    if all.exists() {
        return Some(all.display().to_string());
    }
    if let Some(d) = run_dir {
        let p = d.join("STOP");
        if p.exists() {
            return Some(p.display().to_string());
        }
    }
    // a parent job (e.g. `ti spsa`) passes its own run folder to the child processes it starts
    if let Ok(d) = std::env::var("TI_STOP_DIR") {
        let p = Path::new(&d).join("STOP");
        if p.exists() {
            return Some(p.display().to_string());
        }
    }
    None
}

/// Why the job is parked right now (D2255 timed pause).
pub enum PauseHold {
    /// now < until: sleep this long, then re-check.
    Until(std::time::Duration),
    /// The pause file exists but its timestamp is in the past: the caller deletes it and resumes.
    Expired(std::path::PathBuf),
}

/// Some(reason) while a pause file asks the job to park; None when no pause is active.
/// STOP is checked by the caller FIRST and always wins over PAUSE.
pub fn pause_requested(run_dir: Option<&Path>) -> Option<PauseHold> {
    let all = std::env::var("TI_PAUSE_ALL").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(PAUSE_ALL_DEFAULT));
    let run = run_dir.map(|d| d.join("PAUSE"));
    let path = if all.exists() {
        all
    } else if let Some(p) = &run {
        if p.exists() { p.clone() } else { return None; }
    } else {
        return None;
    };
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let until = parse_pause_until(&text);
    let now = std::time::SystemTime::now();
    if now < until {
        Some(PauseHold::Until(until.duration_since(now).unwrap_or_default()))
    } else {
        Some(PauseHold::Expired(path))
    }
}

/// Parse the pause timestamp. Accepts RFC-3339 (`2026-12-06T07:00:00Z`, optional
/// fractional seconds / offset) and `YYYY-MM-DD HH:MM[:SS]` / `YYYY-MM-DDTHH:MM[:SS]`
/// (UTC). Anything else -> far future (fail-safe).
pub fn parse_pause_until(text: &str) -> std::time::SystemTime {
    let t = text.trim();
    let b = t.as_bytes();
    let num = |from: usize, len: usize| -> Option<i64> {
        let s = b.get(from..from + len)?;
        std::str::from_utf8(s).ok()?.parse::<i64>().ok()
    };
    // date part: YYYY-MM-DD
    if b.len() >= 10 && b.get(4) == Some(&b'-') && b.get(7) == Some(&b'-') {
        if let (Some(y), Some(mo), Some(d)) = (num(0, 4), num(5, 2), num(8, 2)) {
            // optional time part after 'T' or ' '
            let (mut hh, mut mm, mut ss) = (0i64, 0i64, 0i64);
            if b.len() >= 16 && (b[10] == b'T' || b[10] == b' ') && b[13] == b':' {
                hh = num(11, 2).unwrap_or(0);
                mm = num(14, 2).unwrap_or(0);
                if b.len() >= 19 && b[16] == b':' {
                    ss = num(17, 2).unwrap_or(0);
                }
            }
            if (1..=12).contains(&mo) && (1..=31).contains(&d) && hh < 24 && mm < 60 && ss < 60 {
                let days = days_from_civil(y, mo, d);
                let secs = days * 86400 + hh * 3600 + mm * 60 + ss;
                return std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(secs.max(0) as u64);
            }
        }
    }
    std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(253_402_300_799) // 9999-12-31 23:59:59 UTC
}

/// Days since 1970-01-01 (Howard Hinnant's civil-from-days inverse).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400; // [0, 399]
    let mp = (m + 9) % 12; // [0, 11]
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146097 + doe - 719468
}

/// Write `bytes` to `path` atomically: a power cut leaves either the old file or the new one, never a torn one.
pub fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("{tmp}: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{tmp} -> {path}: {e}"))
}

/// Little-endian byte writer / reader for checkpoints.
#[derive(Default)]
pub struct Wr(pub Vec<u8>);
impl Wr {
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f64(&mut self, v: f64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f32s(&mut self, v: &[f32]) -> &mut Self {
        self.u64(v.len() as u64);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
        self
    }
    pub fn str(&mut self, s: &str) -> &mut Self {
        self.u64(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
        self
    }
}

pub struct Rd<'a> {
    pub d: &'a [u8],
    pub p: usize,
}
impl<'a> Rd<'a> {
    pub fn new(d: &'a [u8]) -> Rd<'a> {
        Rd { d, p: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.d.len() {
            return Err("checkpoint truncated".into());
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    pub fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u64()? as usize;
        Ok(self.take(4 * n)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    pub fn str(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_files_and_atomic_roundtrip() {
        let dir = std::env::temp_dir().join(format!("stopctl_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("TI_STOP_ALL", dir.join("STOP_ALL_TEST"));
        assert!(requested(Some(&dir)).is_none());
        std::fs::write(dir.join("STOP"), b"").unwrap();
        assert!(requested(Some(&dir)).unwrap().ends_with("STOP"));
        std::fs::remove_file(dir.join("STOP")).unwrap();
        std::fs::write(dir.join("STOP_ALL_TEST"), b"").unwrap();
        assert!(requested(None).unwrap().ends_with("STOP_ALL_TEST"));
        std::fs::remove_file(dir.join("STOP_ALL_TEST")).unwrap();
        // D2255 timed pause
        let pause = dir.join("PAUSE");
        std::fs::write(&pause, "2000-01-01 00:00").unwrap();
        assert!(matches!(pause_requested(Some(&dir)), Some(PauseHold::Expired(_))));
        std::fs::write(&pause, "2099-01-01 00:00").unwrap();
        assert!(matches!(pause_requested(Some(&dir)), Some(PauseHold::Until(_))));
        std::fs::write(&pause, "garbage").unwrap();
        assert!(matches!(pause_requested(Some(&dir)), Some(PauseHold::Until(_))));
        std::fs::remove_file(&pause).unwrap();
        assert!(pause_requested(Some(&dir)).is_none());
        let f = dir.join("ck.bin");
        let fp = f.to_str().unwrap();
        let mut w = Wr::default();
        w.u64(7).f64(-1.5).f32s(&[1.0, 2.5]).str("abc");
        write_atomic(fp, &w.0).unwrap();
        let b = std::fs::read(fp).unwrap();
        let mut r = Rd::new(&b);
        assert_eq!((r.u64().unwrap(), r.f64().unwrap(), r.f32s().unwrap(), r.str().unwrap()), (7, -1.5, vec![1.0, 2.5], "abc".to_string()));
        assert!(!Path::new(&format!("{fp}.tmp")).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
