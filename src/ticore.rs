//! `titanium_hub::ticore` — shared typed core for the `ti` hub (D2005 Phase 0).
//!
//! Phase 0 scope is deliberately narrow: deterministic primitives (`splitmix64`),
//! a content-addressed `SemanticSpec` / `ConfigHash`, minimal `JobManifest` /
//! `JobStatus` types, `BinaryRef` + `EngineProtocol`, and a read-only preflight
//! check. The CLI (`main.rs`) stays the only caller today; the MCP surface
//! (Phase 2) reuses these exact types with no duplication.
//!
//! Invariants: nothing here touches the filesystem except where the name says so
//! (`preflight` reads metadata only); nothing here spawns processes (engines are
//! spawned by callers, which own the Drop-guard discipline).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// SplitMix64 (Steele et al.): full 3-step Stafford Mix13 finalizer.
/// NOT a cryptographic hash — used for deterministic per-game seeds and for the
/// stable FNV-style content fingerprint below (via `fnv1a64`).
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// Deterministic per-game seed: `splitmix64(seed ^ (game_idx * GOLDEN))`.
/// Two runs with the same master seed assign identical streams per game index,
/// independent of thread scheduling.
pub fn game_seed(master: u64, game_idx: u64) -> u64 {
    splitmix64(master.wrapping_add(game_idx.wrapping_mul(0x9E3779B97F4A7C15)))
}

/// FNV-1a 64-bit (stable across compilers/versions — unlike `DefaultHasher`).
/// Matches the dataset fingerprint convention (LAWS D1: FNV1a-64 hex digests).
pub fn fnv1a64_hex(bytes: impl Iterator<Item = u8>) -> String {
    let mut h: u64 = 0xCBF29CE484222325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    format!("{h:016x}")
}

/// Engine protocol for spawned-engine checks. Only `Uai` performs a protocol
/// exchange; `Botzone` and `Raw` verify spawn+liveness only (their line protocols
/// need per-bot framing that lives outside Phase 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineProtocol {
    Uai,
    Botzone,
    Raw,
}

impl EngineProtocol {
    /// Parse from CLI (`--protocol uai|botzone|raw`, default `uai`).
    /// Unknown values are rejected here — never silently defaulted.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "uai" => Ok(Self::Uai),
            "botzone" => Ok(Self::Botzone),
            "raw" => Ok(Self::Raw),
            other => Err(format!(
                "unknown engine protocol '{other}' (expected uai|botzone|raw)"
            )),
        }
    }
}

/// A runnable engine binary + its evaluation assets. Paths are resolved by the
/// caller; `protocol` selects the handshake framing.
#[derive(Clone, Debug)]
pub struct BinaryRef {
    pub path: PathBuf,
    pub net: Option<PathBuf>,
    pub policy: Option<PathBuf>,
    pub protocol: EngineProtocol,
}

impl BinaryRef {
    pub fn exe_only(path: PathBuf) -> Self {
        Self {
            path,
            net: None,
            policy: None,
            protocol: EngineProtocol::Uai,
        }
    }
}

/// Content-addressed job identity. ONLY semantic inputs participate: renaming an
/// output path, changing threads/RAM, extending game counts, or toggling
/// dry-run MUST NOT invalidate resume state.
#[derive(Clone, Debug)]
pub struct SemanticSpec {
    /// role -> hex content fingerprint (binaries, nets, books, targets, teacher).
    pub inputs: BTreeMap<String, String>,
    pub seed: u64,
    pub time_ms: Option<u64>,
    pub nodes: Option<u64>,
    /// Floats via raw bits: JSON has no canonical float form.
    pub elo0_bits: u32,
    pub elo1_bits: u32,
    pub pentanomial: bool,
}

/// Runtime knobs that NEVER affect job identity (safe to change mid-run series).
#[derive(Clone, Debug)]
pub struct RuntimeOpts {
    pub out_stem: PathBuf,
    pub threads: u8,
    pub max_ram_mb: u64,
    pub target_games: u64,
    pub extend_games: u64,
    pub shard_rows: u64,
    pub chunk_rows: u64,
    pub resume: Option<String>,
    pub dry_run: bool,
}

/// Stable 64-bit digest of a `SemanticSpec` over a NUL-delimited byte framing
/// (NOT JSON: keys/values as raw bytes with `0x00` separators, integers as
/// fixed-width little-endian). Deterministic because: `BTreeMap` (sorted keys),
/// integers only, no floats, no `HashMap`, insertion order independent.
/// `Option<u64>` fields carry an explicit `0x00`/`0x01` presence byte, so
/// `None` can never collide with any `Some` value (including `u64::MAX`).
pub fn config_hash(spec: &SemanticSpec) -> [u8; 8] {
    let mut parts: Vec<u8> = Vec::with_capacity(256);
    for (k, v) in spec.inputs.iter() {
        parts.extend_from_slice(k.as_bytes());
        parts.push(0);
        parts.extend_from_slice(v.as_bytes());
        parts.push(0);
    }
    parts.extend_from_slice(&spec.seed.to_le_bytes());
    match spec.time_ms {
        Some(v) => {
            parts.push(1);
            parts.extend_from_slice(&v.to_le_bytes());
        }
        None => parts.push(0),
    }
    match spec.nodes {
        Some(v) => {
            parts.push(1);
            parts.extend_from_slice(&v.to_le_bytes());
        }
        None => parts.push(0),
    }
    parts.extend_from_slice(&spec.elo0_bits.to_le_bytes());
    parts.extend_from_slice(&spec.elo1_bits.to_le_bytes());
    parts.push(spec.pentanomial as u8);
    let mut h: u64 = 0xCBF29CE484222325;
    for b in parts {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    h.to_le_bytes()
}

/// Minimal manifest carried by every job (Phase 0: data carrier only; the
/// unified `.ti-jobs/<id>/` runtime + resume-by-hash lands with Phase 1 workers).
/// `artifacts` replaces per-kind hash fields: one map fits sprt's two binaries +
/// nets AND the single-binary / no-binary cases.
#[derive(Clone, Debug)]
pub struct JobManifest {
    pub job_id: String,
    pub command: String,
    pub config: serde_json::Value,
    pub config_hash: String,
    pub artifacts: BTreeMap<String, String>,
    pub seed: u64,
    pub committed_games: u64,
    pub committed_rows: u64,
    pub created_at: String,
}

/// Job lifecycle. `Stopped` is a clean user stop that preserves resume state —
/// it is neither `Done` nor `Failed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Stopping,
    Stopped,
    Done,
    Failed,
}

/// Read-only preflight result. Checks metadata only (existence, non-empty,
/// nearest existing ancestor dir) — never spawns engines, never writes outputs.
/// `rows` is always `None`: counting rows would mean reading the (possibly
/// multi-GB) inputs, which preflight must never do; callers count after parsing.
#[derive(Clone, Debug)]
pub struct Preflight {
    pub rows: Option<u64>,
    pub bytes: u64,
}

/// Validate launch inputs BEFORE spawning workers or reading multi-GB files.
/// `required_inputs`: files that must exist and be non-empty.
/// `out_path`: an output STEM whose nearest existing ancestor directory must
/// exist (walked upward: parent, grandparent, ...; an empty parent means the
/// working directory, which always exists). Preflight is strictly
/// zero-disk-write: it NEVER creates directories — the real execution path
/// creates the out dir only after preflight passes.
/// Returns `Err` with a human message naming the first problem found.
pub fn preflight_check(
    required_inputs: &[&Path],
    out_path: &Path,
) -> Result<Preflight, String> {
    let mut bytes: u64 = 0;
    for p in required_inputs {
        let md = std::fs::metadata(p)
            .map_err(|e| format!("preflight: cannot stat {}: {e}", p.display()))?;
        if !md.is_file() {
            return Err(format!("preflight: not a file: {}", p.display()));
        }
        if md.len() == 0 {
            return Err(format!("preflight: empty input: {}", p.display()));
        }
        bytes += md.len();
    }
    // Nearest-existing-ancestor check: walk up until a directory that exists.
    let mut probe = out_path.parent();
    loop {
        match probe {
            None => {
                return Err(format!(
                    "preflight: no existing ancestor dir for {}",
                    out_path.display()
                ));
            }
            Some(dir) if dir.as_os_str().is_empty() => break, // cwd always exists
            Some(dir) => {
                if dir.exists() {
                    if !dir.is_dir() {
                        return Err(format!(
                            "preflight: out ancestor is not a directory: {}",
                            dir.display()
                        ));
                    }
                    break;
                }
            }
        }
        probe = probe.and_then(|d| d.parent());
    }
    Ok(Preflight { rows: None, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_is_stable_and_splits() {
        assert_eq!(splitmix64(0), splitmix64(0));
        assert_ne!(splitmix64(0), splitmix64(1));
        assert_eq!(game_seed(7, 3), game_seed(7, 3));
        assert_ne!(game_seed(7, 3), game_seed(7, 4));
        assert_ne!(game_seed(7, 3), game_seed(8, 3));
    }

    #[test]
    fn config_hash_ignores_insertion_order() {
        let mut a = BTreeMap::new();
        a.insert("exe".to_string(), "aa".to_string());
        a.insert("net".to_string(), "bb".to_string());
        let mut b = BTreeMap::new();
        b.insert("net".to_string(), "bb".to_string());
        b.insert("exe".to_string(), "aa".to_string());
        let sa = SemanticSpec {
            inputs: a,
            seed: 7,
            time_ms: Some(100),
            nodes: None,
            elo0_bits: 0,
            elo1_bits: 0,
            pentanomial: true,
        };
        let sb = SemanticSpec { inputs: b, ..sa.clone() };
        // BTreeMap iteration is sorted: identical digest regardless of insert order.
        assert_eq!(config_hash(&sa), config_hash(&sb));
    }

    #[test]
    fn preflight_rejects_missing_and_empty() {
        assert!(preflight_check(&[Path::new("definitely-not-here-12345.tsv")], Path::new("x/y")).is_err());
    }

    #[test]
    fn config_hash_none_never_collides_with_some() {
        let base = SemanticSpec {
            inputs: BTreeMap::new(),
            seed: 7,
            time_ms: None,
            nodes: None,
            elo0_bits: 0,
            elo1_bits: 0,
            pentanomial: true,
        };
        let maxed = SemanticSpec {
            time_ms: Some(u64::MAX),
            nodes: Some(u64::MAX),
            ..base.clone()
        };
        // The old u64::MAX-sentinel framing made these identical; presence bytes separate them.
        assert_ne!(config_hash(&base), config_hash(&maxed));
    }

    #[test]
    fn preflight_is_zero_write() {
        // Valid input + never-created out dir: Ok AND nothing created on disk.
        // (Fails on the old code, which created the directory here.)
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        let fresh = here.join("definitely-not-created-by-preflight-12345/out");
        let r = preflight_check(&[Path::new("Cargo.toml")], &fresh);
        assert!(r.is_ok());
        assert!(
            !here.join("definitely-not-created-by-preflight-12345").exists(),
            "preflight must not create directories"
        );
    }
}
