//! Shared source-tree hashing for the hub build-stamp guard (D35).
//!
//! Used by BOTH the build scripts (to embed `TI_HUB_TREE_HASH`) and the
//! runtime verifier (`ti-common/src/hubstamp.rs`). Keep this the only copy of
//! the walk/hash algorithm: a divergence would make every published hub
//! refuse to run.
//!
//! What is hashed: every `*.rs` / `*.toml` under `crates/`, plus the workspace
//! `Cargo.toml` / `Cargo.lock`. Skipped: `.git`, `target*`, `dist`, `data`,
//! `experiments`, `runs` (state, not source).

use std::fs;
use std::path::{Path, PathBuf};

#[allow(dead_code)] // used by the runtime verifier, not by the build scripts
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn skip_dir(name: &str) -> bool {
    name == ".git"
        || name == "dist"
        || name == "data"
        || name == "experiments"
        || name == "runs"
        || name == "target"
        || name.starts_with("target-")
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if !skip_dir(&name) {
                walk(&p, out);
            }
        } else if name.ends_with(".rs") || name.ends_with(".toml") {
            out.push(p);
        }
    }
}

/// Deterministic ordered list of every source file covered by the stamp.
pub fn source_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    walk(&root.join("crates"), &mut files);
    for n in ["Cargo.toml", "Cargo.lock"] {
        let p = root.join(n);
        if p.is_file() {
            files.push(p);
        }
    }
    files.sort();
    files
}

/// FNV-1a-64 over `relative/path\0contents\0` for every source file.
pub fn tree_hash(root: &Path) -> Option<String> {
    let files = source_files(root);
    if files.is_empty() {
        return None;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in &files {
        let rel = p
            .strip_prefix(root)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/");
        for b in rel.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        let data = fs::read(p).ok()?;
        for b in &data {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Some(format!("{h:016x}"))
}
