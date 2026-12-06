//! Build-script half of the hub build-stamp guard (D35).
//!
//! Both `crates/ti/build.rs` and `crates/ti-worker/build.rs` include this
//! module, guard the tree path, then call `emit()` to embed the identity the
//! runtime verifier compares against `BUILD_STAMP`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn project_root() -> PathBuf {
    let manifest =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by cargo"));
    manifest
        .parent()
        .and_then(|p| p.parent())
        .expect("hub crates live two levels below the workspace root")
        .to_path_buf()
}

fn normalized(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

pub fn canonical_root() -> PathBuf {
    env::var("TI_HUB_CANONICAL_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("C:/gitProjects/hub-tsn4"))
}

/// Refuse to build the hub anywhere except the one canonical tree, unless the
/// caller deliberately sets `TI_HUB_ALLOW_BUILD=1` (CI / Modal snapshots).
pub fn guard(root: &Path) {
    if normalized(root) == normalized(&canonical_root()) {
        return;
    }
    if env::var("TI_HUB_ALLOW_BUILD").as_deref() == Ok("1") {
        println!(
            "cargo:warning=TI_HUB_ALLOW_BUILD=1: building outside the canonical hub tree ({})",
            canonical_root().display()
        );
        return;
    }
    panic!(
        "BLOCKED (D35): {} is not the canonical Titanium Hub tree ({}). Only one hub may exist; build there, or set TI_HUB_ALLOW_BUILD=1 deliberately for CI/Modal snapshots.",
        root.display(),
        canonical_root().display()
    );
}

fn git_head(root: &Path) -> String {
    if let Ok(h) = env::var("TI_HUB_GIT_HEAD") {
        if !h.trim().is_empty() {
            return h.trim().to_string();
        }
    }
    let out = Command::new("git")
        .args(["-C", &root.to_string_lossy(), "rev-parse", "HEAD"])
        .output()
        .unwrap_or_else(|e| panic!("BLOCKED (D35): git rev-parse HEAD failed: {e}"));
    if !out.status.success() {
        panic!(
            "BLOCKED (D35): git rev-parse HEAD failed in {}; a hub build must be tied to a commit (set TI_HUB_GIT_HEAD only for controlled snapshots).",
            root.display()
        );
    }
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

pub fn emit(root: &Path) {
    let files = crate::hub_hash::source_files(root);
    let tree = crate::hub_hash::tree_hash(root)
        .expect("BLOCKED (D35): cannot hash the source tree for the build stamp");
    let head = git_head(root);
    let profile = env::var("PROFILE").unwrap_or_default();
    let short = |s: &str| s.chars().take(8).collect::<String>();
    let build_id = format!("{}-{}-{}", short(&head), short(&tree), profile);
    let built_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let root_s = root.to_string_lossy().replace('\\', "/");

    println!("cargo:rustc-env=TI_HUB_BUILD_ID={build_id}");
    println!("cargo:rustc-env=TI_HUB_GIT_HEAD={head}");
    println!("cargo:rustc-env=TI_HUB_TREE_HASH={tree}");
    println!("cargo:rustc-env=TI_HUB_BUILT_AT={built_at}");
    println!("cargo:rustc-env=TI_HUB_PROFILE={profile}");
    println!("cargo:rustc-env=TI_HUB_ROOT={root_s}");

    // Any source edit must rerun BOTH build scripts so the launcher and the
    // worker never embed different tree hashes (cargo tracks directories
    // recursively, but listing files is explicit and cheap).
    for f in &files {
        println!("cargo:rerun-if-changed={}", f.display());
    }
    for extra in ["tools/hub_hash.rs", "tools/hub_build.rs"] {
        println!(
            "cargo:rerun-if-changed={}",
            root.join(extra).display()
        );
    }
}
