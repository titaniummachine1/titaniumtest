//! Hub build-stamp identity (D2276/D2278, user order + Gemini counsel 2026-12-06).
//!
//! The ONLY runnable hub is a published pair `ti.exe` + `ti-worker.exe` next to
//! a `BUILD_STAMP` file written by `tools/publish_hub.ps1`. Every binary
//! refuses to run when:
//!   - the stamp is missing (release builds have no bypass; any build needs the
//!     deliberate `TI_ALLOW_UNSTAMPED=1` override),
//!   - the embedded build id / git head / source-tree hash / profile / root
//!     differs from the stamp,
//!   - its own file hash or the sibling's file hash differs from the stamp,
//!   - the exe is outside the canonical root.
//!
//! D2293 (counsel order): the LIVE working tree is NO LONGER hashed at launch. A published
//! build is immutable (`dist/builds/<id>/`) and is verified against BUILD_STAMP only; a dev
//! edit to the source tree must never brick crash recovery for a running farm. The live
//! tree / git HEAD check lives in `tools/publish_hub.ps1` (publish time), where it protects
//! what actually gets stamped.
//!
//! `--hub-stamp` / `--self-hash` are handled BEFORE verification so the
//! publisher can read metadata from a not-yet-stamped copy.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[path = "../../../tools/hub_hash.rs"]
mod hub_hash;

pub use hub_hash::fnv1a64;

pub const STAMP_FILE: &str = "BUILD_STAMP";

/// Compile-time identity of one hub binary. Each binary defines its own const
/// from the `TI_HUB_*` vars its build script emits; both must match the stamp.
#[derive(Clone, Copy)]
pub struct Meta {
    pub build_id: &'static str,
    pub git_head: &'static str,
    pub tree_hash: &'static str,
    pub built_at: &'static str,
    pub profile: &'static str,
    pub root: &'static str,
}

fn file_hash(p: &Path) -> Option<u64> {
    fs::read(p).ok().map(|d| fnv1a64(&d))
}

fn meta_text(meta: &Meta, exe: &Path) -> String {
    let name = exe
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let hash = file_hash(exe)
        .map(|h| format!("{h:016x}"))
        .unwrap_or_default();
    format!(
        "build_id={}\ngit_head={}\ntree_hash={}\nbuilt_at={}\nprofile={}\nroot={}\nexe={}\nfnv64={}\n",
        meta.build_id, meta.git_head, meta.tree_hash, meta.built_at, meta.profile, meta.root, name,
        hash
    )
}

/// Handle `--hub-stamp` / `--self-hash` before clap or verification runs.
pub fn handle_meta_args(argv: &[String], meta: &Meta) -> Option<ExitCode> {
    let wants_stamp = argv.iter().any(|a| a == "--hub-stamp");
    let wants_hash = argv.iter().any(|a| a == "--self-hash");
    if !wants_stamp && !wants_hash {
        return None;
    }
    let exe = env::current_exe().ok()?;
    if wants_stamp {
        print!("{}", meta_text(meta, &exe));
    } else {
        println!(
            "{}",
            file_hash(&exe)
                .map(|h| format!("{h:016x}"))
                .unwrap_or_default()
        );
    }
    Some(ExitCode::SUCCESS)
}

fn parse_stamp(p: &Path) -> Option<Vec<(String, String)>> {
    let text = fs::read_to_string(p).ok()?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (k, v) = line.split_once('=')?;
        out.push((k.trim().to_string(), v.trim().to_string()));
    }
    Some(out)
}

fn get<'a>(map: &'a [(String, String)], key: &str) -> Result<&'a str, String> {
    map.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .ok_or_else(|| format!("hub stamp: missing key '{key}' in {STAMP_FILE}"))
}

fn stale(reason: &str) -> String {
    format!(
        "HUB STALE: {reason}\n\
         This binary is not the published hub build for the current source tree.\n\
         Stop and rebuild ONLY with:  tools\\publish_hub.ps1  (canonical tree C:/gitProjects/hub-tsn4)"
    )
}

fn unstamped() -> String {
    "HUB STAMP MISSING: no BUILD_STAMP next to this exe.\n\
     A hub may only run after `tools\\publish_hub.ps1` published it.\n\
     Debug iteration: set TI_ALLOW_UNSTAMPED=1 deliberately."
        .to_string()
}

/// Full verification of the running hub binary. Returns Err with a user-facing
/// message; callers must refuse to do any work on Err.
pub fn verify_current_exe(meta: &Meta) -> Result<(), String> {
    let exe = env::current_exe().map_err(|e| format!("hub stamp: current_exe: {e}"))?;
    let dir = exe
        .parent()
        .ok_or_else(|| "hub stamp: exe has no parent directory".to_string())?;
    let stamp_path = dir.join(STAMP_FILE);

    if !stamp_path.is_file() {
        // The override exists ONLY for deliberate dev builds and for CI/Modal
        // snapshots outside the canonical tree. A release binary inside the
        // canonical tree must always be a published BUILD_STAMP pair.
        let exe_c = fs::canonicalize(&exe).unwrap_or_else(|_| exe.clone());
        let canonical = PathBuf::from("C:/gitProjects/hub-tsn4");
        let canonical_c = fs::canonicalize(&canonical).unwrap_or(canonical);
        let in_canonical = exe_c.starts_with(&canonical_c);
        let debug = cfg!(debug_assertions);
        if env::var("TI_ALLOW_UNSTAMPED").as_deref() == Ok("1") && (debug || !in_canonical) {
            eprintln!(
                "hub stamp: WARNING unstamped {} binary allowed by TI_ALLOW_UNSTAMPED=1{}",
                if debug { "debug" } else { "release" },
                if in_canonical { " (canonical tree)" } else { " (outside the canonical tree)" }
            );
            return Ok(());
        }
        return Err(unstamped());
    }

    let map =
        parse_stamp(&stamp_path).ok_or_else(|| stale(&format!("cannot read {}", stamp_path.display())))?;

    if get(&map, "build_id")? != meta.build_id {
        return Err(stale("embedded build_id differs from BUILD_STAMP"));
    }
    if get(&map, "git_head")? != meta.git_head {
        return Err(stale("embedded git HEAD differs from BUILD_STAMP"));
    }
    if get(&map, "tree_hash")? != meta.tree_hash {
        return Err(stale("embedded source-tree hash differs from BUILD_STAMP"));
    }
    if get(&map, "profile")? != meta.profile {
        return Err(stale("embedded profile differs from BUILD_STAMP"));
    }
    if get(&map, "root")? != meta.root {
        return Err(stale("embedded root differs from BUILD_STAMP"));
    }

    let root = PathBuf::from(get(&map, "root")?);
    let exe_c = fs::canonicalize(&exe).unwrap_or_else(|_| exe.clone());
    let root_c = fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    if !exe_c.starts_with(&root_c) {
        return Err(stale(&format!(
            "exe {} is outside the canonical root {}",
            exe.display(),
            root.display()
        )));
    }

    // Both binaries of the published pair must be present and byte-identical
    // to what the publisher stamped; a half-copied pair can never run.
    for sibling in ["ti.exe", "ti-worker.exe"] {
        let p = dir.join(sibling);
        let key = format!("fnv64_{sibling}");
        let want = get(&map, &key)?;
        if !p.is_file() {
            return Err(stale(&format!("{sibling} is missing next to the running hub binary")));
        }
        let have = file_hash(&p).ok_or_else(|| stale(&format!("cannot hash {sibling}")))?;
        if format!("{have:016x}") != want {
            return Err(stale(&format!("{sibling} hash differs from BUILD_STAMP")));
        }
    }

    // D2293: NO live working-tree / git-HEAD check here. A published pair is immutable and
    // is verified against BUILD_STAMP alone; dev edits to the source tree must never make a
    // running farm unrestartable after a crash. publish_hub.ps1 owns the live-tree check.
    Ok(())
}
