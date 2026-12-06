//! D35: the hub may only be compiled from the canonical tree. The shared
//! guard/hash lives in tools/hub_build.rs + tools/hub_hash.rs and embeds the
//! identity the runtime verifier checks against BUILD_STAMP.
//!
//! Hard gate (D2159, user order 2026-12-04, SUPERSEDES the D2106 tripwire):
//! NO optimized compilation without explicit permission. Any non-debug profile
//! (release, fast-rel, bench, custom) refuses unless TI_ALLOW_OPTIMIZED=1 is set
//! in the environment for that exact run (setting it IS the permission, and the
//! turn's D-row must record what it allowed). Smoke tests: NEVER optimized,
//! do not even ask. Development is debug + incremental only.

#[path = "../../tools/hub_hash.rs"]
mod hub_hash;
#[path = "../../tools/hub_build.rs"]
mod hub_build;

fn main() {
    let root = hub_build::project_root();
    hub_build::guard(&root);
    println!("cargo:rerun-if-env-changed=TI_ALLOW_OPTIMIZED");
    println!("cargo:rerun-if-env-changed=TI_ALLOW_DEV_WORKER");
    println!("cargo:rerun-if-env-changed=TI_BLOCK_DEV_WORKER");
    if std::env::var("PROFILE").as_deref() != Ok("debug")
        && std::env::var("TI_ALLOW_OPTIMIZED").is_err()
    {
        panic!(
            "BLOCKED (D2159): optimized ti-worker build (PROFILE={}) needs explicit user GO: set TI_ALLOW_OPTIMIZED=1 for this run. Smoke tests: never optimized, do not ask.",
            std::env::var("PROFILE").unwrap_or_default()
        );
    }
    if std::env::var("TI_BLOCK_DEV_WORKER").is_ok()
        && std::env::var("PROFILE").as_deref() == Ok("debug")
        && std::env::var("TI_ALLOW_DEV_WORKER").is_err()
    {
        panic!("BLOCKED: TI_BLOCK_DEV_WORKER is set: ti-worker dev builds refused. Unset it for debug iteration.");
    }
    hub_build::emit(&root);
}
