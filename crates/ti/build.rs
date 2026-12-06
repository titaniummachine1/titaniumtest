//! D35: the hub may only be compiled from the canonical tree. The shared
//! guard/hash lives in tools/hub_build.rs + tools/hub_hash.rs and embeds the
//! identity the runtime verifier checks against BUILD_STAMP.

#[path = "../../tools/hub_hash.rs"]
mod hub_hash;
#[path = "../../tools/hub_build.rs"]
mod hub_build;

fn main() {
    let root = hub_build::project_root();
    hub_build::guard(&root);
    // D30: no optimized compilation anywhere in the hub without explicit GO.
    if std::env::var("PROFILE").as_deref() != Ok("debug")
        && std::env::var("TI_ALLOW_OPTIMIZED").is_err()
    {
        panic!(
            "BLOCKED (D2159): optimized ti build (PROFILE={}) needs explicit user GO: set TI_ALLOW_OPTIMIZED=1 for this run.",
            std::env::var("PROFILE").unwrap_or_default()
        );
    }
    hub_build::emit(&root);
}
