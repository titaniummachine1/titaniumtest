//! Mechanical tripwire (D2106): ti-worker must NEVER be built or tested in the
//! dev profile. A dev build compiles turso + the engine twice (dev + release)
//! and dies anyway at the simsimd link; fail in ~1s instead.
//! Zero build-dependencies, so Cargo compiles and runs this before scheduling
//! any dependency. Escape hatch: set TI_ALLOW_DEV_WORKER=1 (deliberate only).
fn main() {
    println!("cargo:rerun-if-env-changed=TI_ALLOW_DEV_WORKER");
    if std::env::var("PROFILE").as_deref() == Ok("debug")
        && std::env::var("TI_ALLOW_DEV_WORKER").is_err()
    {
        panic!("BLOCKED: ti-worker must NEVER be built/tested in dev profile. Use --release.");
    }
}
