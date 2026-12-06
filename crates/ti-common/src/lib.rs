//! Shared core for the Titanium hub binaries (D2005, D2095 workspace split).
//! Single source of truth: `crates/ti` routes, `crates/ti-worker` labels/gates.
//! No engine, no turso, no I/O beyond what the modules below need.

pub mod ticore;
pub mod flags;
pub mod ids;
pub mod hubstamp;
