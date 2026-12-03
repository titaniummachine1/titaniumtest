//! `titanium-hub` library root (D2005 Phase 0).
//!
//! The binary (`src/main.rs`) stays the CLI skin; shared typed logic lives here
//! so the Phase 2 MCP server and any future binary reuse it with zero duplication.
//! Phase 0 exposes ONLY `ticore` (deterministic primitives, content-addressed job
//! identity, preflight). Nothing here spawns processes or writes job outputs.

pub mod ticore;
