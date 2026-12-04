//! Single shared Botzone identity constants (D2109 audit sweep).
//! `botzchal` (router crate) and `bzupload` (worker crate) carried the same
//! bot id under different names; one source from here on.

/// Our Botzone bot id (`titanium_ataxx_PY6`).
pub const BOT_ID: &str = "6ad7e0c3bdad901f323f6516";
/// Our Botzone bot name.
pub const BOT_NAME: &str = "titanium_ataxx_PY6";
/// Ataxx game id on Botzone.
pub const GAME_ID: &str = "5809c7647f65182b044b5e3b"; // Ataxx
/// Botzone site root.
pub const BASE: &str = "https://www.botzone.org.cn";
