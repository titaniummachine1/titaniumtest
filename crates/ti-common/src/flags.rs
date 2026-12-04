//! One shared flag-parsing module for every hub binary (D2109 audit sweep).
//! These were byte-identical `fn flag` copies in `botzchal`, `bzupload`,
//! `botzone`, `spsa` (plus `flag_str`/`flag_u64`/`flag_f64`/`has_flag` in the
//! old hub root). Single source from here on; callers `use` what they need.

/// Value of `--name value` (None when the flag is absent or last).
pub fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

/// Alias kept so call sites read naturally; identical to [`flag`].
pub fn flag_str(args: &[String], name: &str) -> Option<String> {
    flag(args, name)
}

pub fn flag_u64(args: &[String], name: &str) -> Option<u64> {
    flag(args, name).and_then(|v| v.parse().ok())
}

pub fn flag_f64(args: &[String], name: &str) -> Option<f64> {
    flag(args, name).and_then(|v| v.parse().ok())
}

/// Bare `--name` presence check.
pub fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// Lowercase hex of bytes (digests in logs and manifests).
pub fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Percent-encode a form value (Botzone curl forms).
pub fn urlenc(s: &str) -> String {
    s.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flag_value_and_presence() {
        let a = vec!["--games".to_string(), "5".to_string(), "--dry-run".to_string()];
        assert_eq!(flag(&a, "--games"), Some("5".to_string()));
        assert_eq!(flag(&a, "--dry-run"), None);
        assert_eq!(flag_u64(&a, "--games"), Some(5));
        assert!(has_flag(&a, "--dry-run"));
        assert!(!has_flag(&a, "--missing"));
    }
    #[test]
    fn hex_and_urlenc_shapes() {
        assert_eq!(hex(&[0x0f, 0xa0]), "0fa0");
        assert_eq!(urlenc("a b+c"), "a%20b%2Bc");
    }
}
