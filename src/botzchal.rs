//! `ti botzone-challenge`: cast ranked manual matches from the hub (no browser).
//!
//! Flow (mirrors the website's manual-rankmatch page, driven over HTTPS with
//! curl.exe exactly like `ti botzone-upload`): authenticate, GET the setup page
//! for our bot, resolve the opponent by name, submit the challenge form found
//! in that page, follow the redirect to the new `/match/<id>` and print it.
//! Repeat for `--games`.
//!
//! Credentials ONLY via environment: `TI_BOTZONE_COOKIE` (`name=value` session
//! cookie, CAPTCHA-proof, preferred) or `TI_BOTZONE_EMAIL` + `TI_BOTZONE_PASSWORD`.
//! Never CLI flags (visible in process lists), never files (the temp-dir cookie
//! jar is deleted on exit via Drop, LAWS A6).
//!
//!   ti botzone-challenge --opponent fish [--games 6] [--bot BOTID] [--dry-run] [--print-setup]

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};

const BASE: &str = "https://www.botzone.org.cn";
const OUR_BOT: &str = "6ad7e0c3bdad901f323f6516"; // titanium_ataxx_PY6

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn urlenc(s: &str) -> String {
    s.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

/// Removes the cookie jar when the command ends, however it ends.
struct Jar(PathBuf);
impl Drop for Jar {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// curl.exe with its config (URL, secrets) on stdin; returns stdout.
fn curl(config: &str, args: &[&str], show_progress: bool) -> Result<String, String> {
    let mut cmd = Command::new("curl.exe");
    cmd.args(["-sS", "-K", "-"]).args(args).stdin(Stdio::piped()).stdout(Stdio::piped());
    cmd.stderr(if show_progress { Stdio::inherit() } else { Stdio::piped() });
    let mut child = cmd.spawn().map_err(|e| format!("curl.exe not runnable: {e}"))?;
    child.stdin.take().unwrap().write_all(config.as_bytes()).map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("curl failed ({}): {}", out.status, String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn verify_session(jar_s: &str) -> Result<(), String> {
    let page = curl(&format!("url = \"{BASE}/userfiles\"\n"), &["-b", jar_s, "-L", "-w", "\n%{http_code} %{url_effective}"], false)?;
    let tail = page.lines().last().unwrap_or("");
    if !tail.starts_with("200") || tail.contains("login") {
        return Err(format!("not logged in (storage page answered: {tail})"));
    }
    Ok(())
}

fn login(jar_s: &str) -> Result<(), String> {
    if let Ok(cookie) = std::env::var("TI_BOTZONE_COOKIE") {
        let cookie = cookie.trim().to_string();
        if !cookie.is_empty() {
            let (name, value) = cookie.split_once('=').ok_or("TI_BOTZONE_COOKIE must look like name=value")?;
            let data = format!(
                "# Netscape HTTP Cookie File\nwww.botzone.org.cn\tFALSE\t/\tTRUE\t0\t{}\t{}\n",
                name.trim(),
                value.trim()
            );
            std::fs::write(jar_s, data).map_err(|e| format!("cookie jar: {e}"))?;
            eprintln!("botzone-challenge: using session cookie");
            return verify_session(jar_s);
        }
    }
    let email = std::env::var("TI_BOTZONE_EMAIL").unwrap_or_default();
    let password = std::env::var("TI_BOTZONE_PASSWORD").unwrap_or_default();
    if email.is_empty() || password.is_empty() {
        return Err("set TI_BOTZONE_COOKIE or TI_BOTZONE_EMAIL + TI_BOTZONE_PASSWORD in the environment (never as flags)".into());
    }
    eprintln!("botzone-challenge: logging in ...");
    curl(
        &format!("url = \"{BASE}/login\"\ndata = \"email={}&password={}\"\n", urlenc(&email), urlenc(&password)),
        &["-c", jar_s, "-o", "NUL"],
        false,
    )?;
    drop(password);
    verify_session(jar_s)?;
    eprintln!("botzone-challenge: logged in");
    Ok(())
}

fn setup_page(jar_s: &str, bot: &str) -> Result<String, String> {
    curl(
        &format!("url = \"{BASE}/game/ranklist/match/{bot}\"\n"),
        &["-b", jar_s, "-L", "--max-time", "120"],
        false,
    )
}

struct OppPick {
    id: String,
    field: String,
}

/// Resolve the opponent on the setup page: find the table row mentioning
/// `name` (case-insensitive), take the bot id from its rank link and the
/// checkbox field that selects the row.
fn resolve_opponent(html: &str, name: &str) -> Result<OppPick, String> {
    let want = name.to_lowercase();
    for row in html.split("<tr") {
        if !row.to_lowercase().contains(&want) {
            continue;
        }
        let mut id: Option<String> = None;
        let mut k = 0usize;
        while let Some(j) = row[k..].find("/game/ranklist/") {
            let s = &row[k + j + "/game/ranklist/".len()..];
            let parts: Vec<&str> = s.split('/').collect();
            if parts.len() >= 2 && parts[0].len() == 24 {
                let cand: String = parts[1].chars().take_while(|c| c.is_ascii_hexdigit()).collect();
                if cand.len() == 24 {
                    id = Some(cand);
                    break;
                }
            }
            k += j + 1;
        }
        let mut field: Option<String> = None;
        let mut k = 0usize;
        while let Some(j) = row[k..].find("<input") {
            let tag = &row[k + j..(k + j + 500).min(row.len())];
            if tag.contains("checkbox") {
                if let Some(n0) = tag.find("name=\"") {
                    let rest = &tag[n0 + 6..];
                    if let Some(n1) = rest.find('"') {
                        field = Some(rest[..n1].to_string());
                        break;
                    }
                }
            }
            k += j + 1;
        }
        if let (Some(id), Some(field)) = (id, field) {
            return Ok(OppPick { id, field });
        }
    }
    Err(format!("opponent '{name}' not found (with selectable row) on the setup page; rerun with --print-setup to extend the parser"))
}

fn find_match_id(s: &str) -> Option<String> {
    let mut k = 0usize;
    while let Some(j) = s[k..].find("/match/") {
        let rest = &s[k + j + "/match/".len()..];
        let id: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).take(64).collect();
        if id.len() >= 20 {
            return Some(id);
        }
        k += j + 1;
    }
    None
}

/// Submit the challenge form found in the setup page. Returns the new match id.
fn submit(html: &str, jar_s: &str, bot: &str, pick: &OppPick) -> Result<String, String> {
    let f0 = html.find("<form").ok_or("no <form> on the setup page; rerun with --print-setup and extend the parser")?;
    let fend = html[f0..].find('>').ok_or("malformed <form> tag")?;
    let tag = &html[f0..f0 + fend];
    let action = if let Some(a0) = tag.find("action=\"") {
        let rest = &tag[a0 + 8..];
        let a1 = rest.find('"').ok_or("malformed form action")?;
        rest[..a1].to_string()
    } else {
        String::new()
    };
    let url = if action.is_empty() || action.starts_with('#') {
        format!("{BASE}/game/ranklist/match/{bot}")
    } else if action.starts_with("http") {
        action
    } else {
        format!("{BASE}{action}")
    };
    let fclose = html[f0..].find("</form>").map(|i| f0 + i).unwrap_or(html.len());
    let inner = &html[f0..fclose];
    let mut fields: Vec<(String, String)> = vec![(pick.field.clone(), pick.id.clone())];
    let mut k = 0usize;
    while let Some(j) = inner[k..].find("<input") {
        let tag = &inner[k + j..(k + j + 500).min(inner.len())];
        let end = tag.find('>').unwrap_or(tag.len());
        let tag = &tag[..end];
        let is_hidden = tag.contains("hidden");
        let is_submit = tag.contains("submit");
        if is_hidden || is_submit {
            if let Some(n0) = tag.find("name=\"") {
                let rest = &tag[n0 + 6..];
                if let Some(n1) = rest.find('"') {
                    let nm = &rest[..n1];
                    if nm != pick.field {
                        let val = if let Some(v0) = tag.find("value=\"") {
                            let r2 = &tag[v0 + 7..];
                            r2[..r2.find('"').unwrap_or(r2.len())].to_string()
                        } else {
                            String::new()
                        };
                        fields.push((nm.to_string(), val));
                    }
                }
            }
        }
        k += j + 1;
    }
    let data = fields.iter().map(|(x, y)| format!("{}={}", urlenc(x), urlenc(y))).collect::<Vec<_>>().join("&");
    let body = curl(
        &format!("url = \"{url}\"\ndata = \"{data}\"\n"),
        &["-b", jar_s, "-c", jar_s, "-L", "--max-time", "120", "-w", "\nFINAL:%{url_effective}"],
        false,
    )?;
    if let Some(mid) = find_match_id(&body) {
        return Ok(mid);
    }
    Err(format!("challenge submitted but no /match/<id> in the reply; Botzone answered: {}", body.chars().take(300).collect::<String>()))
}

pub fn run(args: &[String]) -> ExitCode {
    match go(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("botzone-challenge: {e}");
            ExitCode::FAILURE
        }
    }
}

fn go(args: &[String]) -> Result<(), String> {
    let opp = flag(args, "--opponent").unwrap_or_else(|| "fish".into());
    let games: usize = flag(args, "--games").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let bot = flag(args, "--bot").unwrap_or_else(|| OUR_BOT.into());
    let dry = args.iter().any(|a| a == "--dry-run");
    let print_setup = args.iter().any(|a| a == "--print-setup");
    if games > 6 {
        return Err("Botzone allows at most 6 manual rankmatches per day; pass --games 1..=6".into());
    }
    let jar = Jar(std::env::temp_dir().join(format!("ti_bz_chal_{}.txt", std::process::id())));
    let jar_s = jar.0.to_string_lossy().into_owned();
    login(&jar_s)?;
    for g in 1..=games {
        let html = setup_page(&jar_s, &bot)?;
        if print_setup {
            println!("{html}");
            return Ok(());
        }
        let pick = resolve_opponent(&html, &opp)?;
        eprintln!("botzone-challenge: game {g}/{games}: opponent '{opp}' -> {}", pick.id);
        if dry {
            eprintln!("dry run: authenticated and resolved; nothing sent");
            continue;
        }
        let mid = submit(&html, &jar_s, &bot, &pick)?;
        println!("MATCH {mid}");
    }
    Ok(())
}
