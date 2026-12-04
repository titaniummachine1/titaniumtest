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

use ti_common::flags::{flag, urlenc};
use ti_common::ids::{BASE, BOT_ID};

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
    let mut password = std::env::var("TI_BOTZONE_PASSWORD").unwrap_or_default();
    if email.is_empty() || password.is_empty() {
        return Err("set TI_BOTZONE_COOKIE or TI_BOTZONE_EMAIL + TI_BOTZONE_PASSWORD in the environment (never as flags)".into());
    }
    eprintln!("botzone-challenge: logging in ...");
    curl(
        &format!("url = \"{BASE}/login\"\ndata = \"email={}&password={}\"\n", urlenc(&email), urlenc(&password)),
        &["-c", jar_s, "-o", "NUL"],
        false,
    )?;
    // Best-effort secret hygiene (GLM counsel): clear the password bytes
    // (a dedicated zeroize crate would use volatile writes).
    password.replace_range(.., &"\0".repeat(password.len()));
    drop(password);
    verify_session(jar_s)?;
    eprintln!("botzone-challenge: logged in");
    Ok(())
}

fn setup_page(jar_s: &str, bot: &str) -> Result<String, String> {
    let html = curl(
        &format!("url = \"{BASE}/game/ranklist/match/{bot}\"\n"),
        &["-b", jar_s, "-L", "--max-time", "120"],
        false,
    )?;
    if html.contains("?msg=notlogin") || html.contains("还没有登录") {
        return Err("session expired or not logged in (setup page redirected to login); refresh TI_BOTZONE_COOKIE or log in again".into());
    }
    Ok(html)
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
            let s = k + j;
            let tag = row.get(s..(s + 500).min(row.len())).unwrap_or("");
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

/// First `/match/<24+-hex>` id in order, skipping `exclude` (bot ids appear in
/// page links like `/game/ranklist/match/<botid>` and must never count as matches).
fn find_match_id(s: &str, exclude: &[&str]) -> Option<String> {
    let mut k = 0usize;
    while let Some(j) = s[k..].find("/match/") {
        let rest = &s[k + j + "/match/".len()..];
        let id: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).take(64).collect();
        if id.len() >= 20 && !exclude.contains(&id.as_str()) {
            return Some(id);
        }
        k += j + 1;
    }
    // JSON fallback: {"matchid":"<hex>"} / {"match_id":"<hex>"} / {"id":"<hex>"}
    for key in ["\"matchid\"", "\"match_id\"", "\"id\""] {
        let mut k = 0usize;
        while let Some(j) = s[k..].find(key) {
            let rest = &s[k + j + key.len()..];
            let rest = rest.trim_start_matches(|c: char| c == ':' || c == '"' || c == '\'' || c == ' ');
            let id: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).take(64).collect();
            if id.len() >= 20 && !exclude.contains(&id.as_str()) {
                return Some(id);
            }
            k += j + 1;
        }
    }
    None
}

/// Locate the challenge `<form>` containing the opponent checkbox `marker`
/// (`name="..."`). Never falls back to the first form: posting the wrong form
/// (e.g. the navbar login form) is worse than failing loudly.
fn find_form<'a>(html: &'a str, marker: &str) -> Result<(String, &'a str), String> {
    let mut k = 0usize;
    while k < html.len() {
        let j = match html[k..].find("<form") {
            Some(j) => j,
            None => break,
        };
        let s = k + j;
        let fend = html[s..].find('>').map(|i| s + i).ok_or("malformed <form> tag")?;
        let tag = &html[s..fend];
        let mut action = String::new();
        if let Some(a0) = tag.find("action=\"") {
            let rest = &tag[a0 + 8..];
            let a1 = rest.find('"').ok_or("malformed form action")?;
            action = rest[..a1].to_string();
        }
        let close = html[fend..].find("</form>").map(|i| fend + i).unwrap_or(html.len());
        let body = &html[fend..close];
        if body.contains(marker) {
            return Ok((action, body));
        }
        k = close + 1;
    }
    Err(format!("no <form> containing {marker} on the setup page; rerun with --print-setup and extend the parser"))
}

/// Value of the `<input name="NAME" ...>` tag inside a form body (its
/// `value="..."`, defaulting to `"true"` for valueless checked boxes).
fn input_value(body: &str, name: &str) -> Option<String> {
    let marker = format!("name=\"{name}\"");
    let mut k = 0usize;
    while let Some(j) = body[k..].find("<input") {
        let s = k + j;
        let tag = body.get(s..(s + 500).min(body.len())).unwrap_or("");
        let end = tag.find('>').unwrap_or(tag.len());
        let tag = &tag[..end];
        if tag.contains(&marker) {
            if let Some(v0) = tag.find("value=\"") {
                let rest = &tag[v0 + 7..];
                return Some(rest[..rest.find('"').unwrap_or(rest.len())].to_string());
            }
            return Some("true".to_string());
        }
        k = s + 1;
    }
    None
}

/// Build the challenge POST (URL + fields) from the setup page without sending it.
fn plan_submit(html: &str, bot: &str, pick: &OppPick) -> Result<(String, Vec<(String, String)>), String> {
    let marker = format!("name=\"{}\"", pick.field);
    let (action, body) = find_form(html, &marker)?;
    let setup = format!("{BASE}/game/ranklist/match/{bot}");
    let url = if action.is_empty() || action.starts_with('#') {
        setup.clone()
    } else if action.starts_with("http") {
        action
    } else if action.starts_with('/') {
        format!("{BASE}{action}")
    } else {
        let base = setup.rsplit_once('/').map(|(b, _)| b).unwrap_or(BASE);
        format!("{base}/{action}")
    };
    let mut fields: Vec<(String, String)> = vec![(
        pick.field.clone(),
        input_value(body, &pick.field).unwrap_or_else(|| "true".into()),
    )];
    // Our own bot's row is pre-selected (disabled + checked) on the page; a real
    // browser submit includes it, and the server rejects the challenge without it
    // ("Your own bot is not in the list"). Include it explicitly, challenger first.
    fields.insert(
        0,
        (
            bot.to_string(),
            input_value(body, bot).unwrap_or_else(|| "true".into()),
        ),
    );
    let mut k = 0usize;
    while let Some(j) = body[k..].find("<input") {
        let s = k + j;
        let tag = body.get(s..(s + 500).min(body.len())).unwrap_or("");
        let end = tag.find('>').unwrap_or(tag.len());
        let tag = &tag[..end];
        let typ = if let Some(t0) = tag.find("type=\"") {
            let r2 = &tag[t0 + 6..];
            r2[..r2.find('"').unwrap_or(r2.len())].to_string()
        } else {
            String::new()
        };
        if typ == "hidden" || typ == "submit" {
            if let Some(n0) = tag.find("name=\"") {
                let rest = &tag[n0 + 6..];
                if let Some(n1) = rest.find('"') {
                    let nm = &rest[..n1];
                    if nm != pick.field && nm != bot {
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
        k = s + 1;
    }
    Ok((url, fields))
}

fn submit(url: &str, fields: &[(String, String)], jar_s: &str, exclude: &[&str]) -> Result<String, String> {
    let data = fields.iter().map(|(x, y)| format!("{}={}", urlenc(x), urlenc(y))).collect::<Vec<_>>().join("&");
    let body = curl(
        &format!("url = \"{url}\"\ndata = \"{data}\"\n"),
        &["-b", jar_s, "-c", jar_s, "-L", "--max-time", "120", "-w", "\nFINAL:%{url_effective}"],
        false,
    )?;
    // The FINAL redirect target is authoritative: a created match lands on /match/<id>.
    if let Some(fpos) = body.rfind("FINAL:") {
        let fin = body[fpos + "FINAL:".len()..].lines().next().unwrap_or("");
        if let Some(mid) = find_match_id(fin, exclude) {
            return Ok(mid);
        }
    }
    if let Some(mid) = find_match_id(&body, exclude) {
        return Ok(mid);
    }
    let dump = std::env::temp_dir().join(format!("ti_bz_chal_reply_{}.html", std::process::id()));
    let _ = std::fs::write(&dump, body.as_bytes());
    Err(format!("no /match/<id> in the reply (full reply saved to {}; a match may already have been created — check /matches before retrying)", dump.display()))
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
    let games: usize = match flag(args, "--games") {
        Some(v) => v.parse().map_err(|_| "--games must be a number 1..=6".to_string())?,
        None => 1,
    };
    let bot = flag(args, "--bot").unwrap_or_else(|| BOT_ID.into());
    let dry = args.iter().any(|a| a == "--dry-run");
    let print_setup = args.iter().any(|a| a == "--print-setup");
    if games < 1 || games > 6 {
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
        let (url, fields) = plan_submit(&html, &bot, &pick)?;
        if dry {
            eprintln!("dry run: POST {url}");
            for (x, y) in &fields {
                eprintln!("dry run:   {x} = {y}");
            }
            eprintln!("dry run: nothing sent");
            continue;
        }
        let mid = submit(&url, &fields, &jar_s, &[bot.as_str(), pick.id.as_str()])?;
        println!("MATCH {mid}");
    }
    Ok(())
}
