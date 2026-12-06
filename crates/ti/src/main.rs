//! `ti` thin router (Stage 2 split, D2095/D2104): `botzone-challenge` runs here;
//! every other subcommand re-execs the sibling `ti-worker.exe` with identical
//! args and forwards its exit code. This binary links NEITHER turso NOR
//! titanium, so it rebuilds in seconds.

mod botzchal;

use std::process::ExitCode;

use ti_common::hubstamp::{self, Meta};

const HUB_META: Meta = Meta {
    build_id: env!("TI_HUB_BUILD_ID"),
    git_head: env!("TI_HUB_GIT_HEAD"),
    tree_hash: env!("TI_HUB_TREE_HASH"),
    built_at: env!("TI_HUB_BUILT_AT"),
    profile: env!("TI_HUB_PROFILE"),
    root: env!("TI_HUB_ROOT"),
};

/// Locate the sibling worker binary: next to this exe, else PATH.
fn worker_exe() -> std::path::PathBuf {
    if let Ok(me) = std::env::current_exe() {
        if let Some(dir) = me.parent() {
            #[cfg(windows)]
            let names = [dir.join("ti-worker.exe"), dir.join("../release/ti-worker.exe")];
            #[cfg(not(windows))]
            let names = [dir.join("ti-worker"), dir.join("../release/ti-worker")];
            for cand in names {
                if cand.exists() {
                    return cand;
                }
            }
        }
    }
    #[cfg(windows)]
    let name = "ti-worker.exe";
    #[cfg(not(windows))]
    let name = "ti-worker";
    std::path::PathBuf::from(name)
}

fn router_help() -> &'static str {
    "ti: thin Titanium hub router (Stage 2 split)\n\
     \n\
     Usage: ti <subcommand> [args...]\n\
     \n\
     Local subcommands (run in this binary):\n\
       botzone-challenge   cast ranked manual Botzone matches (env creds only)\n\
     \n\
     Everything else is forwarded to the sibling ti-worker.exe with identical\n\
     args (gates, labels, training data, gen, ...). See `ti-worker --help`.\n"
}

fn botzone_challenge_help() -> &'static str {
    // Mirrors the pre-split clap variant help (worker arm! intercepted -h/--help
    // via variant_help; the router preserves that exit-0 behavior).
    "Cast ranked manual Botzone matches from the hub (env creds only)\n\
     \n\
     Usage: ti botzone-challenge [args]...\n\
     \n\
     Arguments:\n\
     \x20 [args]...  Passthrough args (parsed by the subcommand itself)\n\
     \n\
     Options:\n\
     \x20 -h, --help  Print help\n"
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    if let Some(code) = hubstamp::handle_meta_args(&argv, &HUB_META) {
        return code;
    }
    if let Err(e) = hubstamp::verify_current_exe(&HUB_META) {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    let sub = argv.get(1).map(|s| s.as_str()).unwrap_or("");
    if sub == "botzone-challenge" {
        let rest = &argv[2..];
        if rest.iter().any(|a| a == "-h" || a == "--help" || a == "help") {
            print!("{}", botzone_challenge_help());
            return ExitCode::SUCCESS;
        }
        return botzchal::run(rest);
    }
    if sub.is_empty() || sub == "-h" || sub == "--help" || sub == "help" {
        // The full subcommand list lives in the worker's clap help (D2109);
        // the router itself only owns `botzone-challenge`.
        let exe = worker_exe();
        match std::process::Command::new(&exe).arg("--help").status() {
            Ok(st) => return ExitCode::from(st.code().unwrap_or(1) as u8),
            Err(_) => {
                print!("{}", router_help());
                return ExitCode::SUCCESS;
            }
        }
    }
    let exe = worker_exe();
    match std::process::Command::new(&exe).args(&argv[1..]).status() {
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("ti: cannot exec {}: {e}", exe.display());
            ExitCode::FAILURE
        }
    }
}
