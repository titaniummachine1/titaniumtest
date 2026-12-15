//! Titanium Hub â€” gates, labels, training data (single `ti-worker` binary).
//!
//! Subcommands (full list via --help, generated from clap):
//!   ti sprt --candidate <CMD|self> --baseline <CMD> --book <FILE>
//!                     [--time-ms 100 | --nodes 5000] [--elo0 0.0 --elo1 5.0]
//!                     [--max-games 200] [--threads 4] [--out FILE]

mod book;
mod data;
mod genbest;
mod armlabel; // D24/D1827: shared armD greedy-regret labeling (gen + ltc use the same entry point; see armlabel.rs WHY header before touching)
mod export;
mod layout;
mod leak;
mod mapper;
mod modal;
mod probe;
mod shrink;
mod slicepol;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod gpumuon;
#[cfg(feature = "gpu")]
mod gpusf;
#[cfg(feature = "gpu")]
mod gpu_tnn5;
#[cfg(feature = "gpu")]
mod gpu_tsn4;
mod globals30;
#[cfg(feature = "gpu")]
mod pol2_train;
#[cfg(feature = "gpu")]
mod pol3_train;
#[cfg(feature = "gpu")]
mod tuple_train;
#[cfg(feature = "gpu")]
mod tuple2_train;
#[cfg(feature = "gpu")]
mod kata_build;
mod rootq;
#[cfg(feature = "gpu")]
mod sn2_train;
#[cfg(feature = "gpu")]
mod sn3_train;
mod tnn5_train;
mod tsn4;
mod trainer;
mod targets;
mod gate;
mod games;
mod gamedata;
mod dag;
mod gen;
mod geom;
mod genguard;
mod sprt;
mod spsa;
mod train;
mod policy;
mod policy2;
mod ordfit;
mod proofline; // D1590-D1596: Botzone-exact proof lines (Zataxx with the whole game history, lines played out)
mod ltc; // D1618: Titanium LTC-tier (>=100k nodes / >=250 ms) labels for positions without a proof (separate file, cp is never touched)
mod keyjoin; // D1694: read-only key join of label slices against a packed dataset (no writes)
mod huntguard; // D1700: auto-switch guard for the hybrid labeler (writes STOP_ALL on a falling prove rate)
mod smallnet;
mod snarch;
mod bzupload;
mod botzone;

use sprt::{SprtTally, SprtVerdict};
mod hash;
mod prov;
mod repro;
// D1606: the old `ti proof-hunt` (src/proof.rs: positions sent WITHOUT their game history) is RETIRED, archived in
// C:/gitProjects/_retired/2026-11-22_opencode_proof_hunt/. The only proof tool is `ti proof-lines` (src/proofline.rs);
// runbook: mainpromo-ataxx docs/runbooks/PROOF_HUNT.md.
mod stopctl;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use titanium::nnue::Nnue;
use titanium::{Board, Move, SearchLimits, Searcher};
use clap::{CommandFactory, Parser, Subcommand};

const HUB_META: ti_common::hubstamp::Meta = ti_common::hubstamp::Meta {
    build_id: env!("TI_HUB_BUILD_ID"),
    git_head: env!("TI_HUB_GIT_HEAD"),
    tree_hash: env!("TI_HUB_TREE_HASH"),
    built_at: env!("TI_HUB_BUILT_AT"),
    profile: env!("TI_HUB_PROFILE"),
    root: env!("TI_HUB_ROOT"),
};

const RELABEL_CHUNK_SIZE: usize = 5000;

/// Typed CLI skin (D2005): one `enum TiCommand` is the single source of
/// truth for dispatch and `--help` text.
/// Every subcommand takes trailing passthrough args parsed by its own
/// `run_*` entry point. `--help`/`-h` is
/// intercepted per-subcommand BEFORE dispatch, so help can never launch work.
#[derive(Parser)]
#[command(name = "ti", version, about = "Titanium hub: gates, labels, training data")]
struct Cli {
    #[command(subcommand)]
    command: Option<TiCommand>,
}

#[derive(Subcommand)]
enum TiCommand {
    /// Run a multi-threaded Pentanomial SPRT gate (--baseline defaults to verified `main`!)
    #[command(name = "sprt")]
    Sprt {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Multi-threaded SPSA search tuner
    #[command(name = "spsa")]
    Spsa {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Build clean commits into _gate/exes/ and run a recorded SPRT against main
    #[command(name = "gate")]
    Gate {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Show recorded gate history from docs/GATES.jsonl
    #[command(name = "log")]
    Log {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Verify that a commit or net has a passing gate record against current main
    #[command(name = "merge-check")]
    MergeCheck {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Dataset tools: pack, merge, proofs, queue-relabel, split-targets, stats
    #[command(name = "data")]
    Data {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Bullet-style native Rust sparse-feature NNUE trainer
    #[command(name = "train")]
    Train {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Zero-overhead persistent multi-threaded local relabeler
    #[command(name = "relabel")]
    Relabel {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Policy head tools
    #[command(name = "policy")]
    Policy {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Factored policy (policy2) tools
    #[command(name = "policy2")]
    Policy2 {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Move-ordering fit tools
    #[command(name = "ordfit")]
    Ordfit {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Botzone-exact proof lines (Zataxx with the whole game history)
    #[command(name = "proof-lines")]
    ProofLines {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Proof-hunt auto-switch guard (writes STOP_ALL on a falling prove rate)
    #[command(name = "hunt-guard")]
    HuntGuard {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Read-only key join of label slices against a packed dataset
    #[command(name = "keyjoin")]
    Keyjoin {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Titanium LTC proof + label harvester
    #[command(name = "ltc")]
    Ltc {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Policy2 reinforcement-learning tools
    #[command(name = "policy-rl")]
    PolicyRl {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Build + verify + upload the Botzone package
    #[command(name = "botzone-upload")]
    BotzoneUpload {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Fetch and analyse Botzone matches (per-move engine telemetry)
    #[command(name = "botzone")]
    Botzone {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Turning-point and blunder analysis on <log>.games.jsonl
    #[command(name = "analyze")]
    Analyze {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Self-play game + armD label generator (STANDARD main-engine data)
    #[command(name = "gen")]
    Gen {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Record main-engine behaviour fingerprint for gen identity checks
    #[command(name = "gen-fingerprint")]
    GenFingerprint {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Sequence-DAG store operations
    #[command(name = "dag")]
    Dag {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Per-move evaluation and phase breakdown on <log>.games.jsonl
    #[command(name = "insight")]
    Insight {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Per-book-line decisiveness census and pruning
    #[command(name = "bookprune")]
    Bookprune {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Position pool tools
    #[command(name = "pool")]
    Pool {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Position harvest tools
    #[command(name = "harvest")]
    Harvest {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Generate a balanced, D4-unique opening book evaluated under main
    #[command(name = "bookgen")]
    Bookgen {
        /// Passthrough args (parsed by the subcommand itself)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
}

/// Guard: `--help`/`-h` anywhere in a subcommand's trailing args prints that
/// subcommand's help and exits 0 — help can never launch work (D2005).
macro_rules! arm {
    ($a:expr, $name:literal, $call:expr) => {{
        if $a.iter().any(|x| x == "--help" || x == "-h") {
            return variant_help($name);
        }
        $call
    }};
}

/// Print the clap-generated help for one subcommand (name + doc + usage).
fn variant_help(name: &str) -> ExitCode {
    let mut cmd = Cli::command();
    if let Some(sub) = cmd.find_subcommand(name) {
        let mut sub = sub.clone();
        let _ = sub.write_help(&mut std::io::stdout());
        println!();
    }
    ExitCode::SUCCESS
}

/// D1041 helper shared by the `gen-fingerprint` match arm.
fn run_gen_fingerprint(args: &[String]) -> ExitCode {
    match flag_str(args, "--out") {
        // D1041: record main's behaviour (after the full identity check) for ti gen --main-fingerprint on a box
        Some(p) => match genguard::write_fingerprint(&p) {
            Ok(()) => {
                println!("gen-fingerprint: wrote {p}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        None => {
            eprintln!("usage: ti gen-fingerprint --out FILE");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    // D2276/D35: a stale or copied hub binary must never do work. Metadata
    // requests (`--hub-stamp`, `--self-hash`) are answered before verification
    // so `tools/publish_hub.ps1` can inspect a not-yet-stamped copy.
    let hub_argv: Vec<String> = std::env::args().collect();
    if let Some(code) = ti_common::hubstamp::handle_meta_args(&hub_argv, &HUB_META) {
        return code;
    }
    if let Err(e) = ti_common::hubstamp::verify_current_exe(&HUB_META) {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    // (D2005): clap validates shape FIRST (unknown subcommand -> exit 2;
    // per-subcommand --help is intercepted by arm!() and never launches work).
    let cli = Cli::parse();
    let Some(cmd) = cli.command else {
        print_help();
        return ExitCode::SUCCESS;
    };
    match cmd {
        TiCommand::Sprt { args } => arm!(&args, "sprt", run_sprt_cli(&args)),
        TiCommand::Spsa { args } => arm!(&args, "spsa", spsa::run_spsa(&args)),
        TiCommand::Gate { args } => arm!(&args, "gate", gate::run_gate(&args)),
        TiCommand::Log { args } => arm!(&args, "log", gate::run_log(&args)),
        TiCommand::MergeCheck { args } => arm!(&args, "merge-check", gate::run_merge_check(&args)),
        TiCommand::Data { args } => arm!(&args, "data", data::run_data(&args)),
        TiCommand::Train { args } => arm!(&args, "train", run_train_subcmd(&args)),
        TiCommand::Relabel { args } => arm!(&args, "relabel", run_relabel_local(&args)),
        TiCommand::Policy { args } => arm!(&args, "policy", policy::run_policy(&args)),
        TiCommand::Policy2 { args } => arm!(&args, "policy2", policy2::run(&args)),
        TiCommand::Ordfit { args } => arm!(&args, "ordfit", ordfit::run(&args)),
        TiCommand::ProofLines { args } => arm!(&args, "proof-lines", proofline::run(&args)),
        TiCommand::HuntGuard { args } => arm!(&args, "hunt-guard", match huntguard::run(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("hunt-guard: {e}");
                ExitCode::FAILURE
            }
        }),
        TiCommand::Keyjoin { args } => arm!(&args, "keyjoin", match keyjoin::run(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        }),
        TiCommand::Ltc { args } => arm!(&args, "ltc", match ltc::run(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        }),
        TiCommand::PolicyRl { args } => arm!(&args, "policy-rl", policy2::run_rl(&args)),
        TiCommand::BotzoneUpload { args } => arm!(&args, "botzone-upload", bzupload::run(&args)),
        TiCommand::Botzone { args } => arm!(&args, "botzone", botzone::run_botzone(&args)),
        TiCommand::Analyze { args } => arm!(&args, "analyze", games::run_analyze(&args)),
        TiCommand::Gen { args } => arm!(&args, "gen", gen::run_gen(&args)),
        TiCommand::GenFingerprint { args } => arm!(&args, "gen-fingerprint", run_gen_fingerprint(&args)),
        TiCommand::Dag { args } => arm!(&args, "dag", dag::run_dag(&args)),
        TiCommand::Insight { args } => arm!(&args, "insight", games::run_insight(&args)),
        TiCommand::Bookprune { args } => arm!(&args, "bookprune", games::run_bookprune(&args)),
        TiCommand::Pool { args } => arm!(&args, "pool", games::run_pool(&args)),
        TiCommand::Harvest { args } => arm!(&args, "harvest", games::run_harvest(&args)),
        TiCommand::Bookgen { args } => arm!(&args, "bookgen", book::run_bookgen(&args)),
    }
}

fn print_help() {
    // Subcommand list is generated strictly from clap (D2109): the hand-written
    // list went stale at 13 of 30+ subcommands.
    let mut cmd = Cli::command();
    let _ = cmd.write_help(&mut std::io::stdout());
    println!();
    println!(
        "EXAMPLES:\n\
         \x20 ti gate --test HEAD --kind search --time-ms 100"
    );
}

fn run_relabel_local(args: &[String]) -> ExitCode {
    // LAWS A12 / D22 / D24b: legacy fixed-node relabeler is refused on the standard path.
    // Standard relabeling runs via `ti data queue-relabel` + `ti ltc --targets` / `--rootq-tdat`
    // using canonical `armD` (`armlabel::label_position`: SmallNet OFF, cold-TT + hot-EvalCache).
    let exp = genguard::experiment(args);
    genguard::announce("relabel", &exp);
    if exp.is_none() {
        eprintln!("relabel: legacy fixed-node relabeler is refused on the standard path (LAWS D22/D24b); use `ti data queue-relabel` + `ti ltc --targets ...` (or `--rootq-tdat ...`) which runs canonical armD (cold-TT + hot-EvalCache, SmallNet OFF)");
        return ExitCode::FAILURE;
    }
    if let Err(e) = genguard::refuse_weakening_flags("relabel", args, &["--nodes"]) {
        let _ = e;
        eprintln!("relabel: flat `--nodes` fixed-budget labeling is forbidden even under `--experiment` (LAWS D24b); using canonical `armlabel::label_position` (armD)");
        return ExitCode::FAILURE;
    }
    let force = has_flag(args, "--force");
    for (flag, is_out) in [("--tdat", false), ("--tdat-out", true), ("--out", true), ("--rootq-out", true), ("--in", false)] {
        if let Some(p) = flag_str(args, flag) {
            let r = if is_out { genguard::check_output("relabel", &exp, &p) } else { genguard::check_inputs("relabel", &exp, [p.as_str()]) };
            if let Err(e) = r {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(pol) = flag_str(args, "--policy") {
        titanium::policy::configure(&pol);
    }
    match genguard::require_main_engine("relabel") {
        Ok(id) => eprintln!("relabel: engine = current main {} (identity check: {} positions, {} nodes equal)", id.main_commit, id.positions, id.nodes),
        Err(e) => eprintln!("relabel: EXPERIMENT engine differs from main (allowed in an experiment): {e}"),
    }
    if let Err(e) = crate::armlabel::init_label_process("relabel") {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    let threads = resolve_threads(args);
    let tt_bits = flag_u64(args, "--tt-bits")
        .map_or(crate::armlabel::LABEL_TT_BITS, |v| (v as usize).clamp(10, 25));
    let net_spec = flag_str(args, "--net")
        .or_else(|| flag_str(args, "--network"))
        .unwrap_or_else(|| "bundled".into());
    let owned_net: Option<Nnue> = if net_spec == "bundled" {
        None
    } else {
        match Nnue::load(&net_spec) {
            Ok(n) => Some(n),
            Err(e) => {
                eprintln!("relabel: load net {net_spec}: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    let nn: &'static Nnue = match owned_net {
        Some(n) => Box::leak(Box::new(n)),
        None => Nnue::bundled_static(),
    };

    if let Some(tdat_in) = flag_str(args, "--tdat") {
        let Some(tdat_out) = flag_str(args, "--tdat-out") else {
            eprintln!("relabel: --tdat-out <out_stem> is required with --tdat");
            return ExitCode::FAILURE;
        };
        let out_file = format!("{tdat_out}.tdat");
        let no_rootq = has_flag(args, "--no-rootq");
        let explicit_rq_out = flag_str(args, "--rootq-out");
        if no_rootq && explicit_rq_out.is_some() {
            eprintln!("relabel: cannot pass both --no-rootq and --rootq-out");
            return ExitCode::FAILURE;
        }
        let rootq_out_path = if no_rootq {
            None
        } else {
            let p = explicit_rq_out.unwrap_or_else(|| format!("{tdat_out}.rootq.bin"));
            if let Err(e) = genguard::check_output("relabel", &exp, &p) {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
            Some(p)
        };
        if !force && Path::new(&out_file).exists() {
            eprintln!("relabel: {out_file} exists; refusing to overwrite (pick a new --tdat-out)");
            return ExitCode::FAILURE;
        }
        if let Some(rq_p) = &rootq_out_path {
            if !force && Path::new(rq_p).exists() {
                eprintln!("relabel: {rq_p} exists; refusing to overwrite (pick a new --tdat-out / --rootq-out)");
                return ExitCode::FAILURE;
            }
        }
        let mut t = match trainer::Tdat::open(&tdat_in) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("relabel: {e}");
                return ExitCode::FAILURE;
            }
        };
        if let Some(parent) = Path::new(&tdat_out).parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    eprintln!("relabel: mkdir: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        let tmp = format!("{tdat_out}.tdat.tmp");
        let rq_tmp = rootq_out_path.as_ref().map(|p| format!("{p}.tmp"));
        // LAWS A14 (user D1307): after every finished block the output is flushed and `<out>.tdat.progress` records the
        // rows done (atomic); STOP in the output folder or C:/gitProjects/STOP_ALL stops within a few positions (the
        // unfinished block is discarded, everything before it is kept); --resume continues after the last finished block.
        let progress = format!("{tdat_out}.tdat.progress");
        let run_dir = Path::new(&tdat_out).parent().map(|p| if p.as_os_str().is_empty() { std::path::PathBuf::from(".") } else { p.to_path_buf() }).unwrap_or_else(|| ".".into());
        if let Some(f) = stopctl::requested(Some(&run_dir)) {
            eprintln!("relabel: stop file {f} exists: remove it to run");
            return ExitCode::FAILURE;
        }
        let resume = has_flag(args, "--resume");
        let mut done = 0usize;
        let file = if resume && Path::new(&tmp).exists() && Path::new(&progress).exists() {
            done = fs::read_to_string(&progress).ok().and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(0);
            let f = match fs::OpenOptions::new().write(true).open(&tmp) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("relabel --resume: open {tmp}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            // drop a half-written block: the file keeps exactly the rows the progress file names
            if let Err(e) = f.set_len((done * data::REC) as u64) {
                eprintln!("relabel --resume: truncate {tmp}: {e}");
                return ExitCode::FAILURE;
            }
            println!("relabel: RESUMED {tmp} at row {done}");
            let mut f = f;
            let _ = std::io::Seek::seek(&mut f, std::io::SeekFrom::End(0));
            f
        } else {
            if Path::new(&tmp).exists() {
                eprintln!("relabel: {tmp} exists (an unfinished run): continue it with --resume, or delete it to start over");
                return ExitCode::FAILURE;
            }
            match fs::File::create(&tmp) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("relabel: create {tmp}: {e}");
                    return ExitCode::FAILURE;
                }
            }
        };
        let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
        let mut rq_w = match &rq_tmp {
            Some(rp) => {
                if let Some(parent) = Path::new(rp).parent().filter(|p| !p.as_os_str().is_empty()) {
                    if let Err(e) = fs::create_dir_all(parent) {
                        eprintln!("relabel: mkdir rootQ dir: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                let rf = if resume && done > 0 && Path::new(rp).exists() {
                    fs::OpenOptions::new().append(true).create(true).open(rp)
                } else {
                    fs::File::create(rp)
                };
                match rf {
                    Ok(f) => Some(std::io::BufWriter::with_capacity(1 << 20, f)),
                    Err(e) => {
                        eprintln!("relabel: create {rp}: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            None => None,
        };
        let total = t.rows;
        println!(
            "=== TitaniumTest Canonical armD .tdat Relabeler ===\n\
             Input    : {tdat_in}.tdat ({total} rows, {:.1} MB streaming)\n\
             Output   : {out_file} (+ rootQ={})\n\
             Config   : armD cold-TT 2^{tt_bits} + hot-EvalCache 2^{}, {threads} threads, net={net_spec}",
            (total * data::REC) as f64 / 1_048_576.0,
            rootq_out_path.as_deref().unwrap_or("disabled"),
            crate::armlabel::LABEL_ECACHE_BITS
        );
        let t0 = Instant::now();
        let mut batch: Vec<data::Rec> = Vec::with_capacity(1 << 16);
        let aborted = std::sync::atomic::AtomicBool::new(false);
        let poison_skipped = AtomicUsize::new(0);
        let rq_frames_written = AtomicUsize::new(0);
        let rq_enabled = rq_w.is_some();
        while done < total {
            if let Some(f) = stopctl::requested(Some(&run_dir)) {
                let _ = w.flush();
                let _ = w.get_ref().sync_data();
                if let Some(rw) = rq_w.as_mut() {
                    let _ = rw.flush();
                    let _ = rw.get_ref().sync_data();
                }
                let _ = stopctl::write_atomic(&progress, done.to_string().as_bytes());
                println!("relabel: STOPPED by {f} at row {done} of {total}: {tmp} + {progress} kept; the same command + --resume continues");
                return ExitCode::SUCCESS;
            }
            batch.clear();
            let take = (total - done).min(1 << 16);
            if let Err(e) = t.read_block(done, take, &mut batch) {
                eprintln!("relabel: read: {e}");
                return ExitCode::FAILURE;
            }
            let scores: Vec<std::sync::atomic::AtomicI32> = (0..batch.len())
                .map(|_| std::sync::atomic::AtomicI32::new(i32::MIN))
                .collect();
            let next_idx = AtomicUsize::new(0);
            let batch_rq_bytes = std::sync::Mutex::new(Vec::<u8>::new());
            let batch_rq_count = AtomicUsize::new(0);
            let t_b = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    let batch_ref = &batch;
                    let scores_ref = &scores;
                    let next_ref = &next_idx;
                    let batch_rq_ref = &batch_rq_bytes;
                    let batch_rq_n_ref = &batch_rq_count;
                    let (aborted, run_dir) = (&aborted, &run_dir);
                    sc.spawn(move || {
                        let mut searcher = crate::armlabel::new_label_searcher(Some(nn), tt_bits);
                        let mut local_rq = Vec::<u8>::new();
                        let mut local_rq_n = 0usize;
                        loop {
                            if aborted.load(Ordering::Relaxed) || stopctl::requested(Some(run_dir)).is_some() {
                                aborted.store(true, Ordering::Relaxed);
                                break;
                            }
                            let i = next_ref.fetch_add(16, Ordering::Relaxed);
                            if i >= batch_ref.len() {
                                break;
                            }
                            for j in i..(i + 16).min(batch_ref.len()) {
                                let b = mapper::board_of(&batch_ref[j], 0);
                                let lab = crate::armlabel::label_position(&mut searcher, nn, b.occ[0], b.occ[1], b.turn);
                                let sc_val = match lab.use_ {
                                    crate::armlabel::LabelUse::DropPoison => i32::MIN,
                                    crate::armlabel::LabelUse::ProvenMate | crate::armlabel::LabelUse::Keep | crate::armlabel::LabelUse::SkipTooEasy => lab.score,
                                };
                                scores_ref[j].store(sc_val, Ordering::Relaxed);
                                if rq_enabled
                                    && !matches!(lab.use_, crate::armlabel::LabelUse::DropPoison)
                                {
                                    if let Some(frame) = crate::armlabel::rootq_from_label(&lab, &b, &b) {
                                        local_rq.extend_from_slice(&frame);
                                        local_rq_n += 1;
                                    }
                                }
                            }
                        }
                        if !aborted.load(Ordering::Relaxed) && !local_rq.is_empty() {
                            batch_rq_ref.lock().unwrap().extend_from_slice(&local_rq);
                            batch_rq_n_ref.fetch_add(local_rq_n, Ordering::Relaxed);
                        }
                    });
                }
            });
            if aborted.load(Ordering::Relaxed) {
                // the block is unfinished: discard it, keep everything before it
                let _ = w.flush();
                let _ = w.get_ref().sync_data();
                if let Some(rw) = rq_w.as_mut() {
                    let _ = rw.flush();
                    let _ = rw.get_ref().sync_data();
                }
                let _ = stopctl::write_atomic(&progress, done.to_string().as_bytes());
                println!("relabel: STOPPED at row {done} of {total} (unfinished block discarded): {tmp} + {progress} kept; the same command + --resume continues");
                return ExitCode::SUCCESS;
            }
            for (r, s_at) in batch.iter_mut().zip(scores.iter()) {
                let s = s_at.load(Ordering::Relaxed);
                if s == i32::MIN {
                    poison_skipped.fetch_add(1, Ordering::Relaxed);
                } else {
                    r.cp = s as f32;
                    r.relabel_src = 3;
                }
                if let Err(e) = w.write_all(&r.to_bytes()) {
                    eprintln!("relabel: write: {e}");
                    return ExitCode::FAILURE;
                }
            }
            if let Some(rw) = rq_w.as_mut() {
                let bytes = batch_rq_bytes.into_inner().unwrap();
                if !bytes.is_empty() {
                    if let Err(e) = rw.write_all(&bytes) {
                        eprintln!("relabel: rootq write: {e}");
                        return ExitCode::FAILURE;
                    }
                    rq_frames_written.fetch_add(batch_rq_count.load(Ordering::Relaxed), Ordering::Relaxed);
                }
            }
            done += batch.len();
            if let Err(e) = w.flush() {
                eprintln!("relabel: flush: {e}");
                return ExitCode::FAILURE;
            }
            let _ = w.get_ref().sync_data();
            if let Some(rw) = rq_w.as_mut() {
                if let Err(e) = rw.flush() {
                    eprintln!("relabel: rootq flush: {e}");
                    return ExitCode::FAILURE;
                }
                let _ = rw.get_ref().sync_data();
            }
            if let Err(e) = stopctl::write_atomic(&progress, done.to_string().as_bytes()) {
                eprintln!("relabel: {e}");
                return ExitCode::FAILURE;
            }
            let dt = t_b.elapsed().as_secs_f64();
            println!(
                "[tdat {done:>8}/{total} ({:.1}%)] {} pos in {dt:.1}s ({:.0} pos/s, rootQ={}, total {:.1}m)",
                done as f64 * 100.0 / total.max(1) as f64,
                batch.len(),
                batch.len() as f64 / dt.max(1e-6),
                rq_frames_written.load(Ordering::Relaxed),
                t0.elapsed().as_secs_f64() / 60.0
            );
        }
        if let Err(e) = w.flush() {
            eprintln!("relabel: flush: {e}");
            return ExitCode::FAILURE;
        }
        let _ = w.get_ref().sync_data();
        drop(w);
        if let Some(mut rw) = rq_w {
            if let Err(e) = rw.flush() {
                eprintln!("relabel: rootq flush: {e}");
                return ExitCode::FAILURE;
            }
            let _ = rw.get_ref().sync_data();
            drop(rw);
            if let (Some(rp), Some(rq_p)) = (&rq_tmp, &rootq_out_path) {
                if fs::metadata(rq_p).is_ok() {
                    let _ = fs::remove_file(rq_p);
                }
                if let Err(e) = fs::rename(rp, rq_p) {
                    eprintln!("relabel: rootq rename: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if fs::metadata(&out_file).is_ok() {
            let _ = fs::remove_file(&out_file);
        }
        if let Err(e) = fs::rename(&tmp, &out_file) {
            eprintln!("relabel: rename: {e}");
            return ExitCode::FAILURE;
        }
        let desc = format!(
            "relabel({tdat_in},armD,tt_bits={tt_bits},ecache={},net={net_spec},poison_skipped={},rootq_frames={})",
            crate::armlabel::LABEL_ECACHE_BITS,
            poison_skipped.load(Ordering::Relaxed),
            rq_frames_written.load(Ordering::Relaxed)
        );
        if let Err(e) = data::write_tdat_manifest(&tdat_out, &desc, total) {
            eprintln!("relabel: manifest: {e}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    let Some(bin_path) = flag_str(args, "--bin") else {
        eprintln!("relabel: --bin <dis_positions.bin> or --tdat <stem> is required");
        return ExitCode::FAILURE;
    };
    let Some(out_dir) = flag_str(args, "--out") else {
        eprintln!("relabel: --out <out_dir> is required");
        return ExitCode::FAILURE;
    };

    fs::create_dir_all(&out_dir).expect("relabel: create out_dir");
    if let Some(f) = stopctl::requested(Some(Path::new(&out_dir))) {
        eprintln!("relabel: stop file {f} exists: remove it to run");
        return ExitCode::FAILURE;
    }
    let data = fs::read(&bin_path).unwrap_or_else(|e| panic!("relabel: read {bin_path}: {e}"));
    let total_rows = data.len() / crate::geom::POS_REC_BYTES;
    let total_chunks = (total_rows + RELABEL_CHUNK_SIZE - 1) / RELABEL_CHUNK_SIZE;

    let mut todo_chunks = Vec::new();
    for cid in 0..total_chunks {
        let p_c = format!("{out_dir}/c_{cid}.txt");
        if !Path::new(&p_c).exists() {
            todo_chunks.push(cid);
        }
    }
    let done_init = total_chunks - todo_chunks.len();
    println!(
        "=== TitaniumTest Persistent Relabeler (armD) ===\n\
         Bin File : {bin_path} ({total_rows} rows, {:.1} MB loaded ONCE in RAM)\n\
         Out Dir  : {out_dir}\n\
         Progress : {done_init}/{total_chunks} chunks already done ({} remaining)\n\
         Config   : armD cold-TT 2^{tt_bits} + hot-EvalCache 2^{}, {threads} threads",
        data.len() as f64 / 1_048_576.0,
        todo_chunks.len(),
        crate::armlabel::LABEL_ECACHE_BITS
    );

    let t0 = Instant::now();
    let aborted = std::sync::atomic::AtomicBool::new(false);
    let stop_dir = Path::new(&out_dir);
    for (k, &cid) in todo_chunks.iter().enumerate() {
        let kept = done_init + k;
        if let Some(f) = stopctl::requested(Some(stop_dir)) {
            println!("relabel: STOPPED cleanly by {f} before chunk {cid} ({kept}/{total_chunks} chunks kept)");
            return ExitCode::SUCCESS;
        }
        let p_c = format!("{out_dir}/c_{cid}.txt");
        if Path::new(&p_c).exists() {
            continue;
        }
        let lo = cid * RELABEL_CHUNK_SIZE;
        let hi = ((cid + 1) * RELABEL_CHUNK_SIZE).min(total_rows);
        let count = hi.saturating_sub(lo);
        let results: Vec<Mutex<(i32, u32, u64)>> = (0..count).map(|_| Mutex::new((0, 0, 0))).collect();
        let next_idx = AtomicUsize::new(0);
        let t_chunk = Instant::now();

        std::thread::scope(|sc| {
            for _ in 0..threads {
                let data_ref = &data;
                let results_ref = &results;
                let next_idx_ref = &next_idx;
                let aborted_ref = &aborted;
                sc.spawn(move || {
                    let mut searcher = crate::armlabel::new_label_searcher(Some(nn), tt_bits);
                    loop {
                        if aborted_ref.load(Ordering::Relaxed) || stopctl::requested(Some(stop_dir)).is_some() {
                            aborted_ref.store(true, Ordering::Relaxed);
                            break;
                        }
                        let i = next_idx_ref.fetch_add(32, Ordering::Relaxed);
                        if i >= count {
                            break;
                        }
                        for j in i..(i + 32).min(count) {
                            let row = lo + j;
                            let rec = &data_ref[row * 25..row * 25 + 25];
                            let u = |off: usize| u64::from_le_bytes(rec[off..off + 8].try_into().unwrap());
                            let b = Board::from_occ(u(0), u(8), u(16), rec[24]);
                            let lab = crate::armlabel::label_position(&mut searcher, nn, b.occ[0], b.occ[1], b.turn);
                            let sc_val = match lab.use_ {
                                crate::armlabel::LabelUse::DropPoison => i32::MIN,
                                crate::armlabel::LabelUse::ProvenMate | crate::armlabel::LabelUse::Keep | crate::armlabel::LabelUse::SkipTooEasy => lab.score,
                            };
                            *results_ref[j].lock().unwrap() = (sc_val, lab.depth, lab.nodes);
                        }
                    }
                });
            }
        });
        if aborted.load(Ordering::Relaxed) {
            println!("relabel: STOPPED cleanly during chunk {cid} (partial chunk discarded; {kept}/{total_chunks} chunks kept)");
            return ExitCode::SUCCESS;
        }

        let mut out_str = String::with_capacity(count * 16);
        for slot in &results {
            let (sc, d, n) = *slot.lock().unwrap();
            out_str.push_str(&format!("{sc} {d} {n}\n"));
        }
        let tmp_p = format!("{out_dir}/c_{cid}.tmp");
        fs::write(&tmp_p, out_str).expect("write tmp chunk");
        fs::rename(&tmp_p, &p_c).expect("rename final chunk");

        let dt = t_chunk.elapsed().as_secs_f64();
        let total_done = done_init + k + 1;
        println!(
            "[Chunk {cid:>4} | {total_done}/{total_chunks} ({:.1}%)] {count} pos in {dt:.1}s ({:.0} pos/s, elapsed {:.1}m)",
            total_done as f64 * 100.0 / total_chunks as f64,
            count as f64 / dt.max(1e-6),
            t0.elapsed().as_secs_f64() / 60.0
        );
    }
    ExitCode::SUCCESS
}

fn run_train_subcmd(args: &[String]) -> ExitCode {
    match args.first().map(String::as_str) {
        Some("run") => return trainer::run_train(&args[1..]),
        Some("parity") => return trainer::run_parity(&args[1..]),
        Some("check") => return trainer::run_check(&args[1..]),
        Some("export") => return export::run_export(&args[1..]),
        Some("buckets") => return trainer::run_buckets(&args[1..]),
        Some("probe") => return probe::run_probe(&args[1..]),
        Some("shrink") => return shrink::run_shrink(&args[1..]),
        Some("rank") => return shrink::run_rank(&args[1..]),
        Some("upscale") => return shrink::run_upscale(&args[1..]),
        Some("upscale-t5b") => return tnn5_train::run_upscale_t5b(&args[1..]),
        Some("convert5") => return tnn5_train::run_convert5(&args[1..]),
        Some("convert6") => return tnn5_train::run_convert6(&args[1..]),
        #[cfg(feature = "gpu")]
        Some("policy2") => {
            return match pol2_train::run(&args[1..]) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("policy2: {e}");
                    std::process::ExitCode::FAILURE
                }
            };
        }
        #[cfg(feature = "gpu")]
        Some("tuple32") => {
            return match tuple_train::run(&args[1..]) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("tuple32: {e}");
                    std::process::ExitCode::FAILURE
                }
            };
        }
        #[cfg(feature = "gpu")]
        Some("tuple22") => {
            return match tuple2_train::run(&args[1..]) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("tuple22: {e}");
                    std::process::ExitCode::FAILURE
                }
            };
        }
        #[cfg(feature = "gpu")]
        Some("kata-build") => {
            return match kata_build::run(&args[1..]) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("kata-build: {e}");
                    std::process::ExitCode::FAILURE
                }
            };
        }
        Some("root-q") => {
            return match rootq::run(&args[1..]) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("root-q: {e}");
                    std::process::ExitCode::FAILURE
                }
            };
        }
        #[cfg(feature = "gpu")]
        Some("pol3") => {
            return match pol3_train::run(&args[1..]) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("pol3: {e}");
                    std::process::ExitCode::FAILURE
                }
            };
        }
        #[cfg(feature = "gpu")]
        Some("sn3") => {
            return match sn3_train::run(&args[1..]) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("sn3: {e}");
                    std::process::ExitCode::FAILURE
                }
            };
        }
        #[cfg(feature = "gpu")]
        Some("smallnet2") => {
            return match sn2_train::run(&args[1..]) {
                Ok(()) => std::process::ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("smallnet2: {e}");
                    std::process::ExitCode::FAILURE
                }
            };
        }
        Some("parity5dump") => return tnn5_train::run_parity5dump(&args[1..]),
        Some("split") => return shrink::run_split(&args[1..]),
        Some("remap") => return shrink::run_remap(&args[1..]),
        Some("smallnet") => return smallnet::run_smallnet(&args[1..]),
        Some("snarch") => return snarch::run_snarch(&args[1..]),
        Some("tsn4") => return tsn4::run_cmd(&args[1..]),
        Some("modal") => return modal::run_modal(&args[1..]),
        #[cfg(feature = "gpu")]
        Some("gpu-parity") => {
            let a = &args[1..];
            let td = flag_str(a, "--tdat").unwrap_or_default();
            let n = flag_u64(a, "--n").unwrap_or(512) as usize;
            let r = if let Some(arch) = flag_str(a, "--arch") {
                gpu_tnn5::parity(&arch, &td, n)
            } else {
                gpu::parity(&flag_str(a, "--init").unwrap_or_else(|| "bundled".into()), &td, n)
            };
            return match r {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::FAILURE
                }
            };
        }
        _ => {}
    }
    let init_spec = flag_str(args, "--init").unwrap_or_else(|| "bundled".to_string());
    let Some(bin_path) = flag_str(args, "--bin") else {
        eprintln!("train: --bin <dis_positions.bin> is required");
        return ExitCode::FAILURE;
    };
    let Some(labels_dir) = flag_str(args, "--labels-dir") else {
        eprintln!("train: --labels-dir <out_dir> is required");
        return ExitCode::FAILURE;
    };
    let out_path = flag_str(args, "--out").unwrap_or_else(|| "nnue_candidate.tnn".to_string());
    let epochs = flag_u64(args, "--epochs").unwrap_or(3).max(1) as usize;
    let batch_size = flag_u64(args, "--batch-size").unwrap_or(1024).max(1) as usize;
    let lr = flag_f64(args, "--lr").unwrap_or(0.0002) as f32;
    let wd = flag_f64(args, "--wd").unwrap_or(0.0001) as f32;
    let max_chunks = flag_u64(args, "--max-chunks").map(|v| v as usize);
    let threads = resolve_threads(args);

    let code = train::run_train_cli(
        &init_spec,
        &bin_path,
        &labels_dir,
        &out_path,
        epochs,
        batch_size,
        lr,
        wd,
        threads,
        max_chunks,
    );
    if code != ExitCode::SUCCESS {
        return code;
    }
    if has_flag(args, "--auto-sprt") {
        let book = flag_str(args, "--book")
            .unwrap_or_else(|| "C:\\gitProjects\\titanium-ataxx\\data\\nnue\\book100.txt".to_string());
        let sprt_args = vec![
            "--candidate".to_string(),
            out_path,
            "--baseline".to_string(),
            "self".to_string(),
            "--book".to_string(),
            book,
            "--threads".to_string(),
            threads.to_string(),
            "--time-ms".to_string(),
            flag_u64(args, "--time-ms").unwrap_or(50).to_string(),
            "--max-games".to_string(),
            flag_u64(args, "--max-games").unwrap_or(100).to_string(),
            "--elo0".to_string(),
            "0.0".to_string(),
            "--elo1".to_string(),
            "5.0".to_string(),
        ];
        return run_sprt_cli(&sprt_args);
    }
    ExitCode::SUCCESS
}

pub use ti_common::flags::{flag_f64, flag_str, flag_u64, has_flag};

/// Automatically hill-climbs thread count from physical cores (`logical / 2`) up to
/// `logical` hyperthreads, stopping as soon as throughput hits diminishing returns (< 2% gain)
/// or regresses due to SMT / L3 cache contention.
fn autotune_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(1);
    if logical <= 2 {
        return logical;
    }
    let phys = (logical / 2).max(1);
    let step = if logical - phys >= 4 { 2 } else { 1 };
    let mut candidates: Vec<usize> = (phys..=logical).step_by(step).collect();
    if *candidates.last().unwrap_or(&0) != logical {
        candidates.push(logical);
    }

    println!(
        "[Autotune] Probing hyperthread scaling across {:?} threads (1 thread/search, parallel queues)...",
        candidates
    );
    let nn = Nnue::bundled_static();
    let probe_board = Board::start();
    let mut best_threads = phys;
    let mut best_nps = 0.0f64;

    for &t in &candidates {
        let stop = AtomicBool::new(false);
        let total_nodes = std::sync::atomic::AtomicU64::new(0);
        let t0 = Instant::now();
        std::thread::scope(|sc| {
            for _ in 0..t {
                let stop = &stop;
                let total_nodes = &total_nodes;
                sc.spawn(move || {
                    let mut searcher = Searcher::with_tt_bits_unconfigured(18);
                    searcher.set_nnue(Some(nn));
                    let limits = SearchLimits {
                        time: None,
                        max_nodes: Some(2500),
                        max_depth: u8::MAX,
                    };
                    while !stop.load(Ordering::Relaxed) {
                        searcher.reset_for_new_game();
                        let r = searcher.search(&probe_board, &limits);
                        total_nodes.fetch_add(r.nodes, Ordering::Relaxed);
                    }
                });
            }
            std::thread::sleep(Duration::from_millis(280));
            stop.store(true, Ordering::Relaxed);
        });
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        let nodes = total_nodes.load(Ordering::Relaxed);
        let mnps = (nodes as f64 / elapsed) / 1_000_000.0;
        let gain_pct = if best_nps > 0.0 {
            (mnps - best_nps) * 100.0 / best_nps
        } else {
            100.0
        };
        println!("  -> {t:>2} threads: {mnps:>6.2} Mnps ({gain_pct:+.1}%)");

        if best_nps == 0.0 {
            best_nps = mnps;
            best_threads = t;
        } else if gain_pct >= 2.0 {
            best_nps = mnps;
            best_threads = t;
        } else {
            println!(
                "[Autotune] Diminishing returns / contention at {t} threads ({gain_pct:+.1}%); locking best={best_threads} threads ({best_nps:.2} Mnps)."
            );
            return best_threads;
        }
    }
    println!(
        "[Autotune] Locked optimal thread count: {best_threads} threads ({best_nps:.2} Mnps)."
    );
    best_threads
}

/// Resolves worker concurrency:
/// - Explicit `--threads N` overrides everything.
/// - `--hyperthread` / `--autotune` runs the hill-climbing throughput probe into the SMT range.
/// - Otherwise defaults safely to physical cores (`(logical / 2).max(1)`) so hyperthreading is never
///   used unless explicitly requested.
pub(crate) fn resolve_threads(args: &[String]) -> usize {
    if let Some(t) = flag_u64(args, "--threads") {
        return t.max(1) as usize;
    }
    if has_flag(args, "--hyperthread") || has_flag(args, "--autotune") {
        return autotune_threads();
    }
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(1);
    (logical / 2).max(1)
}

// ============================================================================
// UAI External Engine Process Driver
// ============================================================================

pub(crate) struct UaiEngine {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl UaiEngine {
    pub(crate) fn spawn(cmd_line: &str) -> Result<Self, String> {
        let parts: Vec<&str> = cmd_line.split_whitespace().collect();
        assert!(!parts.is_empty(), "UaiEngine::spawn: empty command");
        let mut command = Command::new(parts[0]);
        for arg in &parts[1..] {
            command.arg(arg);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn '{cmd_line}' failed: {e}"))?;
        let stdin = child.stdin.take().ok_or("missing stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("missing stdout")?);
        let mut eng = UaiEngine {
            child,
            stdin,
            stdout,
        };
        eng.send("uai")?;
        eng.wait_for("uaiok")?;
        // mandatory: every gate move must record what the engine thought (score, depth, nodes); refuse silent engines
        eng.new_game()?;
        let (_, t) = eng.search_move(&Board::start(), None, Some(200))?;
        if (t.score.is_none() && t.mate.is_none()) || t.depth.is_none() || t.nodes.is_none() {
            return Err(format!("engine '{cmd_line}' prints no 'info depth .. score .. nodes ..' line before bestmove: evals are mandatory for gate analysis (build the engine from exp/uai-info or later)"));
        }
        Ok(eng)
    }

    fn send(&mut self, line: &str) -> Result<(), String> {
        writeln!(self.stdin, "{line}").map_err(|e| format!("write '{line}': {e}"))?;
        self.stdin
            .flush()
            .map_err(|e| format!("flush '{line}': {e}"))
    }

    fn wait_for(&mut self, prefix: &str) -> Result<String, String> {
        let mut buf = String::new();
        loop {
            buf.clear();
            let n = self
                .stdout
                .read_line(&mut buf)
                .map_err(|e| format!("read_line waiting for {prefix}: {e}"))?;
            if n == 0 {
                return Err(format!("EOF waiting for '{prefix}'"));
            }
            let trimmed = buf.trim();
            if trimmed.starts_with(prefix) {
                return Ok(trimmed.to_string());
            }
        }
    }

    pub(crate) fn new_game(&mut self) -> Result<(), String> {
        self.send("uainewgame")?;
        self.send("isready")?;
        self.wait_for("readyok")?;
        Ok(())
    }

    pub(crate) fn search_move(
        &mut self,
        b: &Board,
        time_ms: Option<u64>,
        nodes: Option<u64>,
    ) -> Result<(Option<Move>, Thought), String> {
        self.send(&format!("position fen {}", b.to_ataxx_fen()))?;
        let go_cmd = match (time_ms, nodes) {
            (Some(ms), _) => format!("go movetime {ms}"),
            (None, Some(n)) => format!("go nodes {n}"),
            (None, None) => "go movetime 100".to_string(),
        };
        self.send(&go_cmd)?;
        let t0 = Instant::now();
        let mut thought = Thought::default();
        let mut buf = String::new();
        let line = loop {
            buf.clear();
            let n = self.stdout.read_line(&mut buf).map_err(|e| format!("read_line waiting for bestmove: {e}"))?;
            if n == 0 {
                return Err("EOF waiting for 'bestmove'".into());
            }
            let l = buf.trim();
            if l.starts_with("info") && l.contains(" score ") {
                parse_info(l, &mut thought);
            } else if l.starts_with("bestmove ") {
                break l.to_string();
            }
        };
        thought.ms = t0.elapsed().as_millis() as u64;
        let tok = line.split_whitespace().nth(1).unwrap_or("pass");
        Ok((parse_uai_move(b, tok), thought))
    }
}

impl Drop for UaiEngine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Hash label of an engine spec: `self` = bundled net, `*.tnn` = that net, else the exe (first token) plus every
/// `.tnn` argument, so a log always says which binary and which net played.
fn engine_label(spec: &str) -> String {
    if spec == "self" {
        return format!("bundled {}", hash::short_hex(titanium::nnue::BUNDLED_NNUE));
    }
    let path = spec.strip_prefix("tnn:").unwrap_or(spec);
    if path.ends_with(".tnn") && !path.contains(char::is_whitespace) {
        return format!("net {}", hash::file_label(path));
    }
    let mut toks = spec.split_whitespace();
    let exe = toks.next().unwrap_or("");
    let mut out = format!("exe {}", hash::file_label(exe));
    for t in toks.filter(|t| t.ends_with(".tnn")) {
        out.push_str(&format!(" net {}", hash::file_label(t)));
    }
    out
}

fn parse_uai_move(b: &Board, text: &str) -> Option<Move> {
    let token = text.trim();
    if token == "pass" || token == "0000" || token == "none" {
        return None;
    }
    let clean: String = token.chars().filter(|&c| c != '-').collect();
    if clean.len() == 2 {
        let to = Board::parse_sq(&clean)?;
        let legal = b.legal_moves();
        let found = legal.iter().find(|cand| cand.is_clone() && cand.to == to);
        return found;
    }
    if clean.len() == 4 {
        let from = Board::parse_sq(&clean[0..2])?;
        let to = Board::parse_sq(&clean[2..4])?;
        let m = Move { from, to };
        let legal = b.legal_moves();
        let found = legal
            .iter()
            .find(|cand| cand.to == m.to && (cand.is_clone() == m.is_clone() && (cand.is_clone() || cand.from == m.from)));
        return found;
    }
    None
}

/// Per-iteration snapshot recorded from `info depth ...` lines before `bestmove` (`D1668`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IterThought {
    pub depth: u32,
    pub score: Option<i32>,
    pub mate: Option<i32>,
    pub nodes: u64,
    pub ms: u64,
    pub rfh: u8,
    pub mirage: bool,
    pub pv0: String,
    pub pv1: String,
}

/// What the engine reported for one move: score from the MOVER's view (cp, or `mate` in moves when proven:
/// + = mover mates, - = mover is mated; `score` is then None), depth,
/// nodes, wall time measured by the hub, principal variation. External engines: the last `info ... score`
/// line before `bestmove`; missing fields stay None.
#[derive(Clone, Debug, Default)]
pub struct Thought {
    pub score: Option<i32>,
    pub mate: Option<i32>,
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub ms: u64,
    pub pv: String,
    pub iters: Vec<IterThought>,
}

/// One played move with the mover's thought.
#[derive(Clone, Debug)]
pub struct MoveRec {
    pub ply: u16,
    pub side: u8,
    pub mover: &'static str,
    pub mv: String,
    pub thought: Thought,
}

fn parse_info(line: &str, t: &mut Thought) {
    let tok: Vec<&str> = line.split_whitespace().collect();
    let mut i = 0;
    let mut it_ms: u64 = 0;
    let mut it_rfh: u8 = 0;
    let mut it_mir = false;
    while i < tok.len() {
        match tok[i] {
            "depth" => t.depth = tok.get(i + 1).and_then(|v| v.parse().ok()),
            "nodes" => t.nodes = tok.get(i + 1).and_then(|v| v.parse().ok()),
            "time" => it_ms = tok.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0),
            "rfh" => it_rfh = tok.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0),
            "mir" => it_mir = tok.get(i + 1).and_then(|v| v.parse::<u32>().ok()).unwrap_or(0) > 0,
            "score" => match tok.get(i + 1).copied() {
                Some("cp") => {
                    t.score = tok.get(i + 2).and_then(|v| v.parse().ok());
                    t.mate = None;
                }
                Some("mate") => {
                    // a mate is exact: keep the distance, never a made-up cp value
                    t.mate = tok.get(i + 2).and_then(|v| v.parse().ok());
                    t.score = None;
                }
                _ => {}
            },
            "pv" => {
                t.pv = tok[i + 1..].join(" ");
                break;
            }
            _ => {}
        }
        i += 1;
    }
    if let Some(d) = t.depth {
        let mut pv_toks = t.pv.split_whitespace();
        let pv0 = pv_toks.next().unwrap_or("").to_string();
        let pv1 = pv_toks.next().unwrap_or("").to_string();
        let snap = IterThought {
            depth: d,
            score: t.score,
            mate: t.mate,
            nodes: t.nodes.unwrap_or(0),
            ms: it_ms,
            rfh: it_rfh,
            mirage: it_mir,
            pv0,
            pv1,
        };
        if let Some(last) = t.iters.last_mut().filter(|prev| prev.depth == d) {
            *last = snap;
        } else {
            t.iters.push(snap);
        }
    }
}

pub fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push(' '),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn opt<T: std::fmt::Display>(v: &Option<T>) -> String {
    v.as_ref().map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn fmt_iters(iters: &[IterThought]) -> String {
    let mut out = String::new();
    for (idx, it) in iters.iter().enumerate() {
        if idx > 0 {
            out.push(';');
        }
        let sc = it
            .mate
            .map(|m| format!("m{m}"))
            .or_else(|| it.score.map(|s| s.to_string()))
            .unwrap_or_default();
        let mir = if it.mirage { "!" } else { "" };
        if it.pv1.is_empty() {
            out.push_str(&format!("{}:{sc}:{}:{}:{}{mir}:{}", it.depth, it.nodes, it.ms, it.rfh, it.pv0));
        } else {
            out.push_str(&format!(
                "{}:{sc}:{}:{}:{}{mir}:{} {}",
                it.depth, it.nodes, it.ms, it.rfh, it.pv0, it.pv1
            ));
        }
    }
    out
}

/// One JSON line per game: everything needed to replay it and to see what each engine thought on every move.
fn game_json(pair: usize, book_idx: usize, start: &Board, cand_seat: &str, pts_x2: u8, bl: u32, wh: u32, moves: &[MoveRec]) -> String {
    let mv: Vec<String> = moves
        .iter()
        .map(|m| {
            let it_field = if m.thought.iters.is_empty() {
                String::new()
            } else {
                format!(",\"it\":{}", json_str(&fmt_iters(&m.thought.iters)))
            };
            format!(
                "{{\"ply\":{},\"side\":\"{}\",\"mover\":\"{}\",\"move\":{},\"score\":{},\"mate\":{},\"depth\":{},\"nodes\":{},\"ms\":{},\"pv\":{}{}}}",
                m.ply,
                if m.side == 0 { "x" } else { "o" },
                m.mover,
                json_str(&m.mv),
                opt(&m.thought.score),
                opt(&m.thought.mate),
                opt(&m.thought.depth),
                opt(&m.thought.nodes),
                m.thought.ms,
                json_str(&m.thought.pv),
                it_field,
            )
        })
        .collect();
    format!(
        "{{\"pair\":{pair},\"book\":{book_idx},\"start\":{},\"candidate_seat\":\"{cand_seat}\",\"candidate_points\":{},\"final_x\":{bl},\"final_o\":{wh},\"moves\":[{}]}}",
        json_str(&start.to_ataxx_fen()),
        pts_x2 as f64 / 2.0,
        mv.join(",")
    )
}

enum PlayerSlot {
    InProcess(Searcher<'static>),
    External(UaiEngine),
}

impl PlayerSlot {
    fn create(spec: &str) -> Result<Self, String> {
        if spec == "self" {
            Ok(PlayerSlot::InProcess(Searcher::with_main_network()))
        } else if spec.starts_with("tnn:") || (spec.ends_with(".tnn") && !spec.contains(char::is_whitespace)) {
            // a bare net path = in-process searcher; an engine COMMAND that merely ends in .tnn is external
            let path = spec.strip_prefix("tnn:").unwrap_or(spec);
            let loaded = Nnue::load(path).map_err(|e| format!("load tnn '{path}': {e}"))?;
            let leaked: &'static Nnue = Box::leak(Box::new(loaded));
            let mut s = Searcher::new_unconfigured();
            s.set_nnue(Some(leaked));
            Ok(PlayerSlot::InProcess(s))
        } else {
            Ok(PlayerSlot::External(UaiEngine::spawn(spec)?))
        }
    }

    fn reset(&mut self) -> Result<(), String> {
        match self {
            PlayerSlot::InProcess(s) => {
                s.reset_for_new_game();
                Ok(())
            }
            PlayerSlot::External(e) => e.new_game(),
        }
    }

    fn best_move(
        &mut self,
        b: &Board,
        time_ms: Option<u64>,
        nodes: Option<u64>,
    ) -> Result<(Option<Move>, Thought), String> {
        match self {
            PlayerSlot::InProcess(s) => {
                let limits = SearchLimits {
                    time: time_ms.map(Duration::from_millis),
                    max_nodes: nodes,
                    max_depth: u8::MAX,
                };
                let r = s.search(b, &limits);
                let mate = mate_in_moves(r.score);
                let t = Thought {
                    score: if mate.is_some() { None } else { Some(r.score) },
                    mate,
                    depth: Some(r.depth),
                    nodes: Some(r.nodes),
                    ms: r.elapsed.as_millis() as u64,
                    pv: String::new(),
                    iters: Vec::new(),
                };
                Ok((r.best, t))
            }
            PlayerSlot::External(e) => e.search_move(b, time_ms, nodes),
        }
    }
}

/// Play one single game from `start_board`. Returns candidate points * 2 (`2` = win, `1` = draw, `0` = loss).
fn play_single_game(
    start_board: &Board,
    candidate_is_black: bool,
    cand: &mut PlayerSlot,
    base: &mut PlayerSlot,
    cand_time_ms: Option<u64>,
    base_time_ms: Option<u64>,
    nodes: Option<u64>,
    cand_reset_every_move: bool,
    base_reset_every_move: bool,
    rules: Rules,
    moves: &mut Vec<MoveRec>,
) -> Result<(u8, u32, u32, u16), String> {
    cand.reset()?;
    base.reset()?;
    let mut b = *start_board;
    let mut forfeit_winner: Option<u8> = None;
    moves.clear();

    // rules as the typed enum: classic plays the pass first, libataxx (Moonbird/Zataxx)
    // ends when NEITHER side can move, botzone ends the moment EITHER side cannot move
    // (no passes; empties go to the mobile side).
    let libataxx_end = rules == Rules::Libataxx;
    let bz_end = rules == Rules::Botzone;
    let over = |b: &Board| b.game_over() || (libataxx_end && !b.has_moves(0) && !b.has_moves(1)) || (bz_end && (!b.has_moves(0) || !b.has_moves(1)));
    while !over(&b) && b.ply < 300 {
        let side = b.turn;
        if !b.has_moves(side) {
            moves.push(MoveRec { ply: b.ply as u16, side, mover: "-", mv: "0000".into(), thought: Thought::default() });
            b = b.make_pass();
            continue;
        }
        let cand_turn = (side == 0) == candidate_is_black;
        let (mv, thought) = if cand_turn {
            if cand_reset_every_move {
                cand.reset()?;
            }
            cand.best_move(&b, cand_time_ms, nodes)?
        } else {
            if base_reset_every_move {
                base.reset()?;
            }
            base.best_move(&b, base_time_ms, nodes)?
        };
        match mv {
            Some(m) => {
                let mv = if m.is_clone() {
                    Board::sq_name(m.to)
                } else {
                    format!("{}{}", Board::sq_name(m.from), Board::sq_name(m.to))
                };
                let mover = if cand_turn { "candidate" } else { "baseline" };
                moves.push(MoveRec { ply: b.ply as u16, side, mover, mv, thought });
                b = b.make(m);
            }
            None => {
                let mover = if cand_turn { "candidate" } else { "baseline" };
                moves.push(MoveRec { ply: b.ply as u16, side, mover, mv: "FORFEIT".into(), thought });
                forfeit_winner = Some(1 - side);
                break;
            }
        }
    }

    let (mut bl, mut wh) = b.counts();
    let mut bz_winner: Option<u8> = None;
    if bz_end && forfeit_winner.is_none() && over(&b) {
        let empties = 49u32.saturating_sub(bl as u32 + wh as u32);
        let (m0, m1) = (b.has_moves(0), b.has_moves(1));
        if m0 && !m1 {
            bl = (bl as u32 + empties) as _;
        } else if m1 && !m0 {
            wh = (wh as u32 + empties) as _;
        }
        bz_winner = Some(if bl > wh { 0 } else if wh > bl { 1 } else { 2 });
    }
    let winner = forfeit_winner.or(bz_winner).unwrap_or_else(|| {
        if b.ply >= 300 && !over(&b) {
            2
        } else {
            b.winner()
        }
    });
    let pts_x2 = if winner == 2 {
        1
    } else if (winner == 0 && candidate_is_black) || (winner == 1 && !candidate_is_black) {
        2
    } else {
        0
    };
    Ok((pts_x2, bl, wh, b.ply as u16))
}

// ============================================================================
// 1. Multi-Threaded Local SPRT Gate Command
// ============================================================================

fn normalize_engine_spec(spec: &str) -> String {
    let trimmed = spec.trim();
    if trimmed == "self"
        || trimmed == "main"
        || trimmed == "origin/main"
        || trimmed.starts_with("tnn:")
        || (trimmed.ends_with(".tnn") && !trimmed.contains(char::is_whitespace))
    {
        return trimmed.to_string();
    }
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if let Some(&exe) = parts.first() {
        let exe_lower = exe.to_ascii_lowercase();
        let is_titanium_bin = exe_lower.contains("titanium");
        let missing_serve = match parts.get(1) {
            None => true,
            Some(second) => second.starts_with('-'),
        };
        if is_titanium_bin && missing_serve {
            let mut out = format!("{exe} serve");
            for arg in &parts[1..] {
                out.push(' ');
                out.push_str(arg);
            }
            return out;
        }
    }
    trimmed.to_string()
}

fn run_sprt_cli(args: &[String]) -> ExitCode {
    let rules: Rules = match parse_rules(flag_str(args, "--rules").as_deref()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("sprt: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cand_spec = normalize_engine_spec(&flag_str(args, "--candidate").unwrap_or_else(|| "self".to_string()));
    let raw_base_spec = normalize_engine_spec(&flag_str(args, "--baseline").unwrap_or_else(|| "main".to_string()));
    let non_main_ab = has_flag(args, "--non-main-ab");
    let need_main_side = !non_main_ab || raw_base_spec == "main" || raw_base_spec == "origin/main";
    let main_side: Option<gate::Side> = if need_main_side {
        match gate::ensure_main_champion() {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("sprt: failed to verify/build `main` champion: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let base_spec = if raw_base_spec == "main" || raw_base_spec == "origin/main" {
        let ms = main_side.as_ref().expect("main_side required when baseline=main");
        println!(
            "sprt: auto-resolved --baseline main -> {} (commit {}, bundled net {}, [{}])",
            ms.spec(),
            ms.commit,
            ms.net,
            ms.exe_sha
        );
        ms.spec()
    } else {
        if let Some(ms) = main_side.as_ref() {
            let base_lbl = engine_label(&raw_base_spec);
            let expected_lbl = format!("exe {}", ms.exe_sha);
            // D594/D691/D1727: the verified main exe may carry resource-only flags (e.g. `--tt-bits 22`),
            // `--bz` under Botzone rules (default), and `--classic` only under non-Botzone rules; anything else stays refused.
            let is_bz_rules = rules == Rules::Botzone;
            let extra_ok = main_extra_args_ok(&raw_base_spec, &ms.spec(), is_bz_rules);
            let is_exact_main = base_lbl == expected_lbl && (raw_base_spec.trim() == ms.spec().trim() || extra_ok);
            if !is_exact_main {
                eprintln!(
                    "sprt: REFUSED â€” --baseline '{raw_base_spec}' [{base_lbl}] is NOT the verified `main` champion!\n\
                     \x20     Canonical `main` is commit {} (bundled net {}, [{}]): `{}`\n\
                     \x20     Promotion gates MUST run against `main`: omit `--baseline` or pass `--baseline main`.\n\
                     \x20     For an internal A/B test between two experimental builds, pass `--non-main-ab` explicitly (and NEVER call its result 'vs main').",
                    ms.commit,
                    ms.net,
                    expected_lbl,
                    ms.spec()
                );
                return ExitCode::FAILURE;
            }
        }
        raw_base_spec
    };
    let book_path = flag_str(args, "--book").or_else(|| {
        gate::engine_root()
            .ok()
            .map(|r| gate::default_book(&r).to_string_lossy().replace('\\', "/"))
    });
    let time_ms = flag_u64(args, "--time-ms").or_else(|| flag_u64(args, "--ms"));
    let nodes = flag_u64(args, "--nodes");
    let time_ms = if time_ms.is_none() && nodes.is_none() {
        Some(100)
    } else {
        time_ms
    };
    let cand_time_ms = flag_u64(args, "--cand-time-ms").or(time_ms);
    let base_time_ms = flag_u64(args, "--base-time-ms").or(time_ms);
    let cand_reset_every_move = has_flag(args, "--cand-reset-every-move");
    let base_reset_every_move = has_flag(args, "--base-reset-every-move");
    let elo0 = flag_f64(args, "--elo0").unwrap_or(0.0);
    let elo1 = flag_f64(args, "--elo1").unwrap_or(20.0);
    let max_games = flag_u64(args, "--max-games")
        .or_else(|| flag_u64(args, "--games"))
        .unwrap_or(200) as usize;
    let threads = resolve_threads(args);
    let out_path = flag_str(args, "--out").or_else(|| flag_str(args, "--log"));

    // A gate never runs without a checked book (no silent single start position).
    let Some(book_path) = book_path else {
        eprintln!("sprt: --book <FILE> is required (paired openings, both seats)");
        return ExitCode::FAILURE;
    };
    let book_boards: Vec<Board> = match book::load(&book_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("sprt: {e}");
            return ExitCode::FAILURE;
        }
    };
    let book0 = flag_u64(args, "--book0").unwrap_or(0) as usize;
    let no_shuffle = has_flag(args, "--no-book-shuffle");
    let want_shuffle = !no_shuffle && (book0 == 0 || has_flag(args, "--book-shuffle") || flag_u64(args, "--book-seed").is_some());
    let book_seed: Option<u64> = if want_shuffle {
        Some(flag_u64(args, "--book-seed").unwrap_or_else(book::fresh_seed))
    } else {
        None
    };
    let book_order: Vec<usize> = match book_seed {
        Some(s) => book::shuffled_order(book_boards.len(), s),
        None => (0..book_boards.len()).collect(),
    };
    let seed_note = book_seed.map(|s| format!(" seed={s}")).unwrap_or_default();
    // provenance (D242): a candidate net under test must carry a `.prov` from `ti train export`; a net the baseline also
    // runs (speed / search gates) is not under test and needs none
    let base_nets: Vec<String> = prov::nets_of(&base_spec).iter().map(|n| hash::file_label(n)).collect();
    let mut prov_note = String::new();
    for n in prov::nets_of(&cand_spec) {
        if base_nets.contains(&hash::file_label(&n)) {
            continue;
        }
        match prov::check_net(&n) {
            Ok(s) => prov_note.push_str(&format!(" | prov {s}")),
            Err(e) if has_flag(args, "--allow-unproven-net") => prov_note.push_str(&format!(" | UNPROVEN NET (override): {e}")),
            Err(e) => {
                eprintln!("sprt: candidate net has no verified provenance: {e}\n      (export it with `ti train export`, or pass --allow-unproven-net to gate it anyway, logged as UNPROVEN)");
                return ExitCode::FAILURE;
            }
        }
    }
    // reproducibility guard (engine D416): explicit model files, gate-built candidate exe, every file argument hashed
    let engine_root = gate::engine_root().ok();
    for s in [&cand_spec, &base_spec] {
        if let Err(e) = repro::check_explicit_models(s) {
            eprintln!("sprt: REFUSED: {e}");
            return ExitCode::FAILURE;
        }
    }
    let cand_exe = repro::first_token(&cand_spec).to_string();
    let raw_exe = cand_spec != "self" && !cand_spec.starts_with("tnn:") && !cand_spec.ends_with(".tnn") && !repro::is_gate_built(&cand_exe);
    let mut repro_note = String::new();
    if raw_exe && !non_main_ab {
        if has_flag(args, "--dev-raw-exe") {
            repro_note.push_str(" | DEV_RAW_EXE (NOT reproducible, NOT a result)");
        } else {
            eprintln!(
                "sprt: REFUSED: candidate `{cand_exe}` is a raw build, not a commit.\n\
                 \x20     A gate vs main must be reproducible: commit + push the branch, then run\n\
                 \x20       ti gate --kind eval --test <branch-or-sha> --test-args \"--tstg <model.ttst>\" --nodes 5000\n\
                 \x20     (`ti gate` builds the exact commit in a clean worktree). For a throwaway smoke test pass --dev-raw-exe."
            );
            return ExitCode::FAILURE;
        }
    }
    repro_note.push_str(&format!(" | cand_files{} | base_files{}",
        repro::file_args_label(&cand_spec, engine_root.as_deref()), repro::file_args_label(&base_spec, engine_root.as_deref())));
    let prov_note = format!("{prov_note}{repro_note}");
    let non_main_note = if non_main_ab { " | NON-MAIN-AB (not a promotion gate vs main)" } else { " | VS_MAIN_CHAMPION" };
    let header = format!(
        "# ti sprt | candidate {} [{}] | baseline {} [{} commit={} net={}] | book {} [{}] @{}{seed_note} | rules {} | nodes {:?} cand_ms {:?} base_ms {:?} | elo0 {} elo1 {} | hub {}{prov_note}{non_main_note}",
        cand_spec,
        engine_label(&cand_spec),
        base_spec,
        engine_label(&base_spec),
        main_side.as_ref().filter(|_| !non_main_ab).map(|m| m.commit.as_str()).unwrap_or("custom"),
        main_side.as_ref().filter(|_| !non_main_ab).map(|m| m.net.as_str()).unwrap_or("custom"),
        book_path,
        hash::file_label(&book_path),
        book0,
        ["classic", "libataxx", "botzone"][rules as usize],
        nodes,
        cand_time_ms,
        base_time_ms,
        elo0,
        elo1,
        env!("CARGO_PKG_VERSION"),
    );
    println!("{header}");
    if let Some(p) = &out_path {
        if fs::metadata(p).is_ok() {
            eprintln!("sprt: --out {p} exists -> refusing to append to an old run");
            return ExitCode::FAILURE;
        }
        let _ = fs::write(p, format!("{header}\n"));
    }
    let run_log_name = out_path.clone().unwrap_or_else(|| "(no --out)".to_string());
    repro::log_run(engine_root.as_deref(), "START", &run_log_name, &header);

    let max_pairs = (max_games + 1) / 2;
    println!(
        "=== TitaniumTest SPRT Gate ===\n\
         Candidate : {cand_spec} (time_ms={cand_time_ms:?}, reset_every_move={cand_reset_every_move})\n\
         Baseline  : {base_spec} (time_ms={base_time_ms:?}, reset_every_move={base_reset_every_move})\n\
         Limits    : nodes={nodes:?}, threads={threads}\n\
         SPRT      : elo0={elo0:.1}, elo1={elo1:.1} (alpha=0.05, beta=0.05, bounds [-2.94, +2.94])\n\
         Book      : {} positions (max {max_pairs} pairs = {} games{seed_note})\n",
        book_boards.len(),
        max_pairs * 2
    );

    let next_pair = AtomicUsize::new(0);
    let stop_flag = AtomicBool::new(false);
    let tally = Mutex::new(SprtTally::default());
    let t0 = Instant::now();
    // LAWS A14 (user D1307): `<log dir>/STOP` or C:/gitProjects/STOP_ALL stops the gate safely: no new pair starts, a pair
    // whose second game has not started is dropped, every finished pair stays in the log + games.jsonl, the summary below
    // is still written.
    let run_dir: Option<std::path::PathBuf> = out_path.as_ref().and_then(|p| Path::new(p).parent().map(|d| d.to_path_buf()));
    let stopped_by: Mutex<Option<String>> = Mutex::new(None);
    if let Some(f) = stopctl::requested(run_dir.as_deref()) {
        eprintln!("sprt: stop file {f} exists: remove it to run a gate");
        return ExitCode::FAILURE;
    }

    std::thread::scope(|sc| {
        for tid in 0..threads {
            let cand_spec = &cand_spec;
            let base_spec = &base_spec;
            let book_boards = &book_boards;
            let book_order = &book_order;
            let next_pair = &next_pair;
            let stop_flag = &stop_flag;
            let tally = &tally;
            let out_path = &out_path;
            let run_dir = &run_dir;
            let stopped_by = &stopped_by;
            sc.spawn(move || {
                let mut cand = PlayerSlot::create(cand_spec)
                    .unwrap_or_else(|e| panic!("worker {tid}: candidate init failed: {e}"));
                let mut base = PlayerSlot::create(base_spec)
                    .unwrap_or_else(|e| panic!("worker {tid}: baseline init failed: {e}"));
                let user_stop = || -> bool {
                    if let Some(f) = stopctl::requested(run_dir.as_deref()) {
                        let mut s = stopped_by.lock().unwrap();
                        if s.is_none() {
                            println!("\n>>> STOP requested by {f}: no new pair starts; finished pairs are kept <<<");
                            *s = Some(f);
                        }
                        stop_flag.store(true, Ordering::Relaxed);
                        return true;
                    }
                    false
                };
                loop {
                    if stop_flag.load(Ordering::Relaxed) || user_stop() {
                        break;
                    }
                    let pair_idx = next_pair.fetch_add(1, Ordering::Relaxed);
                    if pair_idx >= max_pairs {
                        break;
                    }
                    let book_idx = book_order[(book0 + pair_idx) % book_order.len()];
                    let board = &book_boards[book_idx];
                    let (mut mv1, mut mv2) = (Vec::new(), Vec::new());
                    let (g1, b1, w1, p1) = play_single_game(
                        board,
                        true,
                        &mut cand,
                        &mut base,
                        cand_time_ms,
                        base_time_ms,
                        nodes,
                        cand_reset_every_move,
                        base_reset_every_move,
                        rules,
                        &mut mv1,
                    )
                    .unwrap_or_else(|e| panic!("worker {tid} pair {pair_idx} game 1 failed: {e}"));
                    if stop_flag.load(Ordering::Relaxed) || user_stop() {
                        break;
                    }
                    let (g2, b2, w2, p2) = play_single_game(
                        board,
                        false,
                        &mut cand,
                        &mut base,
                        cand_time_ms,
                        base_time_ms,
                        nodes,
                        cand_reset_every_move,
                        base_reset_every_move,
                        rules,
                        &mut mv2,
                    )
                    .unwrap_or_else(|e| panic!("worker {tid} pair {pair_idx} game 2 failed: {e}"));

                    let mut guard = tally.lock().unwrap();
                    guard.record_pair(g1, g2);
                    let st = guard.compute(elo0, elo1, 0.05, 0.05);
                    let line = format!(
                        "[Pair {:>3} | {:>3}g | {:>5.1}s] +{:>2} -{:>2} ={:>2} ({:>5.1}%) | Elo {:>+6.1} +- {:>5.1} | LLR {:>+6.2} [{:.2}, {:.2}] | Penta {:?} | LOS {:>5.1}% (g1 {b1}-{w1}/{p1}p, g2 {b2}-{w2}/{p2}p)",
                        st.pairs,
                        st.games,
                        t0.elapsed().as_secs_f64(),
                        guard.wins,
                        guard.losses,
                        guard.draws,
                        st.score_rate * 100.0,
                        st.elo,
                        st.elo_ci95,
                        st.llr,
                        st.lower_bound,
                        st.upper_bound,
                        guard.penta,
                        st.los * 100.0
                    );
                    println!("{line}");
                    if let Some(p) = out_path {
                        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(p) {
                            // per-game lines in the `titanium-cli match` format (training/gate_summary.py reads them)
                            for (g, (pts, bl, wh, plies, mv, seat)) in
                                [(g1, b1, w1, p1, &mv1, "x"), (g2, b2, w2, p2, &mv2, "o")].into_iter().enumerate()
                            {
                                let res = match pts {
                                    2 => "titanium wins",
                                    0 => "opponent wins",
                                    _ => "draw",
                                };
                                let opp = if seat == "x" { "o" } else { "x" };
                                let _ = writeln!(
                                    f,
                                    "-- game {}: book {book_idx} titanium={seat} opp={opp}: {res} {bl}-{wh} ({plies} plies)\n{}",
                                    2 * pair_idx + g + 1,
                                    mv.iter().map(|m| m.mv.as_str()).collect::<Vec<_>>().join(" ")
                                );
                                if let Ok(mut j) = fs::OpenOptions::new().create(true).append(true).open(format!("{p}.games.jsonl")) {
                                    let _ = writeln!(j, "{}", game_json(pair_idx, book_idx, board, seat, pts, bl, wh, mv));
                                }
                            }
                            let _ = writeln!(f, "{line}");
                        }
                    }
                    if st.verdict != SprtVerdict::Continue {
                        println!("\n>>> SPRT TERMINATED: {:?} <<<", st.verdict);
                        stop_flag.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }
    });

    let final_tally = tally.lock().unwrap();
    let st = final_tally.compute(elo0, elo1, 0.05, 0.05);
    let stop_note = stopped_by.lock().unwrap().clone().map(|f| format!(" STOPPED by {f} (finished pairs kept)")).unwrap_or_default();
    if !stop_note.is_empty() {
        let extend_seed = book_seed.map(|s| format!(" --book-seed {s}")).unwrap_or_default();
        println!("\n>>> gate stopped on request:{stop_note}; extend later with --book0 {}{extend_seed} (every book line before it was started) <<<", book0 + next_pair.load(Ordering::Relaxed).min(max_pairs));
    }
    repro::log_run(
        engine_root.as_deref(),
        "DONE",
        &run_log_name,
        &format!(
            "+{} -{} ={} ({} g) Elo {:+.1} +- {:.1} LOS {:.1}% LLR {:+.2} {:?}{stop_note}",
            final_tally.wins, final_tally.losses, final_tally.draws, st.games, st.elo, st.elo_ci95, st.los * 100.0, st.llr, st.verdict
        ),
    );
    println!(
        "\n=== Final SPRT Summary ({:.1}s) ===\n\
         Games : {} (+{} -{} ={}, {:.1}%)\n\
         Penta : LL={} LD={} DD+WL={} WD={} WW={}\n\
         Elo   : {:+.1} +- {:.1} (95% CI), LOS {:.1}%\n\
         LLR   : {:+.2} [{:.2}, {:.2}] -> {:?}\n\
         Split : {:.0}% of pairs split 1-1 by seat{}",
        t0.elapsed().as_secs_f64(),
        st.games,
        final_tally.wins,
        final_tally.losses,
        final_tally.draws,
        st.score_rate * 100.0,
        final_tally.penta[0],
        final_tally.penta[1],
        final_tally.penta[2],
        final_tally.penta[3],
        final_tally.penta[4],
        st.elo,
        st.elo_ci95,
        st.los * 100.0,
        st.llr,
        st.lower_bound,
        st.upper_bound,
        st.verdict,
        100.0 * st.seat_split,
        if st.seat_split > sprt::SEAT_SPLIT_WARN {
            "  WARNING: book lines are seat-decided, rebalance the book"
        } else {
            ""
        }
    );
    println!("{}", final_tally.report_block(elo0, elo1, 0.05, 0.05));
    if let Some(p) = &out_path {
        if let Ok(text) = fs::read_to_string(format!("{p}.games.jsonl")) {
            let gs: Vec<games::Game> = text.lines().filter(|l| !l.trim().is_empty()).filter_map(|l| games::parse_game(l).ok()).collect();
            if let Some(r) = games::insight(&gs) {
                println!("{r}");
                if !args.iter().any(|a| a == "--no-buckets" || a == "--no-by-bucket") {
                    let b = games::insight_nnue_buckets(&gs);
                    if !b.is_empty() {
                        println!("{b}");
                    }
                }
            }
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod thought_tests {
    use super::*;

    #[test]
    fn engine_command_ending_in_tnn_is_not_a_net_path() {
        assert!(engine_label("C:/x/titanium-cli.exe serve --network C:/n/a.tnn").starts_with("exe "));
        assert!(engine_label("C:/n/a.tnn").starts_with("net "));
    }

    #[test]
    fn parses_cp_and_mate_info_lines() {
        let mut t = Thought::default();
        parse_info("info depth 5 score cp 10 nodes 400 time 2 rfh 0 pv b6 a2", &mut t);
        parse_info("info depth 9 seldepth 12 score cp -37 nodes 5000 time 41 rfh 2 mir 1 pv b6 a2 f2", &mut t);
        assert_eq!((t.depth, t.score, t.mate, t.nodes), (Some(9), Some(-37), None, Some(5000)));
        assert_eq!(t.pv, "b6 a2 f2");
        assert_eq!(t.iters.len(), 2);
        assert_eq!((t.iters[1].rfh, t.iters[1].mirage, t.iters[1].pv0.as_str(), t.iters[1].pv1.as_str()), (2, true, "b6", "a2"));
        parse_info("info depth 20 score mate -3 nodes 900 time 42 rfh 0 pv c3", &mut t);
        assert_eq!((t.score, t.mate), (None, Some(-3)));
        assert_eq!(t.iters.len(), 3);
    }

    #[test]
    fn game_json_is_one_valid_line() {
        let mut t = Thought {
            score: Some(12),
            mate: None,
            depth: Some(5),
            nodes: Some(2000),
            ms: 3,
            pv: "b6 \"x\"".into(),
            iters: Vec::new(),
        };
        parse_info("info depth 5 score cp 12 nodes 2000 time 3 rfh 1 pv b6 f6", &mut t);
        t.pv = "b6 \"x\"".into();
        let m = MoveRec { ply: 0, side: 0, mover: "candidate", mv: "b6".into(), thought: t };
        let j = game_json(0, 7, &Board::start(), "x", 2, 30, 19, &[m]);
        assert!(!j.contains('\n'));
        assert!(j.contains("\"book\":7") && j.contains("\"score\":12") && j.contains("\"mate\":null") && j.contains("\\\"x\\\""));
        assert!(j.contains("\"it\":\"5:12:2000:3:1:b6 f6\""));
    }

    #[test]
    fn main_extra_args_allows_bz_only_under_botzone_rules() {
        let base = "C:/gitProjects/_gate/exes/titanium-bfec1623.exe serve";
        assert!(main_extra_args_ok(&format!("{base} --tt-bits 22"), base, false));
        assert!(!main_extra_args_ok(&format!("{base} --bz --tt-bits 22"), base, false));
        assert!(main_extra_args_ok(&format!("{base} --bz --tt-bits 22"), base, true));
        assert!(main_extra_args_ok(&format!("{base} --tt-bits 22 --bz"), base, true));
        assert!(!main_extra_args_ok(&format!("{base} --bz --no-fut-sn"), base, true));
        assert!(main_extra_args_ok(&format!("{base} --classic --tt-bits 22"), base, false));
        assert!(!main_extra_args_ok(&format!("{base} --classic --tt-bits 22"), base, true));
    }

    #[test]
    fn parse_rules_defaults_to_botzone() {
        assert_eq!(parse_rules(None), Ok(Rules::Botzone));
        assert_eq!(parse_rules(Some("botzone")), Ok(Rules::Botzone));
        assert_eq!(parse_rules(Some("classic")), Ok(Rules::Classic));
        assert_eq!(parse_rules(Some("libataxx")), Ok(Rules::Libataxx));
        assert!(parse_rules(Some("bogus")).is_err());
    }
}

/// Board-rules variant (was magic 0/1/2; D2109).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Rules {
    Classic = 0,
    Libataxx = 1,
    Botzone = 2,
}

fn parse_rules(raw: Option<&str>) -> Result<Rules, String> {
    match raw {
        None | Some("botzone") => Ok(Rules::Botzone),
        Some("classic") => Ok(Rules::Classic),
        Some("libataxx") => Ok(Rules::Libataxx),
        Some(r) => Err(format!("--rules botzone|classic|libataxx, got {r}")),
    }
}

fn main_extra_args_ok(raw_base_spec: &str, canonical_main_spec: &str, is_bz_rules: bool) -> bool {
    let Some(rest) = raw_base_spec.trim().strip_prefix(canonical_main_spec.trim()) else {
        return false;
    };
    let t: Vec<&str> = rest.split_whitespace().collect();
    let mut i = 0;
    while i < t.len() {
        if t[i] == "--tt-bits" && i + 1 < t.len() && t[i + 1].parse::<u32>().is_ok() {
            i += 2;
        } else if is_bz_rules && t[i] == "--bz" {
            i += 1;
        } else if !is_bz_rules && t[i] == "--classic" {
            i += 1;
        } else {
            return false;
        }
    }
    true
}

/// UAI mate distance in MOVES for a mate score (`MATE - plies` = side to move wins in `plies`), None otherwise.
/// Positive = side to move mates, negative = gets mated (UAI `score mate N`). Constants match crates/titanium/src/search.rs.
pub fn mate_in_moves(score: i32) -> Option<i32> {
    const MATE: i32 = titanium::search::MATE;
    if score.abs() < MATE - 2000 {
        return None;
    }
    let plies = MATE - score.abs();
    let moves = (plies + 1) / 2;
    Some(if score > 0 { moves.max(1) } else { -moves.max(1) })
}


