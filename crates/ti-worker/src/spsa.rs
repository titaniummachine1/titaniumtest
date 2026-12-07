//! `ti spsa`: SPSA tuning of the engine's run-time tunables (D284/D286/D289: the tuner lives in the hub, never in a script).
//!
//! Each iteration k perturbs the whole parameter vector at once: delta_i = +-1, theta+ = theta + c_k delta, theta- = theta - c_k delta
//! (rounded, clamped). The two settings play a paired, seat-balanced, book-driven match through the hub's own SPSA-free gate
//! runner (`ti sprt`, run as a child process, so the game rules, UAI driver and pairing are exactly the gate's). The match score s
//! gives R = 2s - 1 in [-1, 1] and the update is theta_i += a_k R delta_i, the standard fishtest rule.
//!
//! The engine must be the tunable build (exp/tune): `<exe> tune-list` prints "name default" for every knob and `--tune a=1,b=2`
//! sets them. Nodes per move alternate through `--nodes 5000,50000` (LAWS D20, user D1635: >= 5000 nodes).
//!
//!   ti spsa --exe titanium-cli.exe --net nnue_main.tnn --book book2400_eq.txt --knobs knobs.txt --out run.log \
//!           (--nodes 5000,50000 | --time-ms 10) --pairs 50 --iters 200 --threads 7 [--book-shuffle] [--seed 1] [--resume]
//!           [--warm-nodes 500 --warm-time-ms 5 --warm-iters 2]   (<= 100 warm games when < 5000 nodes / < 5 ms, LAWS D20)
//!
//! D1326 (user): `--fitness stage` moves each knob `name@b` (b = NNUE empties bucket 0..15, `titanium-cli tune-list`) by its
//! own bucket's paired value lost per move (the `ti insight --by-bucket` number, plus vs minus, scaled by --stage-scale cp
//! through tanh) blended with the match R (--stage-weight, default 0.5); games are kept in <out dir>/spsa_games/.
//! Approximation: a knob of bucket b also acts inside searches from roots of later buckets (fewer empties deeper in the
//! tree), so its credit is not exclusively its own bucket's. `--engine-args "..."` / `--rules botzone` go to both sides /
//! the sprt child. Nodes per move >= 5000 (LAWS D20, user D1635).
//!
//! knobs.txt: one knob per line, `name lo hi c [a]` (c = perturbation size in knob units, a = step size, default c). `#` comments.
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, ExitCode};

struct Knob {
    name: String,
    lo: f64,
    hi: f64,
    c: f64,
    a: f64,
}

use ti_common::flags::flag;

fn rng_next(s: &mut u64) -> u64 {
    // xorshift64*
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    s.wrapping_mul(0x2545F4914F6CDD1D)
}

fn load_knobs(path: &str) -> Result<Vec<Knob>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut v = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 4 {
            return Err(format!("{path}:{}: expected `name lo hi c [a]`", ln + 1));
        }
        let num = |i: usize| f[i].parse::<f64>().map_err(|_| format!("{path}:{}: bad number '{}'", ln + 1, f[i]));
        let c = num(3)?;
        let a = if f.len() > 4 { num(4)? } else { c };
        v.push(Knob { name: f[0].to_string(), lo: num(1)?, hi: num(2)?, c, a });
    }
    if v.is_empty() {
        return Err(format!("{path}: no knobs"));
    }
    Ok(v)
}

/// "name default" lines printed by `<exe> tune-list`.
fn engine_defaults(exe: &str) -> Result<HashMap<String, f64>, String> {
    let o = Command::new(exe).arg("tune-list").output().map_err(|e| format!("{exe} tune-list: {e}"))?;
    if !o.status.success() {
        return Err(format!("{exe} tune-list failed (not the exp/tune build?)"));
    }
    let mut m = HashMap::new();
    for l in String::from_utf8_lossy(&o.stdout).lines() {
        let mut it = l.split_whitespace();
        if let (Some(n), Some(d)) = (it.next(), it.next().and_then(|d| d.parse::<f64>().ok())) {
            m.insert(n.to_string(), d);
        }
    }
    Ok(m)
}

fn tune_arg(knobs: &[Knob], theta: &[f64]) -> String {
    knobs.iter().zip(theta).map(|(k, t)| format!("{}={}", k.name, t.round() as i64)).collect::<Vec<_>>().join(",")
}

fn tune_arg_float(knobs: &[Knob], theta: &[f64]) -> String {
    knobs.iter().zip(theta).map(|(k, t)| format!("{}={:.4}", k.name, t)).collect::<Vec<_>>().join(",")
}

/// (wins, losses, draws) of the candidate from the last `[Pair ...] +w -l =d (` line of the sprt output.
fn parse_wld(out: &str) -> Option<(u32, u32, u32)> {
    let line = out.lines().rev().find(|l| l.starts_with("[Pair"))?;
    let rest = line.split("s] ").nth(1)?;
    let head: String = rest.split(" (").next()?.chars().filter(|c| !c.is_whitespace()).collect();
    let head = head.strip_prefix('+')?;
    let (w, rest) = head.split_once('-')?;
    let (l, d) = rest.split_once('=')?;
    Some((w.parse().ok()?, l.parse().ok()?, d.parse().ok()?))
}

fn last_theta(out_path: &str, knobs: &[Knob]) -> Option<(usize, Vec<f64>)> {
    let text = fs::read_to_string(out_path).ok()?;
    let line = text.lines().rev().find(|l| l.contains("theta_next="))?;
    let k: usize = line.split_whitespace().find_map(|t| t.strip_prefix("k="))?.parse().ok()?;
    let tn = line.split("theta_next=").nth(1)?;
    let mut th = vec![f64::NAN; knobs.len()];
    for kv in tn.split(',') {
        let (n, v) = kv.split_once('=')?;
        if let Some(i) = knobs.iter().position(|kn| kn.name == n.trim()) {
            th[i] = v.trim().parse().ok()?;
        }
    }
    if th.iter().any(|t| t.is_nan()) {
        return None;
    }
    Some((k + 1, th))
}

pub fn run_spsa(args: &[String]) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("spsa: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let need = |n: &str| flag(args, n).ok_or_else(|| format!("{n} is required"));
    let exe = need("--exe")?;
    let net = need("--net")?;
    let book = need("--book")?;
    let knob_file = need("--knobs")?;
    let out_path = need("--out")?;
    let time_ms_flag = flag(args, "--time-ms");
    let nodes_flag = flag(args, "--nodes");
    let warm_nodes_flag = flag(args, "--warm-nodes");
    let warm_time_flag = flag(args, "--warm-time-ms");
    if time_ms_flag.is_some() && (nodes_flag.is_some() || warm_nodes_flag.is_some()) {
        return Err("cannot combine --time-ms with --nodes or --warm-nodes".into());
    }
    if warm_time_flag.is_some() && time_ms_flag.is_none() {
        return Err("--warm-time-ms requires --time-ms".into());
    }
    let use_time = time_ms_flag.is_some();
    let parse_csv = |s: &str, name: &str| -> Result<Vec<u64>, String> {
        let v: Vec<u64> = s
            .split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse::<u64>().map_err(|_| format!("bad {name} entry '{x}'")))
            .collect::<Result<_, _>>()?;
        if v.is_empty() {
            return Err(format!("{name} requires at least one entry"));
        }
        Ok(v)
    };
    let limits: Vec<u64> = if let Some(ref ts) = time_ms_flag {
        parse_csv(ts, "--time-ms")?
    } else {
        parse_csv(nodes_flag.as_deref().unwrap_or("5000,50000"), "--nodes")?
    };
    let warm_limit: Option<u64> = if use_time {
        warm_time_flag.map(|x| x.parse::<u64>().map_err(|_| format!("bad --warm-time-ms '{x}'"))).transpose()?
    } else {
        warm_nodes_flag.map(|x| x.parse::<u64>().map_err(|_| format!("bad --warm-nodes '{x}'"))).transpose()?
    };
    let pairs: usize = flag(args, "--pairs").and_then(|x| x.parse().ok()).unwrap_or(50);
    let iters: usize = flag(args, "--iters").and_then(|x| x.parse().ok()).unwrap_or(200);
    let warm_iters: usize = if warm_limit.is_some() {
        flag(args, "--warm-iters").and_then(|x| x.parse().ok()).unwrap_or(100)
    } else {
        0
    };
    // D20 (user 2026-12-07): initial warm-up >= 500 nodes/move (>= 1 ms in time mode) strictly <= 100 games,
    // then >= 5000 nodes/move (>= 5 ms in time mode) so SPSA cannot overfit its search parameters.
    let (main_floor, warm_floor, unit) = if use_time { (5u64, 1u64, " ms") } else { (5000u64, 500u64, "") };
    let main_flag_name = if use_time { "--time-ms" } else { "--nodes" };
    let warm_flag_name = if use_time { "--warm-time-ms" } else { "--warm-nodes" };
    if limits.iter().any(|&v| v < main_floor) {
        return Err(format!("{main_flag_name} entries (after 100 games) must be >= {main_floor}{unit} (LAWS D20)"));
    }
    if let Some(wl) = warm_limit {
        if wl < warm_floor {
            return Err(format!("{warm_flag_name} must be >= {warm_floor}{unit} (LAWS D20)"));
        }
        let warm_games = warm_iters.saturating_mul(pairs).saturating_mul(2);
        if wl < main_floor && warm_games > 100 {
            return Err(format!(
                "{warm_flag_name} {wl}{unit} (< {main_floor}{unit}) exceeds the 100-game warm-up cap ({warm_iters}x{} = {warm_games} games > 100; LAWS D20)",
                pairs * 2
            ));
        }
    }
    // --fitness score (default, unchanged) = match score R for every knob; --fitness stage (D1326) = each knob `name@b` is
    // moved by its own NNUE bucket's paired value-lost difference (ti insight --by-bucket, plus vs minus) blended with R.
    let fitness = flag(args, "--fitness").unwrap_or_else(|| "score".to_string());
    if fitness != "score" && fitness != "stage" {
        return Err("--fitness must be score or stage".into());
    }
    let stage_scale: f64 = flag(args, "--stage-scale").and_then(|x| x.parse().ok()).unwrap_or(5.0);
    let stage_w: f64 = flag(args, "--stage-weight").and_then(|x| x.parse().ok()).unwrap_or(0.5);
    if !(stage_scale > 0.0) || !(0.0..=1.0).contains(&stage_w) {
        return Err("--stage-scale must be > 0 and --stage-weight in 0..1".into());
    }
    let threads: usize = flag(args, "--threads").and_then(|x| x.parse().ok()).unwrap_or(4);
    let book0: usize = flag(args, "--book0").and_then(|x| x.parse().ok()).unwrap_or(60000);
    let mut seed: u64 = flag(args, "--seed").and_then(|x| x.parse().ok()).unwrap_or(1) | 1;
    let resume = args.iter().any(|a| a == "--resume");

    // D1326: extra engine arguments for both sides (e.g. "--bz --tt-bits 22 --policy FILE": a custom --network turns the
    // bundled policy off unless --policy is given, D817) and the game rules of the sprt child (--rules botzone).
    let engine_args = flag(args, "--engine-args");
    let rules = flag(args, "--rules");
    let knobs = load_knobs(&knob_file)?;
    let knob_bucket: Vec<Option<usize>> = knobs.iter().map(|k| k.name.split_once('@').and_then(|(_, b)| b.parse().ok())).collect();
    if fitness == "stage" {
        if let Some(k) = knobs.iter().zip(&knob_bucket).find(|(_, b)| b.map_or(true, |b| b >= 16)) {
            return Err(format!("--fitness stage: knob '{}' has no bucket (write name@0..15)", k.0.name));
        }
    }
    let mut init_overrides: HashMap<String, f64> = HashMap::new();
    if let Some(spec) = flag(args, "--init") {
        for kv in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (n, v) = kv.split_once('=').ok_or_else(|| format!("--init: expected name=val, got '{kv}'"))?;
            let val: f64 = v.trim().parse().map_err(|_| format!("--init: bad value '{v}'"))?;
            init_overrides.insert(n.trim().to_string(), val);
        }
    }
    if let Some(p) = flag(args, "--init-file") {
        let txt = fs::read_to_string(&p).map_err(|e| format!("--init-file {p}: {e}"))?;
        for line in txt.lines() {
            let clean = line.split('#').next().unwrap_or("").trim();
            if clean.is_empty() {
                continue;
            }
            for kv in clean.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((n, v)) = kv.split_once('=') {
                    let val: f64 = v.trim().parse().map_err(|_| format!("--init-file {p}: bad value '{v}'"))?;
                    init_overrides.insert(n.trim().to_string(), val);
                } else {
                    let mut it = kv.split_whitespace();
                    if let (Some(n), Some(v)) = (it.next(), it.next()) {
                        let val: f64 = v.parse().map_err(|_| format!("--init-file {p}: bad value '{v}'"))?;
                        init_overrides.insert(n.to_string(), val);
                    }
                }
            }
        }
    }
    let book_shuffle = args.iter().any(|a| a == "--book-shuffle");
    let defaults = engine_defaults(&exe)?;
    let mut theta: Vec<f64> = Vec::new();
    for k in &knobs {
        match init_overrides
            .get(&k.name)
            .copied()
            .or_else(|| defaults.get(&k.name).copied())
            .or_else(|| defaults.get(&format!("{}@0", k.name)).copied())
        {
            Some(d) => theta.push(d.clamp(k.lo, k.hi)),
            None => return Err(format!("knob '{}' is not in `{exe} tune-list`", k.name)),
        }
    }
    let init_theta = theta.clone();
    let mut k0 = 0usize;
    if resume {
        if let Some((k, th)) = last_theta(&out_path, &knobs) {
            k0 = k;
            theta = th;
            println!("[spsa] resume at iteration {k0}");
        }
    } else if Path::new(&out_path).exists() {
        return Err(format!("{out_path} exists: pass --resume or choose a new --out"));
    }
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let a_big = 0.1 * iters as f64;
    let mut log = fs::OpenOptions::new().create(true).append(true).open(&out_path).map_err(|e| e.to_string())?;
    if k0 == 0 {
        let _ = writeln!(
            log,
            "# ti spsa | exe {exe} | net {net} | book {book} | knobs {knob_file} ({}) | {} {:?} | warm {:?} x {warm_iters} | pairs {pairs} | iters {iters} | seed {seed} | fitness {fitness}{} | defaults {}",
            knobs.len(),
            if use_time { "time_ms" } else { "nodes" },
            limits,
            warm_limit,
            if fitness == "stage" { format!(" (scale {stage_scale} cp/move, weight {stage_w})") } else { String::new() },
            tune_arg(&knobs, &theta)
        );
    }
    for _ in 0..k0 {
        rng_next(&mut seed);
    }
    // LAWS A14 (user D1307): STOP in the --out folder or C:/gitProjects/STOP_ALL stops the tuner: checked before every
    // iteration, and the sprt child sees the same files (TI_STOP_DIR) and ends its match early; a cut-short iteration is
    // discarded (not logged, theta unchanged), so the same command + --resume replays it.
    let run_dir = Path::new(&out_path).parent().map(|p| if p.as_os_str().is_empty() { std::path::PathBuf::from(".") } else { p.to_path_buf() }).unwrap_or_else(|| ".".into());
    let tel_path = format!("{out_path}.telemetry.tsv");
    if k0 == 0 || !Path::new(&tel_path).exists() {
        let _ = fs::write(
            &tel_path,
            "iter\tbudget\tw\tl\td\tscore\tR\tmir_plus\tmir_minus\trfh_plus\trfh_minus\tbmc_plus\tbmc_minus\tswg_plus\tswg_minus\tvl_plus\tvl_minus\tblnd_plus\tblnd_minus\trefut_plus\trefut_minus\td6_plus\td6_minus\td8_plus\td8_minus\tebf6_plus\tebf6_minus\tebf8_plus\tebf8_minus\tknps_plus\tknps_minus\n",
        );
    }
    for k in k0..iters {
        if let Some(f) = crate::stopctl::requested(Some(&run_dir)) {
            println!("[spsa] STOPPED by {f} before iteration {k}: {out_path} holds every finished iteration; the same command + --resume continues");
            return Ok(());
        }
        let ck: Vec<f64> = knobs.iter().map(|kn| (kn.c / ((k + 1) as f64).powf(0.101)).max(1.0)).collect();
        let ak: Vec<f64> = knobs.iter().map(|kn| kn.a / ((k + 1) as f64 + a_big).powf(0.602)).collect();
        let delta: Vec<f64> = knobs.iter().map(|_| if rng_next(&mut seed) & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let clamp = |i: usize, v: f64| v.clamp(knobs[i].lo, knobs[i].hi).round();
        let plus: Vec<f64> = (0..knobs.len()).map(|i| clamp(i, theta[i] + ck[i] * delta[i])).collect();
        let minus: Vec<f64> = (0..knobs.len()).map(|i| clamp(i, theta[i] - ck[i] * delta[i])).collect();
        let budget = match warm_limit {
            Some(w) if k < warm_iters => w,
            _ => limits[(k - warm_iters.min(k)) % limits.len()],
        };
        let (limit_flag, budget_col, limit_label) = if use_time {
            ("--time-ms", format!("{budget}ms"), format!("time_ms={budget}"))
        } else {
            ("--nodes", budget.to_string(), format!("nodes={budget}"))
        };
        let cmd = |th: &[f64]| format!("{exe} serve --tune {} --network {net}{}", tune_arg(&knobs, th), engine_args.as_ref().map(|a| format!(" {a}")).unwrap_or_default());
        let games_out = run_dir.join("spsa_games").join(format!("k{k}.log"));
        let _ = fs::create_dir_all(run_dir.join("spsa_games"));
        let _ = fs::remove_file(&games_out);
        let _ = fs::remove_file(format!("{}.games.jsonl", games_out.display()));
        let mut sprt = Command::new(&me);
        sprt.args(["sprt", "--candidate", &cmd(&plus), "--baseline", &cmd(&minus), "--out", &games_out.display().to_string()]);
        if let Some(r) = &rules {
            sprt.args(["--rules", r]);
        }
        if book_shuffle {
            let iter_seed = crate::dag::splitmix(seed ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).max(1);
            sprt.args(["--book-shuffle", "--book-seed", &iter_seed.to_string()]);
        } else {
            sprt.args(["--book0", &(book0 + k * pairs).to_string()]);
        }
        let o = sprt
            .args(["--book", &book, limit_flag, &budget.to_string()])
            .args(["--max-games", &(pairs * 2).to_string(), "--threads", &threads.to_string()])
            .args(["--elo0", "-1000", "--elo1", "1000", "--non-main-ab"])
            .env("TI_STOP_DIR", &run_dir)
            .output()
            .map_err(|e| format!("sprt child: {e}"))?;
        if let Some(f) = crate::stopctl::requested(Some(&run_dir)) {
            println!("[spsa] STOPPED by {f} during iteration {k}: that iteration is discarded (not logged); the same command + --resume replays it");
            return Ok(());
        }
        let text = String::from_utf8_lossy(&o.stdout).to_string();
        let (w, l, d) = parse_wld(&text).ok_or_else(|| {
            format!("iteration {k}: no result line from the sprt child (exit {:?}); stderr: {}", o.status.code(), String::from_utf8_lossy(&o.stderr).lines().last().unwrap_or(""))
        })?;
        let games = (w + l + d).max(1) as f64;
        let score = (w as f64 + 0.5 * d as f64) / games;
        let r = 2.0 * score - 1.0;
        let mut rk = vec![if fitness == "stage" { 0.0 } else { r }; knobs.len()];
        let mut stage_txt = String::new();
        let jl = format!("{}.games.jsonl", games_out.display());
        let jl_text = fs::read_to_string(&jl).map_err(|e| format!("iteration {k}: {jl}: {e}"))?;
        let parsed_games: Vec<crate::games::Game> = jl_text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(crate::games::parse_game)
            .collect::<Result<_, _>>()
            .map_err(|e| format!("iteration {k}: {jl}: {e}"))?;
        let tel = crate::games::summarize_spsa_games(&parsed_games);
        if fitness == "stage" {
            let per = crate::games::bucket_value_lost_diffs(&parsed_games);
            let mut rb = [None; 16];
            for b in 0..16 {
                if !per[b].0.is_empty() {
                    let (m, _) = crate::games::mean_z_pub(&per[b].0);
                    rb[b] = Some(m);
                    stage_txt += &format!(" b{b}={m:+.2}/{}", per[b].0.len());
                }
            }
            for i in 0..knobs.len() {
                if let Some(m) = knob_bucket[i].and_then(|b| rb[b]) {
                    rk[i] = (1.0 - stage_w) * r + stage_w * (m / stage_scale).tanh();
                }
            }
        }
        for i in 0..knobs.len() {
            theta[i] = (theta[i] + ak[i] * rk[i] * delta[i]).clamp(knobs[i].lo, knobs[i].hi);
        }
        let drift_txt = knobs
            .iter()
            .enumerate()
            .filter_map(|(i, kn)| {
                let dlt = theta[i] - init_theta[i];
                if dlt.abs() >= 0.5 { Some(format!("{}={:+.1}", kn.name, dlt)) } else { None }
            })
            .take(12)
            .collect::<Vec<_>>()
            .join(",");
        let tel_line = format!(
            "tree[mir={}/{} rfh={:.2}/{:.2} bmc={:.2}/{:.2} swg={:.0}/{:.0} ttfm={:.1}/{:.1} vl={:.1}/{:.1} blnd={:.1}%/{:.1}% refut={}/{} d6={:.0}/{:.0} d8={:.0}/{:.0} ebf6={:.2}/{:.2} ebf8={:.2}/{:.2} knps={}/{}]",
            tel.mir_c, tel.mir_b, tel.rfh_c, tel.rfh_b, tel.bmc_c, tel.bmc_b, tel.swg_c, tel.swg_b,
            tel.ttfm_d_c, tel.ttfm_d_b,
            tel.vl_c, tel.vl_b, tel.blnd_pct_c, tel.blnd_pct_b, tel.refut_c, tel.refut_b,
            tel.d6_c, tel.d6_b, tel.d8_c, tel.d8_b, tel.ebf6_c, tel.ebf6_b, tel.ebf8_c, tel.ebf8_b,
            tel.knps_c, tel.knps_b
        );
        if let Ok(mut tf) = fs::OpenOptions::new().create(true).append(true).open(&tel_path) {
            let _ = writeln!(
                tf,
                "{k}\t{budget_col}\t{w}\t{l}\t{d}\t{score:.4}\t{r:+.3}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.1}\t{:.1}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}",
                tel.mir_c, tel.mir_b, tel.rfh_c, tel.rfh_b, tel.bmc_c, tel.bmc_b, tel.swg_c, tel.swg_b,
                tel.vl_c, tel.vl_b, tel.blnd_pct_c, tel.blnd_pct_b, tel.refut_c, tel.refut_b,
                tel.d6_c, tel.d6_b, tel.d8_c, tel.d8_b, tel.ebf6_c, tel.ebf6_b, tel.ebf8_c, tel.ebf8_b,
                tel.knps_c, tel.knps_b
            );
        }
        let line = format!(
            "k={k} {limit_label} w={w} l={l} d={d} score={score:.4} R={r:+.3}{} {tel_line} drift=[{drift_txt}] plus={} theta_next={}",
            if fitness == "stage" { format!(" stage_vl_diff(plus-better,cp/move/pairs):{stage_txt}") } else { String::new() },
            tune_arg(&knobs, &plus),
            tune_arg_float(&knobs, &theta)
        );
        println!("{line}");
        let _ = writeln!(log, "{line}");
    }
    println!("[spsa] done: {} | float: {}", tune_arg(&knobs, &theta), tune_arg_float(&knobs, &theta));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pair_line() {
        let out = "x\n[Pair  50 | 100g |  61.3s] + 52 - 41 =  7 ( 55.5%) | Elo +38.1 +- 50.0 | LLR\n";
        assert_eq!(parse_wld(out), Some((52, 41, 7)));
    }

    #[test]
    fn tune_arg_rounds() {
        let k = vec![Knob { name: "a".into(), lo: 0.0, hi: 9.0, c: 1.0, a: 1.0 }, Knob { name: "b".into(), lo: 0.0, hi: 9.0, c: 1.0, a: 1.0 }];
        assert_eq!(tune_arg(&k, &[1.4, 2.6]), "a=1,b=3");
    }

    #[test]
    fn float_theta_roundtrips_for_resume() {
        let k = vec![
            Knob { name: "fut_min@4".into(), lo: 1.0, hi: 6.0, c: 1.0, a: 5.0 },
            Knob { name: "fut_div@4".into(), lo: 20.0, hi: 150.0, c: 4.0, a: 20.0 },
        ];
        let tmp = std::env::temp_dir().join("ti_spsa_float_resume_test.log");
        let _ = fs::remove_file(&tmp);
        let formatted = tune_arg_float(&k, &[1.25, 57.375]);
        assert_eq!(formatted, "fut_min@4=1.2500,fut_div@4=57.3750");
        fs::write(&tmp, format!("k=3 nodes=5000 theta_next={formatted}\n")).unwrap();
        let (k_next, th) = last_theta(tmp.to_str().unwrap(), &k).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(k_next, 4);
        assert!((th[0] - 1.25).abs() < 1e-6);
        assert!((th[1] - 57.375).abs() < 1e-6);
    }

    #[test]
    fn enforces_500_warmup_100g_and_5000_main_floor() {
        let base: Vec<String> = [
            "--exe", "a", "--net", "b", "--book", "c", "--knobs", "d", "--out", "e",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();

        let mut args1 = base.clone();
        args1.extend(["--nodes".into(), "4999".into()]);
        let err1 = run(&args1).unwrap_err();
        assert!(err1.contains("5000"), "expected 5000 floor error, got: {err1}");

        let mut args2 = base.clone();
        args2.extend(["--nodes".into(), "5000".into(), "--warm-nodes".into(), "499".into(), "--warm-iters".into(), "1".into(), "--pairs".into(), "50".into()]);
        let err2 = run(&args2).unwrap_err();
        assert!(err2.contains("500"), "expected 500 warm floor error, got: {err2}");

        let mut args3 = base.clone();
        args3.extend(["--nodes".into(), "5000".into(), "--warm-nodes".into(), "500".into(), "--warm-iters".into(), "3".into(), "--pairs".into(), "25".into()]);
        let err3 = run(&args3).unwrap_err();
        assert!(err3.contains("100-game warm-up cap"), "expected 100-game cap error, got: {err3}");

        // Valid schedule passes node validation (stops later at missing --knobs file):
        let mut args4 = base.clone();
        args4.extend(["--nodes".into(), "5000".into(), "--warm-nodes".into(), "500".into(), "--warm-iters".into(), "2".into(), "--pairs".into(), "25".into()]);
        let err4 = run(&args4).unwrap_err();
        assert!(!err4.contains("500") && !err4.contains("warm-up cap"), "valid schedule unexpectedly rejected: {err4}");

        // Time-mode validation: >= 5 ms main, >= 1 ms warm <= 100g, no mixing with --nodes
        let mut args5 = base.clone();
        args5.extend(["--time-ms".into(), "4".into()]);
        assert!(run(&args5).unwrap_err().contains("5 ms"));

        let mut args6 = base.clone();
        args6.extend(["--time-ms".into(), "10".into(), "--warm-time-ms".into(), "2".into(), "--warm-iters".into(), "3".into(), "--pairs".into(), "25".into()]);
        assert!(run(&args6).unwrap_err().contains("100-game warm-up cap"));

        let mut args7 = base.clone();
        args7.extend(["--time-ms".into(), "10".into(), "--nodes".into(), "5000".into()]);
        assert!(run(&args7).unwrap_err().contains("cannot combine"));

        let mut args8 = base;
        args8.extend(["--time-ms".into(), "10".into(), "--warm-time-ms".into(), "5".into(), "--warm-iters".into(), "2".into(), "--pairs".into(), "25".into()]);
        let err8 = run(&args8).unwrap_err();
        assert!(!err8.contains("5 ms") && !err8.contains("warm-up cap") && !err8.contains("cannot combine"), "valid time schedule rejected: {err8}");
    }
}
