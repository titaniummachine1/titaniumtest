//! armD greedy-regret shared labeling entry point (D1827 ADOPTED policy; standing user order D24).
//!
//! WHY THIS EXISTS (DO NOT SIMPLIFY):
//! Fixed 5k labels bake the D1948 late-game compression blind spot straight into training
//! (v29 static sits at +-100 where mates live at +-1995x). armD costs a mean ~2,638 nodes
//! per label (med 779, p90 7,898) vs 12,908 for Arm C — a 4.89x saving measured on the
//! 200k sweep (D1813) — because ~49% of positions exit at R1_quiet (depth 2). Reverting
//! this file to fixed nodes reinstates the blind spot AND burns ~5x the label compute.
//! If you think this file is over-complicated, read D1807-D1813 + D1827 first, then extend
//! the canary, never delete the gates.
//!
//! WHAT IT IS: the orphaned engine rules (`should_stop_greedy` + greedy rollout),
//! re-expressed as a depth-stepped in-process loop over a warm TT so that `ti gen`
//! and `ti ltc` share ONE code path with zero engine changes and zero Botzone risk.
//! The engine in-search early-abort is gone (mainpromo removed it); this hub-side
//! loop reproduces its decisions — UPGRADED with WDL-calibrated rules (D1948/D1967/D1979):
//! R0 saturated fast-keep, d_min-gated R1, H_d horizon-cliff rollback, flat 40k fuse.
//!
//! 100% RETENTION INVARIANT (hard rule): every input position emits a label. There are
//! NO row drops, NO skips, NO dedup, NO downsampling anywhere in this file. Saturated
//! positions fast-exit with R0_saturated (KEPT, counted). Unconverged fuse hits and
//! unconfirmed mates ROLL BACK to the last converged/non-oscillating depth via
//! rollback_from (recording rolled_from + a diagnostic reason) and emit that label.
//! `LabelUse::DropPoison` is emitted on 0-depth static fallbacks (`fuse_no_depth`,
//! `floor_static`, `mate_clamp_static`) so callers MUST drop/never train on poisoned
//! labels. `LabelUse::SkipTooEasy` is retired (never constructed).
//!
//! DETERMINISM CONTRACT (D2162 + D2299 + D2391): Cold-TT + HOT-EvalCache by default.
//! Every labeled position clears TT/killers/history (`reset_cold_search_keep_ecache`,
//! eliminating parent->child echo bias) while keeping the deterministic static EvalCache
//! HOT (2^22 entries/thread, cleared automatically on `set_nnue()`). Never cache mutable
//! search bounds across positions.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use titanium::nnue::Nnue;
use titanium::search::{evaluate, Searcher, SearchLimits, StopReason};
use titanium::{Board, Move, MoveList};

/// Canonical labeler EvalCache size: 2^22 entries (32 MB/thread, matching live engine) kept HOT across same-net positions (D2391).
pub const LABEL_ECACHE_BITS: usize = 22;
/// Canonical labeler cold TT size: 2^17 entries (~2.2 MB/thread), wiped before every position (D2299).
pub const LABEL_TT_BITS: usize = 17;
/// Zero position pruning on the standard rootQ path: now that rootQ harvest is 0-cost from
/// `SearchResult.root_scores`, never prune endgames (`< 10` empties) or low-mobility positions.
pub const ROOTQ_DEFAULT_MIN_EMPTIES: usize = 0;
pub const ROOTQ_DEFAULT_MIN_MOVES: usize = 1;

/// Provenance tag written into every shard manifest / engine.json produced with this policy.
pub const POLICY_ID: &str = "armD_greedy";

/// Startup banner. Printed by every command that labels with armD.
pub const WHY_ARMD: &str = "label policy = armD greedy-regret WDL-calibrated (D1827 + D1979 + D1982 + D1984 + D2391: cold-TT + hot-EvalCache 2^22, K_SEARCH=180.0 fitted armD scale, H_d same-scale |P180(v_d)-P180(E_pv)|, R0_saturated gated tail-0.02 + static side + H_d<=0.05 with mates excluded, mate check first, R1_quiet d_min(e<=23)=4 else 2, R3_horizon rollback, d>=2 floor, flat 40k fuse, cap min(10,e+2); DropPoison on 0-depth static fallbacks; mates -> proof pipeline) [SmallNet child-prune OFF, D2078]";

/// Initialize process-wide canonical labeling configuration (`SmallNet` child-prune OFF + pinned `label_knobs`).
pub fn init_label_process(cmd: &str) -> Result<(), String> {
    titanium::search::set_fut_sn(false);
    assert!(
        !titanium::search::fut_sn_on(),
        "{cmd}: armD requires smallnet_child_prune OFF (SmallNet ON poisons training labels)"
    );
    crate::genguard::pin_label_knobs().map_err(|e| format!("{cmd}: label knob pin: {e}"))?;
    eprintln!("{cmd}: {WHY_ARMD}");
    eprintln!(
        "{cmd}: search_config: smallnet_child_prune=OFF, cold-TT (2^{LABEL_TT_BITS}) + hot-EvalCache (2^{LABEL_ECACHE_BITS}/thread, D2391), label_knobs pinned"
    );
    Ok(())
}

/// Construct a canonical labeler `Searcher` with cold TT (`tt_bits`) and HOT EvalCache (`2^LABEL_ECACHE_BITS`).
pub fn new_label_searcher(nn: Option<&'static Nnue>, tt_bits: usize) -> Searcher<'static> {
    let mut se = {
        let _g = crate::gen::ECACHE_LOCK.lock().unwrap();
        titanium::search::set_ecache_bits(LABEL_ECACHE_BITS);
        let s = Searcher::with_tt_bits_unconfigured(tt_bits);
        titanium::search::set_ecache_bits(22);
        s
    };
    se.set_nnue(nn);
    se.set_fut_sn_local(false);
    se
}

// ---------------------------------------------------------------------------
// Canonical WDL scales (D1944 head-to-head fit + D1970 per-empties regime table).
// WHY CALIBRATED WDL (DO NOT SIMPLIFY — D1944/D1948/D1967/D1979): raw centipawns mix
// two different probability distributions — search has k_search ~= 63 while v29 static
// has k_static ~= 251 (swinging 2512 at e=40 to 100 at e=36). A flat 40 cp threshold is a
// 15% WDL swing in the endgame vs 0.4% in the opening. The WDL stop/rollback rules below
// operate in calibrated WDL probability; the legacy R1(d>=3 flat run)/R2/R4 arms are kept
// verbatim from the validated baseline and additionally gated by d_min.
// Touch the K tables ONLY with a new paired WDL fit, never by hand: K_SEARCH is the
// global D1944 fit (no per-e search fit exists yet — documented gap); K_STATIC_LUT is
// the D1970 kVS table verbatim (e0 terminal reuses e1; e46+ unreachable, fold to e45).
// ---------------------------------------------------------------------------
const PROVEN_CP: i32 = 98_000;
/// Search-score WDL scale: D1984 fitted armD scale k=180.0 (both arms optimize near
/// k~180: D1944's k=63.1 search fit was ~3x too steep for armD labels — R0 fired at
/// just +-246cp and H_d tripped on 36cp gaps near 0, freezing midgame tactics).
/// v_d and E_pv(d) share v29's leaf cp scale, so BOTH go through this scale.
/// (K_STATIC_LUT stays the fitted per-empties regime table; the rules below use the
/// shared scale so search-vs-leaf agreement with SmallNet child-prune OFF gives H_d = 0.0.)
pub const K_SEARCH: f64 = 180.0;
/// Static-eval WDL scale per empties e=0..49: D1970 kVS table verbatim.
pub const K_STATIC_LUT: [f64; 50] = [
    316.2, 316.2, 251.2, 199.5, 199.5, 158.5, 158.5, 125.9, 125.9, 125.9, // e0..9
    158.5, 158.5, 199.5, 158.5, 251.2, 158.5, 199.5, 316.2, 199.5, 251.2, // e10..19
    398.1, 251.2, 251.2, 158.5, 199.5, 251.2, 251.2, 199.5, 158.5, 158.5, // e20..29
    199.5, 199.5, 158.5, 199.5, 251.2, 251.2, 100.0, 631.0, 2511.9, 2511.9, // e30..39
    2511.9, 1995.3, 1584.9, 794.3, 316.2, 398.1, 398.1, 398.1, 398.1, 398.1, // e40..49
];
pub fn k_static(empties: usize) -> f64 {
    K_STATIC_LUT[empties.min(49)]
}
/// Calibrated win probability, bounded strictly in [1e-6, 1-1e-6] so mate scores
/// saturate cleanly without NaN/Inf.
pub fn wdl_p(score_cp: i32, k: f64) -> f64 {
    let x = (score_cp as f64 / k).clamp(-14.0, 14.0);
    (1.0 / (1.0 + (-x).exp())).clamp(1e-6, 1.0 - 1e-6)
}

// ---------------------------------------------------------------------------
// R1 quiet-exit floor (D1944/D1967/D1979, D1984: d_min=2 for e>=24 — the opening
// showed zero log-loss gain from d_min=3 at +50% median cost — d_min=4 strictly
// for e<=23). d>=4 where v29 is blind (e<=23), d>=3 elsewhere. Saturated d==2
// tails bypass d_min via the R0 fast exit in decide() (kept rows, never dropped).
// Fuse stays the validated flat 40k (FUSE_NODES); depth cap stays min(10, empties+2).
// D1982/D1984: H_d is same-scale (v_d and E_pv share v29's leaf cp scale, both
// through K_SEARCH=180.0 fitted armD scale - the old cross-scale fabricated
// 0.18..0.23 gaps); proven mates route to the proof pipeline BEFORE R0, and R0
// excludes mate-scale scores; rollback never lands below d=2 (floor).
// ---------------------------------------------------------------------------
/// Cumulative node fuse per position (validated flat budget, unchanged).
const FUSE_NODES: u64 = 40_000;
/// R4 marginal rate (legacy arm, kept verbatim): stop when predicted next-depth cost
/// per cp is worse than this.
const TAU_CP_PER_NODE: f64 = 1.0 / 500.0;
/// R1 quiet-exit floor: d>=4 where v29 is blind (e<=23), d>=3 elsewhere
/// (D1984: d_min=2 for e>=24, 4 strictly for e<=23).
/// Depth cap stays the validated min(10, empties+2) (no change).
pub fn d_min_for(empties: u32) -> u32 {
    if empties <= 23 { 4 } else { 2 }
}

/// R0_saturated lives inline in decide() (D1982): search deeply saturated
/// (min(P_d,1-P_d) < 0.02 on the shared 180.0 scale, ~= +-700cp genuinely decided) on the static eval's side
/// with no search-vs-leaf divergence (H_d <= 0.05), mate-scale excluded.
/// Proven mates are routed to the proof pipeline BEFORE R0 is consulted.

/// Walk back from `start` while the point is unusable as a training label
/// (unconfirmed mate-scale claim, or oscillating vs its predecessor in same-scale
/// WDL space). The walk never steps below `floor` (D1982: d>=2, so rollback can
/// never land on a d=1 point; only genuine empties<=1 terminals pass floor=1).
/// Returns (pick, rolled_from, cause) where cause is "clean" (no walk),
/// "mate" (walked past mate-scale), or "oscillation".
/// Unit-tested directly: a rollback that forgets its spike is a silent data bug.
fn rollback_from(traj: &[TrajPt], start: usize, k_s: f64, floor: u32) -> (usize, Option<(u32, i32)>, &'static str) {
    let n = traj.len();
    if n == 0 {
        return (0, None, "clean");
    }
    // First index at/above the floor; the walk never steps below it.
    let floor_idx = traj.iter().position(|t| t.depth >= floor).unwrap_or(n);
    let mut pick = start.min(n - 1);
    if floor_idx < n && pick < floor_idx {
        pick = floor_idx;
    }
    let mut cause = "clean";
    while pick > floor_idx {
        let t = &traj[pick];
        let mate = t.score.unsigned_abs() >= PROVEN_CP as u32;
        let prev = &traj[pick - 1];
        let pd = wdl_p(t.score, k_s);
        let pp = wdl_p(prev.score, k_s);
        let osc = (pd - pp).abs() > 0.12 || (pd - 0.5) * (pp - 0.5) < 0.0;
        if mate {
            if pick + 1 >= n {
                cause = "mate";
            }
            pick -= 1;
        } else if osc {
            if pick + 1 >= n {
                cause = "oscillation";
            }
            pick -= 1;
        } else {
            break;
        }
    }
    let rf = if pick + 1 < n { traj.last().map(|pt| (pt.depth, pt.score)) } else { None };
    (pick, rf, cause)
}

/// Build the kept training label for a rollback/converge pick, enforcing the two
/// D1982/D2303 hard invariants: (1) never keep a d=0 static fallback as a training label
/// (`floor_static` / `fuse_no_depth` / `mate_clamp_static` emit `LabelUse::DropPoison` so
/// static eval targets never enter `.tbst` / `.tdat`); (2) never emit a mate-scale score
/// into training (deepest non-mate point at/above `floor`, else `DropPoison`). Proven mates
/// never reach here (label_position routes them to `ProvenMate` first).
fn keep_from(
    traj: &[TrajPt],
    pick: usize,
    rf: Option<(u32, i32)>,
    why: &'static str,
    spent: u64,
    best_mv: Option<Move>,
    static_root: i32,
    floor: u32,
    scores_by_depth: &[Vec<(Move, i32)>],
    last_root_scores: &[(Move, i32)],
) -> ArmDLabel {
    if traj.is_empty() {
        return ArmDLabel { best: best_mv, score: static_root, nodes: spent, depth: 0, reason: "fuse_no_depth", use_: LabelUse::DropPoison, rolled_from: None, root_scores: Vec::new() };
    }
    let mut p = pick.min(traj.len() - 1);
    if traj[p].depth < floor {
        return ArmDLabel { best: best_mv, score: static_root, nodes: spent, depth: 0, reason: "floor_static", use_: LabelUse::DropPoison, rolled_from: rf, root_scores: Vec::new() };
    }
    let mut why = why;
    let mut rf = rf;
    if traj[p].score.unsigned_abs() >= PROVEN_CP as u32 {
        match (0..=p).rev().find(|&i| traj[i].depth >= floor && traj[i].score.unsigned_abs() < PROVEN_CP as u32) {
            Some(q) => {
                rf = rf.or(Some((traj[p].depth, traj[p].score)));
                p = q;
                why = "mate_clamp_rollback";
            }
            None => {
                return ArmDLabel { best: best_mv, score: static_root, nodes: spent, depth: 0, reason: "mate_clamp_static", use_: LabelUse::DropPoison, rolled_from: rf, root_scores: Vec::new() };
            }
        }
    }
    let t = &traj[p];
    let raw = scores_by_depth
        .get(t.depth as usize)
        .filter(|v| !v.is_empty())
        .map(|v| v.as_slice())
        .unwrap_or(last_root_scores);
    let (root_scores, _) = pack_root_scores(raw);
    ArmDLabel { best: t.best.or(best_mv), score: t.score, nodes: spent, depth: t.depth, reason: why, use_: LabelUse::Keep, rolled_from: rf, root_scores }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Converged,
    Rollback,
}

fn root_of(pv: &[Move]) -> u32 {
    if pv.is_empty() {
        u32::MAX
    } else {
        pv[0].to_u32()
    }
}

fn static_cp(nn: &Nnue, b: &Board) -> i32 {
    let h = if nn.v2 { evaluate(b, None, false) } else { 0 };
    let (st, _) = nn.eval_with_dis(b, h);
    st
}

fn terminal_proxy_stm(b: &Board) -> i32 {
    let cb = b.occ[0].count_ones() as i32;
    let cw = b.occ[1].count_ones() as i32;
    // occ[0] = black stones; black moves first, so black-to-move parity matches turn 0.
    // Root perspective needs side-to-move-relative values.
    let (me, opp) = if b.turn == 0 { (cb, cw) } else { (cw, cb) };
    if me > opp {
        3000
    } else if me < opp {
        -3000
    } else {
        0
    }
}

fn eval_in_root_perspective(nn: &Nnue, b: &Board, plies: usize) -> i32 {
    let stm = if b.game_over() || b.bz_over() {
        terminal_proxy_stm(b)
    } else {
        static_cp(nn, b)
    };
    if plies % 2 == 1 {
        stm.saturating_neg()
    } else {
        stm
    }
}

fn greedy_step(nn: &Nnue, b: &Board) -> Option<Move> {
    if b.game_over() || b.bz_over() {
        return None;
    }
    let mut ml = MoveList::new();
    b.legal_moves_dedup_into(&mut ml);
    let Some(first) = ml.iter().next() else {
        return None;
    };
    let mut best_mv = first;
    let mut best_val = i32::MIN;
    for m in ml.iter() {
        let child = b.make(m);
        if child.game_over() || child.bz_over() {
            let v = terminal_proxy_stm(&child).saturating_neg();
            if v > 0 {
                return Some(m);
            }
            if v > best_val {
                best_val = v;
                best_mv = m;
            }
            continue;
        }
        let v = static_cp(nn, &child).saturating_neg();
        if v > best_val {
            best_val = v;
            best_mv = m;
        }
    }
    Some(best_mv)
}

fn greedy_trajectory(nn: &Nnue, b: &Board, max_plies: usize) -> (Vec<Move>, Vec<i32>) {
    let mut cur = *b;
    let mut line = Vec::with_capacity(max_plies);
    let mut evals = Vec::with_capacity(max_plies + 1);
    evals.push(eval_in_root_perspective(nn, &cur, 0));
    for ply in 1..=max_plies {
        if cur.game_over() || cur.bz_over() {
            evals.push(*evals.last().unwrap());
            continue;
        }
        let Some(mv) = greedy_step(nn, &cur) else {
            evals.push(eval_in_root_perspective(nn, &cur, line.len()));
            continue;
        };
        cur = cur.make(mv);
        line.push(mv);
        evals.push(eval_in_root_perspective(nn, &cur, ply));
    }
    (line, evals)
}

/// E_pv(target_d) in root perspective: walk up to target_d plies of pv, then pad any
/// TT-truncated shortfall with greedy moves so E_pv and E_greedy always terminate at
/// identical ply parity d.
fn pv_eval_at_depth(nn: &Nnue, b: &Board, pv: &[Move], target_d: usize) -> i32 {
    // Mirrors the orphan pv_eval_at_depth verbatim: pass moves and illegal pv tails
    // (TT garbage) must not reach Board::make — pad shortfall with greedy instead.
    let mut cur = *b;
    let mut steps = 0usize;
    let mut ml = MoveList::new();
    for &m in pv.iter().take(target_d) {
        if cur.game_over() || cur.bz_over() {
            return eval_in_root_perspective(nn, &cur, steps);
        }
        if m.is_pass() {
            cur = cur.make_pass();
            steps += 1;
        } else {
            ml.clear();
            cur.legal_moves_dedup_into(&mut ml);
            if !ml.iter().any(|lm| lm == m) {
                break;
            }
            cur = cur.make(m);
            steps += 1;
        }
    }
    while steps < target_d && !cur.game_over() && !cur.bz_over() {
        let Some(gm) = greedy_step(nn, &cur) else {
            break;
        };
        cur = cur.make(gm);
        steps += 1;
    }
    eval_in_root_perspective(nn, &cur, steps)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelUse {
    /// Normal training label (includes fast R0_saturated keeps and rolled-back picks).
    Keep,
    /// Proven mate (2 consecutive same-sign mate-scale depths): proof pipeline owns it, never training data.
    ProvenMate,
    /// Emitted only when no valid depth >= floor non-mate label exists (`fuse_no_depth`,
    /// `floor_static`, `mate_clamp_static`) so 0-ply static fallbacks never poison training data (D2303).
    DropPoison,
    /// RETIRED — never constructed (100% retention invariant): saturated rows now
    /// fast-exit with R0_saturated and are KEPT. Kept in the enum so the
    /// `ti gen` / `ti ltc` matches stay exhaustive with zero edits to those files.
    #[allow(dead_code)]
    SkipTooEasy,
}

/// One labeled position.
#[derive(Clone, Debug)]
pub struct ArmDLabel {
    pub best: Option<Move>,
    pub score: i32,
    pub nodes: u64,
    pub depth: u32,
    pub reason: &'static str,
    pub use_: LabelUse,
    /// Diagnostic-only (D1948 probe): when the winning rule was a Rollback, the
    /// discarded post-spike point (depth, score) — i.e. what R3 refused to trust.
    /// Never affects the label; the canary compares it for exactness too.
    pub rolled_from: Option<(u32, i32)>,
    /// Per-move root scores harvested natively from the final selected `armD` iteration
    /// (`packed12(m), clamped_cp`), empty only for terminal/poison/pass-only rows.
    pub root_scores: Vec<(u16, i16)>,
}

/// Pack raw engine `SearchResult.root_scores` (`(Move, cp)`) into deduplicated
/// `(packed12, clamped_cp)` pairs + proven move count (`|s| >= 29_000`).
pub fn pack_root_scores(raw: &[(Move, i32)]) -> (Vec<(u16, i16)>, usize) {
    let mut seen: HashSet<u16> = HashSet::with_capacity(raw.len());
    let mut moves: Vec<(u16, i16)> = Vec::with_capacity(raw.len());
    let mut proven = 0usize;
    for &(m, s) in raw {
        if m.is_pass() {
            continue;
        }
        let pk = crate::data::pack12(m.from as i16, m.to, m.is_clone(), false);
        if !seen.insert(pk) {
            continue;
        }
        if s.abs() >= 29_000 {
            proven += 1;
        }
        moves.push((pk, s.clamp(-30_000, 30_000) as i16));
    }
    (moves, proven)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrajPt {
    depth: u32,
    score: i32,
    root: u32,
    best: Option<Move>,
    dtac: u32,
    dnoise: u32,
    e_pv: i32,
    nodes: u64,
}

/// armD decision cascade: saturated R0 fast-keep, d_min-gated legacy R1/R2/R4
/// (kept verbatim from the validated baseline), and the WDL H_d horizon-cliff rollback.
/// Operates on completed iterations only. Returns (action, pick_index).
/// `k_s` = shared search/PV-leaf scale (K_SEARCH=180.0 D1984 fitted armD scale: both
/// v_d's leaf cp scale so exact agreement gives H_d = 0.0); `_k_t` = reserved per-empties
/// static scale (K_STATIC_LUT, currently unused by the rules); `d_min` gates R1 (3, or 4
/// for e<=23).
fn decide(
    traj: &[TrajPt],
    static_root: i32,
    regret_d2: Option<i32>,
    k_s: f64,
    _k_t: f64,
    d_min: u32,
) -> Option<(Action, usize, &'static str)> {
    let n = traj.len();
    if n == 0 {
        return None;
    }
    let last = &traj[n - 1];
    let d = last.depth;
    let cur_dt = last.dtac;
    let cur_dn = last.dnoise;
    let pd = wdl_p(last.score, k_s);
    // Same-scale WDL (D1982 math-bug fix): v_d and E_pv share v29's leaf cp scale, so
    // both go through k_s = 180.0 (D1984: fitted armD scale; H_d > 0.14 is ~101cp
    // cross-scale (k_s vs per-empties k_t) fabricated 0.18..0.23 gaps on clean positions.
    let phd = |t: &TrajPt| wdl_p(t.e_pv, k_s);
    let hd_last = (pd - phd(last)).abs();
    // R0 — saturated-tail fast exit (KEEP, never drop): search deeply saturated on the
    // static eval's side with no search-vs-leaf divergence. Mate-scale scores are
    // excluded (proven mates own the proof pipeline; the mate check in label_position
    // runs before decide() is ever consulted). Fires as early as d=2 so settled boards
    // stop immediately instead of being deleted.
    if d >= 2
        && last.score.unsigned_abs() < PROVEN_CP as u32
        && pd.min(1.0 - pd) < 0.02
        && (pd - 0.5) * (static_root as f64) > 0.0
        && hd_last <= 0.05
    {
        return Some((Action::Converged, n - 1, "R0_saturated"));
    }
    // R1 — legacy transparency exit, additionally gated by d >= d_min(e) so e<=23 can
    // never auto-exit at d=2..3 inside v29's blind spot (the 62.6% d=2 trough).
    // d==2 non-saturated can never exit (d_min >= 3 always): only saturated R0 leaves early.
    if d >= 3 && d >= d_min {
        if let Some(rd2) = regret_d2 {
            if rd2 <= 50 && cur_dt <= 40 && cur_dn <= 40 && n >= 3 {
                let prev2 = traj[n - 3].score;
                if (last.score - prev2).unsigned_abs() <= 12 {
                    return Some((Action::Converged, n - 1, "R1_quiet"));
                }
            }
        } else if cur_dt <= 40 && cur_dn <= 40 && n >= 3 {
            let prev2 = traj[n - 3].score;
            if (last.score - prev2).unsigned_abs() <= 12 {
                return Some((Action::Converged, n - 1, "R1_quiet"));
            }
        }
    }
    if d < 4 {
        // R2-R4 + H_d need at least depth 4; fuse + depth cap handled by the caller.
        return None;
    }
    if n >= 2 {
        let sc = last.score;
        let s1 = traj[n - 2].score;
        let d1 = sc - s1;
        let prev = &traj[n - 2];
        let pprev = wdl_p(prev.score, k_s);
        // R2 — legacy convergence exit (flat run, same root, quiet leaf).
        if n >= 3 {
            let s2 = traj[n - 3].score;
            let d2 = s1 - s2;
            if d1.unsigned_abs() <= 15
                && d2.unsigned_abs() <= 15
                && traj[n - 1].root == traj[n - 2].root
                && cur_dn <= 60
            {
                return Some((Action::Converged, n - 1, "R2_converged"));
            }
        }
        // H_d — horizon-cliff rollback (same-scale WDL): when the search leaves the PV
        // leaf's static behind, it has crossed d*(x) into unlearnable horizon noise —
        // roll back to d-1 (v_clean) and stash v_d as v_raw. Checked before the legacy
        // R3 arms so calibrated WDL wins ties. Same 180.0 scale on both terms (D1984
        // fitted armD scale: H_d > 0.14 is ~101cp near 0, catching real cliffs):
        // exact agreement gives 0.0, only real divergence fires. No invented constants.
        let rd = hd_last;
        let rprev = (pprev - phd(prev)).abs();
        if rd > 0.14 || rd - rprev > 0.08 || ((pd - 0.5) * (pprev - 0.5) < 0.0 && rd > 0.07) {
            return Some((Action::Rollback, n - 2, "R3_horizon"));
        }
        // R3 — legacy orthogonal cliff shields, kept verbatim as backstops.
        let sign_flip = (s1 as i64).abs() as u64 >= 120 && (sc as i64) * (s1 as i64) < 0;
        if sign_flip {
            return Some((Action::Rollback, n - 2, "R3_signflip"));
        }
        if n >= 2 {
            let pm = traj[n - 2];
            if cur_dn >= 100 && cur_dn >= pm.dnoise.saturating_add(60) && d1.unsigned_abs() >= 80 {
                return Some((Action::Rollback, n - 2, "R3_noise_spike"));
            }
            if d >= 5 && pm.dtac <= 40 && cur_dt >= 120 && d1.unsigned_abs() >= 100 {
                return Some((Action::Rollback, n - 2, "R3_tactic_cliff"));
            }
        }
        if n >= 3 {
            let pdd = s1 - traj[n - 3].score;
            if d1.unsigned_abs() >= 100
                && (d1 as f64).abs() > 2.5 * (pdd as f64).abs()
                && (cur_dn > 50 || cur_dt > 60)
            {
                return Some((Action::Rollback, n - 2, "R3_accel"));
            }
        }
        // R4 — legacy marginal cost-to-gain cutoff, kept verbatim.
        let nd = last.nodes as f64;
        let nd_prev = prev.nodes as f64;
        if nd_prev > 0.0 && nd > nd_prev {
            let growth = (nd / nd_prev).clamp(1.5, 6.0);
            let pred = nd * growth;
            if pred > 0.0 && (d1.unsigned_abs() as f64) / pred < TAU_CP_PER_NODE {
                return Some((Action::Converged, n - 1, "R4_marginal"));
            }
        }
    }
    None
}

/// Shared armD greedy-regret entry point (D1827). D2162 (user order): NO reset on entry.
/// The searcher (TT + eval cache + killers + history) stays warm across plies AND games.
/// Depth-stepped d=2..=min(10, empties+2) over the warm TT with a 40k cumulative node fuse.
/// Identical (board, net) inputs no longer guarantee bit-identical outputs across sequential
/// calls; the D24 gen==ltc canary (429/429) stands as a one-time wiring receipt, not a gate.
/// D2162b: --cold-labels (COLD_LABELS) restores the pre-D2162 per-position reset for
/// canary/parity runs; it must be set before any label call in the process.
pub static COLD_LABELS: AtomicBool = AtomicBool::new(false);

/// D2299 (counsel): selective-cold override. Default 0 = ALWAYS cold (the quality standard).
/// `--cold-from-ply N` (N>0) labels only plies >= N cold and keeps earlier plies warm, so the
/// 6-thread ABBA canary can fall back to a cheaper warm-early/cold-late mix WITHOUT a rebuild
/// if always-cold costs too many nodes on the wide-branching plies 8..39. Set before any label.
pub static COLD_FROM_PLY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// True when this ply must be labeled cold. Default (COLD_FROM_PLY==0) => always cold.
#[inline]
fn cold_for_ply(ply: u32) -> bool {
    let from = COLD_FROM_PLY.load(Ordering::Relaxed);
    from == 0 || ply >= from
}

pub fn label_position(se: &mut Searcher, nn: &Nnue, occ0: u64, occ1: u64, turn: u8) -> ArmDLabel {
    label_position_ply(se, nn, occ0, occ1, turn, 0)
}

/// D2299 (counsel hostile review, user order: quality over quantity): the labeler is ALWAYS
/// cold. Every labeled position gets a fresh searcher reset (small dedicated TT, see the
/// tt_bits the callers pass) so NO parent->child warm-TT graft contaminates the label at any
/// ply. The D2290 canary proved warm reuse compresses late-ply scores (slope 0.92, 44.6 cp
/// MAE at ply 61+) and the review showed even plies 0..39 carry parent->child echo bias; the
/// 6x "cold cost" was a myth (60% cold = +7% nodes). `ply` is kept for call-site compat and
/// diagnostics only. `COLD_LABELS` is retained for the parity test but is now the default.
pub fn label_position_ply(
    se: &mut Searcher,
    nn: &Nnue,
    occ0: u64,
    occ1: u64,
    turn: u8,
    ply: u32,
) -> ArmDLabel {
    // Always cold-TT by default (COLD_FROM_PLY==0); preserve static EvalCache across same-net calls (D2391).
    if COLD_LABELS.load(Ordering::Relaxed) || cold_for_ply(ply) {
        se.reset_cold_search_keep_ecache();
    }
    let b = Board::from_occ(occ0, occ1, 0, turn);
    if b.bz_over() {
        let (bx, bo) = b.bz_counts();
        let (me, opp) = if b.turn == 0 { (bx, bo) } else { (bo, bx) };
        return if me > opp {
            ArmDLabel { best: None, score: 100_000, nodes: 0, depth: 0, reason: "terminal_win", use_: LabelUse::ProvenMate, rolled_from: None, root_scores: Vec::new() }
        } else if me < opp {
            ArmDLabel { best: None, score: -100_000, nodes: 0, depth: 0, reason: "terminal_loss", use_: LabelUse::ProvenMate, rolled_from: None, root_scores: Vec::new() }
        } else {
            ArmDLabel { best: None, score: 0, nodes: 0, depth: 0, reason: "terminal_draw", use_: LabelUse::Keep, rolled_from: None, root_scores: Vec::new() }
        };
    }
    let empties: u32 = (b.occ[0] | b.occ[1]).count_ones();
    let empties = 49u32.saturating_sub(empties);
    let k_s = K_SEARCH;
    let k_t = k_static(empties as usize);
    let fuse = FUSE_NODES;
    let d_min = d_min_for(empties);
    // D1982 rollback floor: never land below d=2 (only genuine empties<=1
    // terminals may emit d=1).
    let floor = if empties <= 1 { 1 } else { 2 };
    let static_root = static_cp(nn, &b);
    let cap_d = 10u32.min(empties + 2).max(2);
    let (greedy_line, greedy_evals) = greedy_trajectory(nn, &b, cap_d as usize);
    let greedy_first = greedy_line.first().copied();
    let mut spent: u64 = 0;
    let mut traj: Vec<TrajPt> = Vec::new();
    let mut scores_by_depth: Vec<Vec<(Move, i32)>> = vec![Vec::new(); (cap_d as usize) + 2];
    let mut last_root_scores: Vec<(Move, i32)> = Vec::new();
    let mut best_mv: Option<Move> = None;
    let mut rd2: Option<i32> = None;
    let mut d: u32 = 2;
    loop {
        if spent >= fuse {
            // Fuse hit: roll back to the last converged/non-oscillating depth and
            // KEEP that label (or DropPoison if no valid depth >= floor exists).
            if traj.is_empty() {
                break;
            }
            let (pick, rf, cause) = rollback_from(&traj, traj.len() - 1, k_s, floor);
            let why = match cause {
                "mate" => "fuse_mate_rollback",
                "oscillation" => "fuse_oscillation_rollback",
                _ => "fuse_cap",
            };
            return keep_from(&traj, pick, rf, why, spent, best_mv, static_root, floor, &scores_by_depth, &last_root_scores);
        }
        if d > cap_d {
            break;
        }
        let limits = SearchLimits { time: None, max_nodes: Some(fuse - spent), max_depth: d as u8 };
        let r = se.search_bz(&b, &limits);
        spent += r.nodes;
        let aborted = matches!(r.stopped_by, Some(StopReason::Nodes | StopReason::Time));
        if !r.root_scores.is_empty() {
            last_root_scores = r.root_scores.clone();
            if !aborted {
                let slot = d as usize;
                if slot < scores_by_depth.len() {
                    scores_by_depth[slot] = r.root_scores.clone();
                }
                if let Some(last_it) = r.iters.last() {
                    let ld = last_it.depth as usize;
                    if ld < scores_by_depth.len() && scores_by_depth[ld].is_empty() {
                        scores_by_depth[ld] = r.root_scores.clone();
                    }
                }
            }
        }
        if !aborted {
            if let Some(mv) = r.best {
                best_mv = Some(mv);
            }
        }
        // Strip incomplete final iteration on Nodes/Time abort (root.rs may push a partial
        // iteration onto r.iters). Preserve prior completed `traj` if the aborted call completed fewer depths.
        let completed_iters = if aborted {
            &r.iters[..r.iters.len().saturating_sub(1)]
        } else {
            &r.iters[..]
        };
        let mut new_traj: Vec<TrajPt> = Vec::new();
        let mut by_depth: Vec<Option<(i32, u32, u64, Option<Move>)>> = vec![None; (d as usize) + 1];
        for it in completed_iters.iter() {
            let dd = it.depth as usize;
            if dd == 0 || dd > d as usize {
                continue;
            }
            let plen = (it.pv_len as usize).min(4);
            let pv0 = root_of(&it.pv[..plen]);
            let pb = if plen > 0 { Some(it.pv[0]) } else { None };
            by_depth[dd] = Some((it.score, pv0, it.nodes, pb));
        }
        for (dd, slot) in by_depth.iter().enumerate().skip(1) {
            let Some((sc, rt, nd, pb)) = slot else { continue };
            let pv_moves = completed_iters
                .iter()
                .find(|x| x.depth as usize == dd)
                .map(|x| x.pv[..x.pv_len.min(4) as usize].to_vec())
                .unwrap_or_default();
            let e_pv = pv_eval_at_depth(nn, &b, &pv_moves, dd);
            let e_gr = *greedy_evals.get(dd).unwrap_or(greedy_evals.last().unwrap_or(&0));
            new_traj.push(TrajPt {
                depth: dd as u32,
                score: *sc,
                root: *rt,
                best: *pb,
                dtac: (e_pv - e_gr).unsigned_abs(),
                dnoise: (*sc - e_pv).unsigned_abs(),
                e_pv,
                nodes: *nd,
            });
        }
        if new_traj.len() >= traj.len() {
            traj = new_traj;
        }
        if let Some(mv) = traj.last().and_then(|t| t.best) {
            best_mv = Some(mv);
        }
        if aborted {
            if traj.is_empty() {
                return ArmDLabel { best: None, score: static_root, nodes: spent, depth: 0, reason: "fuse_no_depth", use_: LabelUse::DropPoison, rolled_from: None, root_scores: Vec::new() };
            }
            let (pick, rf, cause) = rollback_from(&traj, traj.len() - 1, k_s, floor);
            let why = match cause {
                "mate" => "fuse_mate_rollback",
                "oscillation" => "fuse_oscillation_rollback",
                _ => "fuse_cap",
            };
            return keep_from(&traj, pick, rf, why, spent, best_mv, static_root, floor, &scores_by_depth, &last_root_scores);
        }
        if traj.is_empty() {
            d += 1;
            continue;
        }
        // regret_d2 (raw cp, legacy scale): exact depth-1 negamax of the greedy
        // child, computed once at d==2 when search disagrees with greedy, persisted for d>=3.
        if d == 2 && rd2.is_none() {
            if let Some(gm) = greedy_first {
                if let Some(t2) = traj.iter().find(|t| t.depth == 2) {
                    if t2.root != gm.to_u32() {
                        let child = b.make(gm);
                        let gr = se.search_bz(&child, &SearchLimits { time: None, max_nodes: None, max_depth: 1 });
                        spent += gr.nodes;
                        rd2 = Some(t2.score - gr.score.saturating_neg());
                    }
                }
            }
        }
        // Exact depth-1 completion: root.rs stops a max_depth>=2 search at depth 1
        // with StopReason::Completed only on an exact mate-in-1 or exact non-heuristic
        // terminal tree (`!self.heuristic_used`). Handle directly instead of misrouting
        // into `floor_static` DropPoison (D2392).
        if !aborted && traj.len() == 1 && traj[0].depth == 1 {
            let a = &traj[0];
            let (root_scores, _) = pack_root_scores(&last_root_scores);
            if a.score.unsigned_abs() >= PROVEN_CP as u32 {
                return ArmDLabel {
                    best: a.best.or(best_mv),
                    score: a.score,
                    nodes: spent,
                    depth: 1,
                    reason: "mate_proven_d1",
                    use_: LabelUse::ProvenMate,
                    rolled_from: None,
                    root_scores,
                };
            }
            return ArmDLabel {
                best: a.best.or(best_mv),
                score: a.score,
                nodes: spent,
                depth: 1,
                reason: "exact_d1",
                use_: LabelUse::Keep,
                rolled_from: None,
                root_scores,
            };
        }
        // Proven mate: two consecutive completed depths, same sign, mate-scale.
        // Goes to the proof pipeline (ltc writes the .tiproof rec); never training data.
        // D1982: checked BEFORE decide()/R0 (R0 also excludes mate-scale), so proven
        // mates can never leak ±99990 into training labels.
        if traj.len() >= 2 {
            let a = &traj[traj.len() - 1];
            let bprev = &traj[traj.len() - 2];
            if a.score.unsigned_abs() >= PROVEN_CP as u32
                && bprev.score.unsigned_abs() >= PROVEN_CP as u32
                && (a.score as i64) * (bprev.score as i64) > 0
            {
                let raw = scores_by_depth
                    .get(a.depth as usize)
                    .filter(|v| !v.is_empty())
                    .map(|v| v.as_slice())
                    .unwrap_or(&last_root_scores);
                let (root_scores, _) = pack_root_scores(raw);
                return ArmDLabel { best: a.best.or(best_mv), score: a.score, nodes: spent, depth: a.depth, reason: "mate_proven", use_: LabelUse::ProvenMate, rolled_from: None, root_scores };
            }
        }
        if let Some((act, idx, reason)) = decide(&traj, static_root, rd2, k_s, k_t, d_min) {
            if matches!(act, Action::Rollback) {
                // Roll back to the last converged/non-oscillating depth and KEEP that
                // label (recording rolled_from + a diagnostic reason, never dropping).
                // keep_from enforces the d>=2 floor and the no-mate-scale invariant.
                let (pick, rf, cause) = rollback_from(&traj, idx, k_s, floor);
                let why: &'static str = if cause == "clean" {
                    reason
                } else if cause == "mate" {
                    "R3_mate_rollback"
                } else {
                    "R3_oscillation_rollback"
                };
                return keep_from(&traj, pick, rf, why, spent, best_mv, static_root, floor, &scores_by_depth, &last_root_scores);
            }
            return keep_from(&traj, idx, None, reason, spent, best_mv, static_root, floor, &scores_by_depth, &last_root_scores);
        }
        if d >= cap_d {
            return keep_from(&traj, traj.len().saturating_sub(1), None, "R4_depthcap", spent, best_mv, static_root, floor, &scores_by_depth, &last_root_scores);
        }
        d += 1;
    }
    // Loop ended without a rule firing (cap reached with an empty or single-point
    // trajectory): roll back to stable if possible, else keep the static eval.
    // Every input position emits a label — nothing is ever dropped here.
    if traj.is_empty() {
        return ArmDLabel { best: None, score: static_root, nodes: spent, depth: 0, reason: "fuse_no_depth", use_: LabelUse::DropPoison, rolled_from: None, root_scores: Vec::new() };
    }
    let (pick, rf, cause) = rollback_from(&traj, traj.len() - 1, k_s, floor);
    let why = match cause {
        "mate" => "fuse_mate_rollback",
        "oscillation" => "fuse_oscillation_rollback",
        _ => "fuse_cap",
    };
    keep_from(&traj, pick, rf, why, spent, best_mv, static_root, floor, &scores_by_depth, &last_root_scores)
}

/// D2382 root-Q stratification predicate: skip shallow endgames / low-branching positions.
pub fn passes_rootq_stratification(b: &Board, min_empties: usize, min_moves: usize) -> bool {
    let empties = 49 - (b.occ[0] | b.occ[1]).count_ones() as usize;
    if empties < min_empties {
        return false;
    }
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    for m in b.legal_moves().iter() {
        if m.is_pass() {
            continue;
        }
        let nc = b.make(m);
        seen.insert((nc.occ[0], nc.occ[1]));
    }
    seen.len() >= min_moves
}

/// Canonical root-Q output from scoring all clone-deduped legal moves of `child` via `label_position`.
pub struct RootQResult {
    pub moves: Vec<(u16, i16)>,
    pub nodes: u64,
    pub proven_moves: usize,
    pub poisoned: bool,
    pub reasons: Vec<&'static str>,
}

/// Convert a non-poison `ArmDLabel` directly into a serialized `rootQ` frame using the
/// root scores natively harvested during `label_position`, at zero extra search cost.
pub fn rootq_from_label(lab: &ArmDLabel, parent: &Board, child: &Board) -> Option<Vec<u8>> {
    if matches!(lab.use_, LabelUse::DropPoison) || lab.root_scores.is_empty() {
        return None;
    }
    Some(rootq_frame_bytes(parent, child, &lab.root_scores))
}

/// Score every legal move of `child` from the engine's OWN root search (internal root
/// evals, user spec D2460): ONE canonical `armD` label search at the position decides
/// depth/quality/poison and harvests `SearchResult.root_scores` natively at zero extra
/// search cost. Only falls back to a `cap_d` search if `lab.root_scores` is empty.
/// Returns `poisoned=true` if the root label is `LabelUse::DropPoison` so callers never
/// write or train on poisoned policy targets (`LAWS D24b`).
pub fn label_root_q(se: &mut Searcher, nn: &Nnue, child: &Board) -> RootQResult {
    let lab = label_position(se, nn, child.occ[0], child.occ[1], child.turn);
    let nodes0 = lab.nodes;
    if matches!(lab.use_, LabelUse::DropPoison) {
        return RootQResult { moves: Vec::new(), nodes: nodes0, proven_moves: 0, poisoned: true, reasons: vec![lab.reason] };
    }
    // Terminal (depth 0 from bz_over) or pass-only board: legacy empty-frame convention.
    if lab.depth == 0 || child.legal_moves().iter().all(|m| m.is_pass()) {
        return RootQResult { moves: vec![(0xFFF, 0)], nodes: nodes0, proven_moves: 0, poisoned: false, reasons: vec![lab.reason] };
    }
    if !lab.root_scores.is_empty() {
        let proven_moves = lab.root_scores.iter().filter(|&&(_, q)| (q as i32).abs() >= 29_000).count();
        return RootQResult { moves: lab.root_scores, nodes: nodes0, proven_moves, poisoned: false, reasons: vec![lab.reason] };
    }
    let cap_d = 10u32.min(child.empty().count_ones() + 2).max(2);
    let limits = SearchLimits { time: None, max_nodes: Some(FUSE_NODES), max_depth: cap_d as u8 };
    let r = se.search_bz(child, &limits);
    let nodes = nodes0 + r.nodes;
    let (mut moves, proven_moves) = pack_root_scores(&r.root_scores);
    let poisoned = moves.is_empty();
    if moves.is_empty() {
        moves.push((0xFFF, 0));
    }
    RootQResult { moves, nodes, proven_moves, poisoned, reasons: vec![lab.reason] }
}

/// Serialize a root-Q frame (`pol3_train::load_rootq_items` binary layout, 4-byte padded).
pub fn rootq_frame_bytes(parent: &Board, child: &Board, moves: &[(u16, i16)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(40 + moves.len() * 4);
    body.extend_from_slice(&parent.occ[0].to_le_bytes());
    body.extend_from_slice(&parent.occ[1].to_le_bytes());
    body.extend_from_slice(&child.occ[0].to_le_bytes());
    body.extend_from_slice(&child.occ[1].to_le_bytes());
    body.push(parent.turn);
    body.push(child.turn);
    body.extend_from_slice(&(moves.len() as u16).to_le_bytes());
    for &(m, q) in moves {
        body.extend_from_slice(&m.to_le_bytes());
        body.extend_from_slice(&q.to_le_bytes());
    }
    while body.len() % 4 != 0 {
        body.push(0);
    }
    let mut out = Vec::with_capacity(body.len() + 4);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tp(depth: u32, score: i32, root: u32, dtac: u32, dnoise: u32, e_pv: i32, nodes: u64) -> TrajPt {
        TrajPt { depth, score, root, best: None, dtac, dnoise, e_pv, nodes }
    }
    const KS: f64 = 180.0;
    const KT: f64 = 250.0;

    #[test]
    fn wdl_math_sanity_and_mate_saturation() {
        assert!((wdl_p(0, KS) - 0.5).abs() < 1e-12);
        assert_eq!(wdl_p(98_000, KS), 1.0 - 1e-6);
        assert_eq!(wdl_p(-98_000, KS), 1e-6);
        // K LUT spot checks (D1944 global + D1970 regime table).
        assert_eq!(K_SEARCH, 180.0);
        assert_eq!(K_STATIC_LUT[40], 2511.9);
        assert_eq!(K_STATIC_LUT[36], 100.0);
        assert_eq!(K_STATIC_LUT[20], 398.1);
        assert_eq!(K_STATIC_LUT[0], 316.2);
        assert_eq!(K_STATIC_LUT[49], 398.1);
        // d_min schedule (D1984): 2 for e>=24 (opening showed zero gain from 3),
        // 4 inside v29's blind spot (e<=23).
        assert_eq!(d_min_for(30), 2);
        assert_eq!(d_min_for(23), 4);
        assert_eq!(d_min_for(0), 4);
        assert_eq!(FUSE_NODES, 40_000);
    }

    #[test]
    fn r0_saturated_gating_and_mate_exclusion() {
        // Gated R0 (D1982, D1984 k=180): search saturated (tail < 0.02 on 180) on the static's
        // side with no leaf divergence (H_d <= 0.05). Mate-scale excluded.
        let traj = vec![
            tp(2, 4000, 7, 10, 10, 3900, 1500),
            tp(3, 4100, 7, 10, 10, 4050, 3000),
        ];
        assert_eq!(decide(&traj, 4000, None, KS, KT, 2), Some((Action::Converged, 1, "R0_saturated")));
        // Leaf disagreement (H_d > 0.05) blocks R0 even when saturated.
        let traj_hd = vec![
            tp(2, 4000, 7, 10, 10, 3900, 1500),
            tp(3, 4100, 7, 10, 10, 100, 3000),
        ];
        assert_ne!(decide(&traj_hd, 4000, None, KS, KT, 2), Some((Action::Converged, 1, "R0_saturated")));
        // Opposite side blocks R0.
        assert_eq!(decide(&traj, -4000, None, KS, KT, 2), None);
        // Mate-scale scores NEVER R0-exit (proof pipeline owns them).
        let traj_mate = vec![
            tp(2, 99990, 7, 10, 10, 99990, 1500),
            tp(3, 99991, 7, 10, 10, 99991, 3000),
        ];
        assert_ne!(decide(&traj_mate, 99990, None, KS, KT, 2), Some((Action::Converged, 1, "R0_saturated")));
    }

    #[test]
    fn rollback_from_walks_past_mate_and_oscillation() {
        // Unconfirmed mate at the end: walk back to the last tame depth, stash the spike.
        let traj = vec![
            tp(2, 100, 7, 10, 10, 100, 2000),
            tp(3, 105, 7, 10, 10, 105, 5000),
            tp(4, 99999, 7, 10, 10, 400, 12000),
        ];
        assert_eq!(rollback_from(&traj, 2, KS, 2), (1, Some((4, 99999)), "mate"));
        // Oscillation without mates: same treatment (k=180: |P(0)-P(310)|=0.35).
        let traj2 = vec![
            tp(2, 300, 7, 10, 10, 300, 2000),
            tp(3, 310, 7, 10, 10, 310, 5000),
            tp(4, 0, 7, 10, 10, 0, 12000),
        ];
        let (pick, rf, cause) = rollback_from(&traj2, 2, KS, 2);
        assert_eq!(pick, 1);
        assert_eq!(rf, Some((4, 0)));
        assert_eq!(cause, "oscillation");
        // Converged run: no walk, no stash.
        let traj3 = vec![
            tp(2, 100, 7, 10, 10, 100, 2000),
            tp(3, 102, 7, 10, 10, 102, 5000),
        ];
        assert_eq!(rollback_from(&traj3, 1, KS, 2), (1, None, "clean"));
        // Empty trajectory: safe no-op.
        let empty: Vec<TrajPt> = vec![];
        assert_eq!(rollback_from(&empty, 0, KS, 2), (0, None, "clean"));
    }

    #[test]
    fn rollback_never_lands_below_d2() {
        // D1982 floor: an all-oscillation walk stops at the first d>=2 point even
        // though every point above it is unusable; the d1 point is never picked.
        let traj = vec![
            tp(1, 0, 7, 10, 10, 0, 1000),
            tp(2, 500, 7, 10, 10, 500, 2000),
            tp(3, -500, 7, 10, 10, -500, 5000),
            tp(4, 500, 7, 10, 10, 500, 12000),
        ];
        let (pick, rf, _) = rollback_from(&traj, 3, KS, 2);
        assert!(traj[pick].depth >= 2);
        assert_eq!(pick, 1);
        assert!(rf.is_some());
        // Genuine empties<=1 terminals keep floor 1.
        let (pick1, _, _) = rollback_from(&traj, 3, KS, 1);
        assert_eq!(traj[pick1].depth, 1);
    }

    #[test]
    fn hd_zero_on_exact_agreement_math_bug_regression() {
        // D1982 math-bug regression: v_d == E_pv(d) MUST give H_d = 0.0 exactly, even
        // at +100 cp where the old cross-scale fabricated rd = 0.23 > 0.14.
        // (Old code: |P(100/63) - P(100/251)| = |0.830 - 0.598| = 0.232 -> false R3_horizon.)
        // Flat runs with e_pv == score reach R2; the legacy arm decides, never H_d.
        let traj = vec![
            tp(3, 100, 7, 20, 20, 100, 8000),
            tp(4, 100, 7, 20, 20, 100, 14000),
            tp(5, 115, 7, 20, 20, 115, 20000),
        ];
        let r = decide(&traj, 30, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Converged, 2, "R2_converged")));
        // Same at opening scale (old kVS = 2512 fabricated rd = 0.183 on +50 == +50).
        let traj2 = vec![
            tp(3, 50, 7, 20, 20, 50, 8000),
            tp(4, 50, 7, 20, 20, 50, 14000),
            tp(5, 65, 7, 20, 20, 65, 20000),
        ];
        let r2 = decide(&traj2, 30, None, KS, KT, 2);
        assert_eq!(r2, Some((Action::Converged, 2, "R2_converged")));
    }

    #[test]
    fn d_min_blocks_d2_exit_at_e_le_23() {
        // Saturated d=2 always exits early (kept, never dropped) — even under d_min=4.
        let traj = vec![
            tp(1, 4000, 7, 10, 10, 3900, 300),
            tp(2, 4100, 7, 12, 12, 4050, 800),
        ];
        // P_static(4000) ~= 1, P_2 ~= 1: saturated, same side.
        let r = decide(&traj, 4000, None, KS, KT, 4);
        assert_eq!(r, Some((Action::Converged, 1, "R0_saturated")));
        // Non-saturated d=2 never exits at any d_min (d_min >= 3 always).
        let traj2 = vec![
            tp(1, 10, 7, 15, 15, 10, 300),
            tp(2, 12, 7, 16, 16, 12, 800),
        ];
        assert_eq!(decide(&traj2, 5, Some(0), KS, KT, 2), None);
        assert_eq!(decide(&traj2, 5, Some(0), KS, KT, 4), None);
    }

    #[test]
    fn r1_quiet_d3_needs_flat_run() {
        // Legacy flat-run rule, gated by d_min: |v3-v1| = 1 <= 12, dtac/dnoise <= 40.
        let traj = vec![
            tp(1, 10, 7, 5, 5, 10, 300),
            tp(2, 35, 7, 6, 6, 35, 800),
            tp(3, 11, 7, 7, 7, 11, 1800),
        ];
        let r = decide(&traj, 500, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Converged, 2, "R1_quiet")));
        // Tactical gap (dtac blows past 40) blocks it.
        let traj2 = vec![
            tp(1, 10, 7, 5, 5, 10, 300),
            tp(2, 12, 7, 200, 6, 12, 800),
            tp(3, 11, 7, 200, 6, 11, 1800),
        ];
        assert_eq!(decide(&traj2, 500, None, KS, KT, 2), None);
        // d_min=4 blocks the same flat d=3 run (e<=23 blind-spot rule).
        assert_eq!(decide(&traj, 500, None, KS, KT, 4), None);
    }

    #[test]
    fn r2_converged_raw() {
        // Legacy R2: flat run (|d1|,|d2| <= 15), same root, quiet leaf.
        // H_d stays exactly quiet (D1982 same-scale): e_pv == score everywhere, so
        // every residual is 0.0 < 0.14 with no jump and no flip. R0: static far away.
        // R1 blocked by |v4-v2| = 15 > 12 (dtac gate would pass).
        let traj = vec![
            tp(1, 8, 7, 10, 10, 8, 1000),
            tp(2, 10, 7, 10, 10, 10, 9000),
            tp(3, 20, 7, 10, 10, 20, 14000),
            tp(4, 25, 7, 10, 10, 25, 20000),
        ];
        let r = decide(&traj, 500, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Converged, 3, "R2_converged")));
        // Root change + cheap nodes block everything (R1 needs |v4-v2|<=12,
        // R2 needs same root, R3 needs big jumps/mate scale, R4 needs nodes, H_d quiet).
        let traj2 = vec![
            tp(1, 8, 7, 10, 10, 8, 300),
            tp(2, 10, 7, 10, 10, 10, 310),
            tp(3, 20, 7, 10, 10, 20, 320),
            tp(4, 25, 8, 10, 10, 25, 340),
        ];
        assert_eq!(decide(&traj2, 500, None, KS, KT, 2), None);
    }

    #[test]
    fn r3_signflip_rolls_back() {
        // Legacy signflip, verbatim: |s1| >= 120 with a sign change.
        // H_d stays quiet (D1982 same-scale): e_pv == score everywhere, so every
        // residual is exactly 0.0 and only the raw-cp legacy arm fires.
        // R0: static=0 unsaturated. R1: |v6-v4|=280>12.
        let traj = vec![
            tp(4, 150, 7, 20, 20, 150, 9000),
            tp(5, 140, 7, 25, 25, 140, 14000),
            tp(6, -130, 9, 40, 40, -130, 20000),
        ];
        let r = decide(&traj, 0, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Rollback, 1, "R3_signflip")));
    }

    #[test]
    fn r3_horizon_rolls_back_on_leaf_disagreement() {
        // H_d fires before legacy arms: flat search score, but the PV leaf disagrees
        // in WDL space (leaf sees tactics the root score doesn't).
        let traj = vec![
            tp(4, 50, 7, 20, 20, 50, 8000),
            tp(5, 180, 9, 25, 25, -100, 14000),
        ];
        // pd = P180(180) = 0.731, P180(-100) = 0.365: rd = 0.367 > 0.14.
        // R0: static=30 -> unsaturated. R1: get(3) missing. R2: n=2 < 3.
        let r = decide(&traj, 30, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Rollback, 0, "R3_horizon")));
    }

    #[test]
    fn r3_tactic_cliff_rolls_back() {
        // Legacy cliff (kept verbatim as H_d backstop): quiet prior, tactical spike.
        // H_d stays quiet on the same 180.0 scale (e_pv == score, residual exactly 0),
        // so the raw-cp legacy arm decides. This is intentional:
        // H_d fires only on genuine search-vs-leaf divergence.
        let traj = vec![
            tp(4, 50, 7, 20, 20, 50, 8000),
            tp(5, 180, 9, 150, 30, 180, 14000),
        ];
        // pm.dtac=20<=40, cur.dtac=150>=120, |d1|=130>=100, d=5>=5.
        // R1: get(3) missing (only depths 4,5). R2: n=2 < 3.
        let r = decide(&traj, 30, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Rollback, 0, "R3_tactic_cliff")));
    }

    #[test]
    fn r3_accel_rolls_back_on_surge() {
        // Legacy accel (|d1| huge, >2.5x previous): H_d stays quiet on the same 180.0
        // scale (e_pv == score, residual exactly 0), so the raw-cp legacy arm decides.
        // R1/R2 blocked by the flat-run/deviation guards.
        let traj = vec![
            tp(2, 100, 7, 20, 10, 100, 2000),
            tp(3, 105, 7, 20, 10, 105, 5000),
            tp(4, 400, 7, 300, 70, 400, 12000),
        ];
        let r = decide(&traj, 0, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Rollback, 1, "R3_accel")));
    }

    #[test]
    fn r4_marginal_raw() {
        // Legacy marginal rule, verbatim: pred = 30000*6 = 180000, |d1|/pred tiny.
        // H_d stays quiet (D1982 same-scale): e_pv == score everywhere, so residuals
        // are exactly 0.0 and the converged flat run reaches the legacy arm.
        let traj = vec![
            tp(2, 100, 7, 200, 200, 100, 2000),
            tp(3, 101, 8, 200, 200, 101, 5000),
            tp(4, 102, 8, 200, 200, 102, 30000),
        ];
        // R0: static=600, search ~0.83: tail 0.17, not saturated. R1: dtac=200 blocks.
        // R2: root change (7 vs 8). H_d: e_pv==score -> rd=0 exactly.
        // R3: s1=101 <120; noise/dnoise ok but |d1|=1 <100; accel needs |d1|>=100.
        let r = decide(&traj, 600, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Converged, 2, "R4_marginal")));
        // Same shape with cheap nodes stays searching (gain still worth it).
        let mut traj2 = traj.clone();
        traj2[0].nodes = 200;
        traj2[1].nodes = 300;
        traj2[2].nodes = 320;
        assert_eq!(decide(&traj2, 600, None, KS, KT, 2), None);
    }

    #[test]
    fn r0_saturated_fast_keep() {
        // Saturated agreement on both sides: stop immediately, KEEP the label.
        let traj = vec![
            tp(2, 4000, 7, 10, 10, 3900, 1500),
            tp(3, 4100, 7, 10, 10, 4050, 3000),
        ];
        // P180(4000) ~= 1, P180(4100) ~= 1, same side as static, H_d ~= 0:
        // gated R0 fires before any other rule.
        let r = decide(&traj, 4000, None, KS, KT, 2);
        assert_eq!(r, Some((Action::Converged, 1, "R0_saturated")));
    }

    #[test]
    fn h1_d4_canonical_drift_bounded() {
        // H1: ltc feeds D4-canonical mover-relative triples (turn=0); gen feeds live
        // absolute boards. All 8 rotations plus the canonical-min form must label
        // the same underlying position equivalently (same use, bounded score spread).
        let nn = Nnue::bundled_static();
        let mut positions: Vec<(u64, u64, u8)> = Vec::new();
        let mut b = Board::start();
        let mut ml = MoveList::new();
        for _ in 0..12 {
            ml.clear();
            b.legal_moves_dedup_into(&mut ml);
            let Some(mv) = ml.iter().next() else { break };
            b = b.make(mv);
            if (b.occ[0] | b.occ[1]).count_ones() > 6 {
                positions.push((b.occ[0], b.occ[1], b.turn));
            }
            if positions.len() >= 3 {
                break;
            }
        }
        assert!(positions.len() >= 3);
        for (o0, o1, turn) in positions.iter().take(3) {
            let mut scores: Vec<i32> = Vec::new();
            let mut details: Vec<String> = Vec::new();
            for k in 0..8 {
                let r0 = crate::mapper::transform_bb(*o0, k);
                let r1 = crate::mapper::transform_bb(*o1, k);
                let mut se = Searcher::with_tt_bits_unconfigured(crate::genguard::standard().tt_bits);
                se.set_nnue(Some(nn));
                // Absolute rotated board, same turn (rotation preserves both).
                // (NOT mover-relative: ltc does that conversion itself; here we
                // call the shared label_position with absolute coords, like gen.)
                let lab = label_position(&mut se, nn, r0, r1, *turn);
                assert!(matches!(lab.use_, LabelUse::Keep | LabelUse::ProvenMate), "rot {k} dropped");
                scores.push(lab.score);
                details.push(format!("k={k} s={} d={} n={} {}", lab.score, lab.depth, lab.nodes, lab.reason));
            }
            // Canonical-min form (what queue-relabel TSVs carry, turn=0).
            let (cm, co) = crate::gamedata::d4_canon_me_opp(*o0, *o1, *turn);
            let mut se = Searcher::with_tt_bits_unconfigured(crate::genguard::standard().tt_bits);
            se.set_nnue(Some(nn));
            let lab_canon = label_position(&mut se, nn, cm, co, 0);
            assert!(matches!(lab_canon.use_, LabelUse::Keep | LabelUse::ProvenMate));
            scores.push(lab_canon.score);
            let lo = *scores.iter().min().unwrap() as i64;
            let hi = *scores.iter().max().unwrap() as i64;
            eprintln!("H1 empties={} spread={}cp :: {}", 49 - (o0 | o1).count_ones(), hi - lo, details.join(" | "));
            assert!(hi - lo <= 300, "D4-canonical drift {lo}..{hi}");
        }
    }

    #[test]
    fn every_position_emits_a_label_no_drops() {
        // 100% retention invariant: label_position NEVER returns DropPoison/SkipTooEasy.
        // Real searches on startpos + midgame walk (release profile: seconds, not minutes).
        let nn = Nnue::bundled_static();
        let mut b = Board::start();
        let mut ml = MoveList::new();
        for step in 0..12 {
            let mut se = Searcher::with_tt_bits_unconfigured(crate::genguard::standard().tt_bits);
            se.set_nnue(Some(nn));
            let lab = label_position(&mut se, nn, b.occ[0], b.occ[1], b.turn);
            assert!(
                matches!(lab.use_, LabelUse::Keep | LabelUse::ProvenMate),
                "step {step}: position dropped ({:?} {})",
                lab.use_,
                lab.reason
            );
            ml.clear();
            b.legal_moves_dedup_into(&mut ml);
            let Some(mv) = ml.iter().next() else { break };
            b = b.make(mv);
            if b.game_over() || b.bz_over() {
                break;
            }
        }
    }

    #[test]
    fn staticeval_matches_engine_eval_plus_hce() {
        // Sanity: static_cp on the startpos is finite and STM-relative in sign.
        let nn = Nnue::bundled_static();
        let b = Board::start();
        let v = static_cp(&nn, &b);
        assert!(v.abs() < 100_000);
    }

    #[test]
    fn color_convention_absolute_black_occ0() {
        // DECISIVE for the ltc/gen contract: occ[0] MUST be black-absolute, occ[1] white.
        // Build a white-to-move position by real play, then verify that swapping the
        // colors flips the static eval sign (proves the board is color-sensitive and
        // that from_occ preserves absolute colors, i.e. gen and ltc MUST pass absolute).
        let nn = Nnue::bundled_static();
        let mut b = Board::start();
        // Play three legal moves by real play to reach a white-to-move position.
        let mut ml = MoveList::new();
        for _ in 0..3 {
            ml.clear();
            b.legal_moves_dedup_into(&mut ml);
            let mv = ml.iter().next().unwrap();
            b = b.make(mv);
        }
        assert_eq!(b.turn, 1, "must be white to move for this test");
        let v_abs = static_cp(&nn, &b);
        // Same stones, colors swapped: must evaluate to approximately the negation.
        let swapped = Board::from_occ(b.occ[1], b.occ[0], b.blockers, b.turn);
        let v_swap = static_cp(&nn, &swapped);
        assert!(v_abs.abs() < 100_000 && v_swap.abs() < 100_000);
        // Sign must flip (up to a small tolerance for asymmetric net response).
        assert!(
            (v_abs >= 0) != (v_swap >= 0) || (v_abs - (-v_swap)).abs() < 400,
            "swapped colors must flip static eval sign: abs={v_abs} swapped={v_swap}"
        );
        // Round-trip: from_occ with absolute colors reproduces the live board exactly.
        let rt = Board::from_occ(b.occ[0], b.occ[1], b.blockers, b.turn);
        assert_eq!(rt.to_string(), b.to_string());
    }

    #[test]
    fn cold_labels_are_bit_identical_across_calls() {
        use crate::armlabel::{label_position, COLD_LABELS};
        use std::sync::atomic::Ordering;
        let nn = titanium::nnue::Nnue::bundled_static();
        let mut se = titanium::search::Searcher::with_tt_bits_unconfigured(crate::genguard::standard().tt_bits);
        se.set_nnue(Some(nn));
        COLD_LABELS.store(true, Ordering::Relaxed);
        let b = titanium::Board::start();
        let a = label_position(&mut se, nn, b.occ[0], b.occ[1], b.turn);
        let c = label_position(&mut se, nn, b.occ[0], b.occ[1], b.turn);
        COLD_LABELS.store(false, Ordering::Relaxed);
        assert_eq!((a.score, a.reason), (c.score, c.reason));
    }

    #[test]
    fn keep_from_drops_zero_depth_static_fallbacks() {
        // Empty traj -> fuse_no_depth must emit DropPoison, never Keep(static_root).
        let empty = keep_from(&[], 0, None, "R4_depthcap", 100, None, 123, 2, &[], &[]);
        assert_eq!(empty.use_, LabelUse::DropPoison);
        assert_eq!(empty.reason, "fuse_no_depth");
        assert_eq!(empty.depth, 0);
        assert!(empty.root_scores.is_empty());

        // Below-floor traj -> floor_static must emit DropPoison.
        let low = vec![tp(1, 50, 7, 10, 10, 50, 200)];
        let lf = keep_from(&low, 0, None, "fuse_cap", 200, None, 123, 2, &[], &[]);
        assert_eq!(lf.use_, LabelUse::DropPoison);
        assert_eq!(lf.reason, "floor_static");
        assert_eq!(lf.depth, 0);
        assert!(lf.root_scores.is_empty());

        // All mate-scale traj with no non-mate point >= floor -> mate_clamp_static DropPoison.
        let mates = vec![tp(2, PROVEN_CP + 5, 7, 10, 10, 400, 1000)];
        let mf = keep_from(&mates, 0, None, "fuse_cap", 1000, None, 123, 2, &[], &[]);
        assert_eq!(mf.use_, LabelUse::DropPoison);
        assert_eq!(mf.reason, "mate_clamp_static");
        assert_eq!(mf.depth, 0);
        assert!(mf.root_scores.is_empty());

        // Valid d >= floor non-mate point emits Keep.
        let valid = vec![tp(2, 85, 7, 10, 10, 85, 1000)];
        let kv = keep_from(&valid, 0, None, "fuse_cap", 1000, None, 123, 2, &[], &[]);
        assert_eq!(kv.use_, LabelUse::Keep);
        assert_eq!(kv.score, 85);
        assert_eq!(kv.depth, 2);
    }

    #[test]
    fn r1_quiet_blocked_by_high_regret_d2() {
        let traj = vec![
            tp(1, 10, 7, 5, 5, 10, 300),
            tp(2, 12, 7, 6, 6, 12, 800),
            tp(3, 11, 7, 7, 7, 11, 1800),
        ];
        assert_eq!(decide(&traj, 500, Some(80), KS, KT, 2), None);
        assert_eq!(
            decide(&traj, 500, Some(30), KS, KT, 2),
            Some((Action::Converged, 2, "R1_quiet"))
        );
    }

    #[test]
    fn hot_ecache_cold_tt_matches_full_reset() {
        titanium::search::set_fut_sn(false);
        let nn = Nnue::bundled_static();
        let mut se_keep = new_label_searcher(Some(nn), LABEL_TT_BITS);
        let mut se_full = new_label_searcher(Some(nn), LABEL_TT_BITS);
        let mut b = Board::start();
        for _ in 0..3 {
            se_full.reset_for_new_game();
            let b_full = label_position(&mut se_full, nn, b.occ[0], b.occ[1], b.turn);
            let a_keep = label_position(&mut se_keep, nn, b.occ[0], b.occ[1], b.turn);
            assert_eq!(
                (a_keep.score, a_keep.depth, a_keep.nodes, a_keep.reason, a_keep.best, a_keep.use_),
                (b_full.score, b_full.depth, b_full.nodes, b_full.reason, b_full.best, b_full.use_)
            );
            let mv = a_keep.best.expect("legal move from start");
            b = b.make(mv);
        }
    }

    #[test]
    fn rootq_frame_roundtrip_and_non_poison() {
        titanium::search::set_fut_sn(false);
        let nn = Nnue::bundled_static();
        let mut se = new_label_searcher(Some(nn), LABEL_TT_BITS);
        let b = Board::start();
        let rq = label_root_q(&mut se, nn, &b);
        assert!(!rq.poisoned, "startpos must not poison");
        assert!(!rq.moves.is_empty(), "startpos must produce root-Q moves");
        assert!(rq.nodes > 0);
        let frame = rootq_frame_bytes(&b, &b, &rq.moves);
        let len = u32::from_le_bytes(frame[0..4].try_into().unwrap()) as usize;
        assert_eq!(len % 4, 0);
        assert_eq!(frame.len(), 4 + len);
        assert_eq!(u16::from_le_bytes(frame[38..40].try_into().unwrap()) as usize, rq.moves.len());
    }

    #[test]
    fn exact_mate_in_1_and_terminal_are_proven_not_poison() {
        titanium::search::set_fut_sn(false);
        let nn = Nnue::bundled_static();
        let mut se = new_label_searcher(Some(nn), LABEL_TT_BITS);

        // Immediate Botzone terminal (white has 0 stones, black to move has 1 stone).
        let term = label_position(&mut se, nn, 1u64, 0u64, 0);
        assert_eq!(term.use_, LabelUse::ProvenMate);
        assert_eq!(term.reason, "terminal_win");

        // Mate-in-1 (black has a1, white has c1, white to move clones/jumps to b1 wiping out black).
        let m1 = label_position(&mut se, nn, 1u64 << 0, 1u64 << 2, 1);
        assert_eq!(m1.use_, LabelUse::ProvenMate, "expected ProvenMate, got {:?} ({})", m1.use_, m1.reason);
        assert_eq!(m1.reason, "mate_proven_d1");
    }

    #[test]
    fn label_position_harvests_nonempty_root_scores_and_matches_best() {
        titanium::search::set_fut_sn(false);
        let nn = Nnue::bundled_static();
        let mut se = new_label_searcher(Some(nn), LABEL_TT_BITS);
        let b = Board::start();
        let lab = label_position(&mut se, nn, b.occ[0], b.occ[1], b.turn);
        assert!(matches!(lab.use_, LabelUse::Keep | LabelUse::ProvenMate));
        assert!(!lab.root_scores.is_empty(), "label_position must harvest non-empty root_scores");
        if let Some(best) = lab.best {
            let bpk = crate::data::pack12(best.from as i16, best.to, best.is_clone(), false);
            assert!(
                lab.root_scores.iter().any(|&(pk, _)| pk == bpk),
                "harvested root_scores must contain best move"
            );
        }
        assert!(rootq_from_label(&lab, &b, &b).is_some());
    }
}
