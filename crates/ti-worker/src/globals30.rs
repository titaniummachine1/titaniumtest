//! Hub-local STAGED mirror of the engine's `nnfeat` GLOBAL_K3=30 feature set
//! (T5B2 territory/flip globals + 4 clean destination counts), used by the
//! T5B3-pair trainer path until mainclean gains K3 (its nnfeat is still
//! GLOBAL_K=6; do NOT touch mainclean without explicit D30 approval).
//! Replicates engine `global_features_int28` + `global_features_int30`
//! bit-exactly (same formulas, same mainclean public helpers); the 2048-row
//! parity gate (report SS7) guards divergence. DELETE this file (and switch
//! callers to `titanium::nnfeat`) once mainclean lands K3.

use titanium::board::{box1, jump_union, reach_union, Board, SQUARES};
use titanium::nnfeat::{delta_bin, legal_move_count, max_1ply_gain, victim_planes, DELTA_BINS};
use titanium::pat3;

pub const GLOBAL_K3: usize = 30;
pub const GLOBAL_DIV3: [f64; GLOBAL_K3] = [
    49.0, 49.0, 12.0, 25.0, 40.0, 17.0, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0,
    49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 392.0, 392.0, 392.0, 392.0, 49.0, 49.0, 49.0, 49.0,
];

fn pool_region_masks() -> &'static [u64; 4] {
    static MASKS: std::sync::OnceLock<[u64; 4]> = std::sync::OnceLock::new();
    MASKS.get_or_init(|| {
        let tab = pat3::tables();
        let mut m = [0u64; 4];
        for sq in 0..SQUARES {
            m[tab.sq_pool_group[sq] as usize] |= 1u64 << sq;
        }
        m
    })
}

#[inline(always)]
fn masked_neighbor_sum(mask: u64, planes: &[u64; 4]) -> i32 {
    (mask & planes[0]).count_ones() as i32
        + 2 * (mask & planes[1]).count_ones() as i32
        + 4 * (mask & planes[2]).count_ones() as i32
        + 8 * (mask & planes[3]).count_ones() as i32
}

/// 30 global features, mover-relative raw counts. Slots 0..26 identical to
/// engine `global_features_int28`; 26..30 = friendly/enemy clone/jump
/// reachable-destination counts (unique destinations, popcount of unions).
#[inline]
pub fn global_features_int30(b: &Board) -> (usize, usize, [i32; GLOBAL_K3]) {
    let own = b.occ[b.turn as usize];
    let opp = b.occ[(b.turn ^ 1) as usize];
    let empty = b.empty();
    let own_cnt = own.count_ones() as i32;
    let opp_cnt = opp.count_ones() as i32;
    let delta = own_cnt - opp_cnt;
    let db_us = delta_bin(delta);
    let db_them = (DELTA_BINS - 1) - db_us;
    let ro = box1(own) & empty;
    let rp = box1(opp) & empty;
    let reach_diff =
        (reach_union(own) & empty).count_ones() as i32 - (reach_union(opp) & empty).count_ones() as i32;
    let mob_diff = legal_move_count(own, empty) - legal_move_count(opp, empty);
    let max_gain = max_1ply_gain(own, opp, empty);
    let rg = pool_region_masks();
    let own_safe = ro & !rp;
    let opp_safe = rp & !ro;
    let contested = ro & rp;
    let dead = empty & !ro & !rp;
    let planes_opp = victim_planes(opp);
    let planes_own = victim_planes(own);
    let jo = jump_union(own) & empty & !ro;
    let jp = jump_union(opp) & empty & !rp;
    let jump_own = 2 * masked_neighbor_sum(jo, &planes_opp);
    let jump_opp = 2 * masked_neighbor_sum(jp, &planes_own);
    let flip_own = ro.count_ones() as i32 + 2 * masked_neighbor_sum(ro, &planes_opp);
    let opp_only = rp & !ro;
    let flip_opp = opp_only.count_ones() as i32 + 2 * masked_neighbor_sum(opp_only, &planes_own);
    let mut out = [0i32; GLOBAL_K3];
    out[..6].copy_from_slice(&[own_cnt, opp_cnt, delta, reach_diff, mob_diff, max_gain]);
    for r in 0..4 {
        out[6 + r] = (own_safe & rg[r]).count_ones() as i32;
        out[10 + r] = (opp_safe & rg[r]).count_ones() as i32;
        out[14 + r] = (contested & rg[r]).count_ones() as i32;
        out[18 + r] = (dead & rg[r]).count_ones() as i32;
    }
    out[22] = jump_own;
    out[23] = jump_opp;
    out[24] = flip_own;
    out[25] = flip_opp;
    out[26] = (box1(own) & empty).count_ones() as i32;
    out[27] = (jump_union(own) & empty).count_ones() as i32;
    out[28] = (box1(opp) & empty).count_ones() as i32;
    out[29] = (jump_union(opp) & empty).count_ones() as i32;
    (db_us, db_them, out)
}

/// f32 version of the 30 globals, normalized by GLOBAL_DIV3.
#[inline]
pub fn global_features30(b: &Board) -> (usize, usize, [f32; GLOBAL_K3]) {
    let (db_us, db_them, gi) = global_features_int30(b);
    let mut glob = [0.0f32; GLOBAL_K3];
    for k in 0..GLOBAL_K3 {
        glob[k] = gi[k] as f32 / GLOBAL_DIV3[k] as f32;
    }
    (db_us, db_them, glob)
}
