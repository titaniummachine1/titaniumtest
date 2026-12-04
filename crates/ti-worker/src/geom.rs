//! Single size-parameterized board-geometry module (D2109 audit sweep).
//! The 7x7 indexing + D4 transforms lived in four places (`botzone`, `gamedata`,
//! `mapper`, `tsn4`). Canonical home is here; `mapper` keeps its const lookup
//! tables (hot path + frozen `armlabel` dependency) with the same mode order,
//! and all min-over-8 canons delegate to [`canon3`].
//!
//! `tsn4::d4_window_row` is NOT part of this: it indexes a precomputed LUT
//! window table, a different domain from bitboard symmetries.

/// Board edge length this hub plays (7x7 Ataxx).
pub const BOARD_N: usize = 7;

/// `.bin` position record size in bytes: occ0 u64 + occ1 u64 + blockers u64 +
/// turn u8 (see `botzone.rs` writer and `ti relabel --bin`).
pub const POS_REC_BYTES: usize = 25;

/// Image of square (x, y) under symmetry k of the dihedral group D4,
/// parameterized by board edge length N. Mode order matches
/// `mapper::square_map` exactly (verified by the test below): mapper indexes
/// squares row-major as r*7+c with r=y, c=x, so its modes read
/// (nr,nc)->(x',y') as below.
pub fn sym<const N: usize>(k: usize, x: i32, y: i32) -> (i32, i32) {
    let n = N as i32 - 1;
    match k {
        0 => (x, y),
        1 => (n - y, x),
        2 => (n - x, n - y),
        3 => (y, n - x),
        4 => (n - x, y),
        5 => (x, n - y),
        6 => (y, x),
        _ => (n - y, n - x),
    }
}

/// Transform a bitboard under symmetry k (generic core).
pub fn transform_bb_n<const N: usize>(mut bb: u64, k: usize) -> u64 {
    let mut out = 0u64;
    while bb != 0 {
        let s = bb.trailing_zeros() as i32;
        bb &= bb - 1;
        let (x, y) = sym::<N>(k, s % N as i32, s / N as i32);
        out |= 1u64 << (y * N as i32 + x);
    }
    out
}

/// Transform a bitboard under symmetry k on the standard 7x7 board.
/// Drop-in for the old per-file copies (same mode order as `mapper`).
pub fn transform_bb(bb: u64, k: usize) -> u64 {
    transform_bb_n::<BOARD_N>(bb, k)
}

/// Lexicographically smallest image of (a, b, blockers) over the 8 symmetries.
pub fn canon3(a: u64, b: u64, bl: u64) -> (u64, u64, u64) {
    (0..8)
        .map(|k| (transform_bb(a, k), transform_bb(b, k), transform_bb(bl, k)))
        .min()
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transform_matches_mapper_tables_every_mode_and_square() {
        for m in 0..8 {
            for sq in 0..49 {
                let via_table = 1u64 << crate::mapper::MAPS[m][sq];
                assert_eq!(transform_bb(1u64 << sq, m), via_table, "mode {m} sq {sq}");
            }
        }
    }
    #[test]
    fn all_eight_symmetries_are_distinct() {
        let bb = (1u64 << 0) | (1u64 << 3) | (1u64 << 24);
        let mut seen = std::collections::HashSet::new();
        for k in 0..8 {
            seen.insert(transform_bb(bb, k));
        }
        assert_eq!(seen.len(), 8);
    }
    #[test]
    fn every_symmetry_is_a_bijection_on_49_squares() {
        for k in 0..8 {
            let mut seen = std::collections::HashSet::new();
            for sq in 0..49 {
                let (x, y) = sym::<BOARD_N>(k, (sq % 7) as i32, (sq / 7) as i32);
                assert!((0..7).contains(&x) && (0..7).contains(&y), "k {k} sq {sq} out of range");
                seen.insert(y * 7 + x);
            }
            assert_eq!(seen.len(), 49, "k {k} is not a permutation");
        }
    }
    #[test]
    fn symmetries_compose_within_the_group() {
        // closure: any two symmetries composed equal some single symmetry
        let bb = (1u64 << 1) | (1u64 << 10) | (1u64 << 33);
        for a in 0..8 {
            for b in 0..8 {
                let ab = transform_bb(transform_bb(bb, a), b);
                assert!((0..8).any(|k| transform_bb(bb, k) == ab), "compose {a} then {b}");
            }
        }
    }
    #[test]
    fn identity_and_involution_spot_checks() {
        let bb = (1u64 << 5) | (1u64 << 17) | (1u64 << 40);
        assert_eq!(transform_bb(bb, 0), bb);
        // flips and the half-turn are involutions (quarter-turns 1 and 3 are not)
        for k in [2, 4, 5, 6, 7] {
            assert_eq!(transform_bb(transform_bb(bb, k), k), bb, "k {k} not an involution");
        }
    }
}
