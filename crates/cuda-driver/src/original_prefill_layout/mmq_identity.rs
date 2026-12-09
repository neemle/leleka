//! Size of the identity row table of the prompt MMQ launches (ledger row U3).

use super::{Result, add, mul};

/// Widest column tile of the grouped MMQ launches (ggml `mul_mat_q_switch_J`: J = 8 .. 128 in steps of 8).
const MMQ_TILE_COLS_MAX: usize = 128;

/// Entries of the identity row table of the prompt MMQ launches: the `t * k` routed rows (`k` experts per token) plus
/// the margin that the stream-k fixup (`mul_mat_q_stream_k_fixup`) reads past them. It loads
/// `ids_dst[col_low + jt * J + j]` for a whole J-column tile before it compares the tile with the expert's rows, and a
/// tile runs to `ceil(max_rows / J) * J` with `max_rows <= t` (an expert takes at most one row per token), so the
/// table needs `roundup(t, J) + J` more entries for the widest J (upstream Strata `f225844d1`). The values past
/// `t * k` are never routed to: results are unchanged.
pub(super) fn mmq_identity_words(t: usize, k: usize) -> Result<usize> {
    let tile_rounded = add(t, MMQ_TILE_COLS_MAX - 1)? / MMQ_TILE_COLS_MAX * MMQ_TILE_COLS_MAX;
    add(add(mul(t, k)?, tile_rounded)?, MMQ_TILE_COLS_MAX)
}

#[cfg(test)]
mod mmq_identity_margin_tests {
    use super::*;

    #[test]
    fn the_identity_table_covers_every_index_the_stream_k_fixup_can_read() {
        for k in [8usize, 10] {
            for t in [1usize, 7, 127, 128, 129, 1000, 8192] {
                let words = mmq_identity_words(t, k).unwrap();
                // the last column tile of the widest J starts below t and ends at roundup(t, J); the table index adds
                // the experts' column offset, which is at most t * k - 1
                let last_read = t * k - 1 + t.div_ceil(MMQ_TILE_COLS_MAX) * MMQ_TILE_COLS_MAX;
                assert!(last_read < words, "t {t} k {k}: reads index {last_read}, table has {words} entries");
                assert!(words > t * k, "t {t} k {k}: no margin");
            }
        }
        assert!(mmq_identity_words(usize::MAX / 4, 10).is_err(), "a size that does not fit must fail, not wrap");
    }
}
