//! The query rows of the QSA index program, as the kernels of the active kernel set lay them out (STRA-414).
//!
//! `qsa_split_q` writes the query of a token as `LK_N_HEAD` heads of `LK_HEAD_DIM` floats one after the other, with no
//! gap between the tokens: 24 heads on Flash-Next (a row of 6144 floats), 16 heads on Qwen4-35B (a row of 4096). The
//! RMS, the rotary launch and the finiteness scan of that query must be sized by the same row; a Flash-Next row on
//! Qwen4 rotates the heads of the wrong token and scans words the kernels never wrote.

use leleka_model_profile::Dims;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct QueryRows {
    pub(super) heads: usize,
    pub(super) head_dim: usize,
}

impl QueryRows {
    pub(super) fn of(dims: Dims) -> Self {
        Self { heads: dims.heads, head_dim: dims.head_dim }
    }

    /// The floats of one token's query: the stride between two tokens.
    pub(super) fn row_words(self) -> usize {
        self.heads * self.head_dim
    }

    /// The floats of `tokens` queries.
    pub(super) fn words(self, tokens: usize) -> usize {
        tokens * self.row_words()
    }

    /// The (heads, head dimension, token stride) the RMS and rotary launches take.
    pub(super) fn norm_rope_shape(self) -> [i64; 3] {
        [self.heads as i64, self.head_dim as i64, self.row_words() as i64]
    }
}

#[cfg(test)]
mod tests {
    use super::QueryRows;
    use leleka_model_profile::{FLASH_NEXT, KERNEL_SETS, QWEN4_35B};

    /// The `LK_N_HEAD` values of the kernel header: the q4_lite branch first, the default (Flash-Next) branch second.
    fn header_heads() -> Vec<usize> {
        include_str!("../leleka_geometry.cuh")
            .lines()
            .filter_map(|line| line.strip_prefix("#define LK_N_HEAD "))
            .map(|value| value.trim().parse().expect("a head count"))
            .collect()
    }

    /// STRA-414: the index program launched 24 heads at a 6144-float stride and scanned `t * 6144` floats on
    /// Qwen4-35B, whose split kernel writes 16 heads at a 4096-float stride.
    #[test]
    fn a_row_is_the_heads_of_the_kernel_set_times_the_head_dimension() {
        let flash = QueryRows::of(FLASH_NEXT.geometry.dims());
        let qwen4 = QueryRows::of(QWEN4_35B.geometry.dims());
        assert_eq!(flash.norm_rope_shape(), [24, 256, 6144]);
        assert_eq!(qwen4.norm_rope_shape(), [16, 256, 4096]);
        assert_eq!(qwen4.words(3), 3 * 4096);
    }

    #[test]
    fn the_launch_stride_is_the_row_the_split_kernel_writes() {
        let heads = header_heads();
        assert_eq!(heads.len(), 2, "the header names the head count once per branch");
        assert_eq!(QueryRows::of(QWEN4_35B.geometry.dims()).row_words(), heads[0] * 256);
        assert_eq!(QueryRows::of(FLASH_NEXT.geometry.dims()).row_words(), heads[1] * 256);
    }

    #[test]
    fn no_kernel_set_has_a_row_wider_than_the_buffers_are_sized_for() {
        for set in KERNEL_SETS.iter() {
            assert!(QueryRows::of(set.geometry.dims()).row_words() <= 6144, "{}", set.id);
        }
    }
}
