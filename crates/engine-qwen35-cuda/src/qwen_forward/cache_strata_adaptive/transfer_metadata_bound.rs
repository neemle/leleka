//! Functions: `transfer_metadata_bound`.
//! Split out of `cache_strata_adaptive` to keep its files under the line limit.

use super::{ADAPT_SWAPS, Transfer};

pub(in super::super) fn transfer_metadata_bound() -> usize {
    ADAPT_SWAPS * std::mem::size_of::<Transfer<'static>>()
}
