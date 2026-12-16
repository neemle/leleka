//! The host metadata bound of one adaptive round: the swap count times the size of a transfer record.

use super::{ADAPT_SWAPS, Transfer};

pub(in super::super) fn transfer_metadata_bound() -> usize {
    ADAPT_SWAPS * std::mem::size_of::<Transfer<'static>>()
}
