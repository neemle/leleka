//! Moved out of the parent module by STRA-338: fn transfer_metadata_bound.

#[allow(unused_imports)]
use super::*;


pub(in super::super) fn transfer_metadata_bound() -> usize {
    ADAPT_SWAPS * std::mem::size_of::<Transfer<'static>>()
}
