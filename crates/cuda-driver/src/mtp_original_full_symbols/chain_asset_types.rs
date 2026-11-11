//! Moved out of the parent module by STRA-338: CHAIN_ASSET, DAILY_ASSET, DAILY_CHUNK, DAILY_MERGE_V2, CHAIN_QSA_CHUNK,
//! CHAIN_QSA_MERGE_N ....

#[allow(unused_imports)]
use super::*;

/// Index of the chain module in `ASSETS` (absent from the loaded modules unless `LELEKA_CHAIN` selects `mtp` or
/// `head`).
pub(in super::super) const CHAIN_ASSET: usize = 21;
/// Index of the sm_120 attention module (loaded only with `LELEKA_SM120_ATTN_DAILY_MTP=1`; it brings the chain slot
/// with it so the indices stay fixed).
pub(in super::super) const DAILY_ASSET: usize = 22;
pub(in super::super) const DAILY_CHUNK: usize = 0;
pub(in super::super) const DAILY_MERGE_V2: usize = 1;
pub(in super::super) const CHAIN_QSA_CHUNK: usize = 0;
pub(in super::super) const CHAIN_QSA_MERGE_N: usize = 1;
pub(in super::super) const CHAIN_SAMPLER_GREEDY: usize = 2;
pub(in super::super) const CHAIN_ROW_TOP_PROB: usize = 3;
