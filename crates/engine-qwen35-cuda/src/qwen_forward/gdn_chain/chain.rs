//! Moved out of the parent module by STRA-338: impl Chain.

#[allow(unused_imports)]
use super::*;

#[path = "chain/chain_construction_and_buffers.rs"]
mod chain_construction_and_buffers;
#[path = "chain/chain_projection_convolution.rs"]
mod chain_projection_convolution;
#[path = "chain/chain_readout_and_finish.rs"]
mod chain_readout_and_finish;
#[path = "chain/chain_row_queue.rs"]
mod chain_row_queue;
