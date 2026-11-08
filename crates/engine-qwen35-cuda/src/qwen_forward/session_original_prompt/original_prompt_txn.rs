//! Moved out of the parent module by STRA-338: impl OriginalPromptTxn.

#[allow(unused_imports)]
use super::*;

#[path = "original_prompt_txn/original_prompt_txn_begin.rs"]
mod original_prompt_txn_begin;
#[path = "original_prompt_txn/original_prompt_txn_prior_and_abort.rs"]
mod original_prompt_txn_prior_and_abort;
#[path = "original_prompt_txn/original_prompt_txn_publish.rs"]
mod original_prompt_txn_publish;
