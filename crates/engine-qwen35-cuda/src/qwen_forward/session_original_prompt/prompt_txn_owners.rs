//! The owners and inputs a prompt transaction is published, aborted or imported with, grouped by meaning.

use super::draft::{OriginalDraftCheckpoint, OriginalDraftSession};
use super::*;

/// The model binding and the dense weight cache a prompt transaction validates and restores against.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptWeights<'a, 'driver> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) dense: &'a DenseWeightCache<'driver>,
}

/// The draft session of a prompt transaction and the checkpoint a failed prompt restores it to.
pub(in crate::qwen_forward) struct DraftRollback<'a, 'driver> {
    pub(in crate::qwen_forward) draft: &'a mut OriginalDraftSession<'driver>,
    pub(in crate::qwen_forward) prior: &'a OriginalDraftCheckpoint,
}

/// The final device rows, the pending draft K/V and the sampled token a prompt publication commits together.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct PromptPublication<'a> {
    pub(in crate::qwen_forward) completed: &'a crate::qwen_forward::prompt_device_rows::PromptDeviceFinal,
    pub(in crate::qwen_forward) draft_kv: &'a crate::qwen_forward::prompt_device_rows::OriginalDraftKvPending,
    pub(in crate::qwen_forward) sample: &'a crate::qwen_forward::output::OriginalPromptSample,
}
