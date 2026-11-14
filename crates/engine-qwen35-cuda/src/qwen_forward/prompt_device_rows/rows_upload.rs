//! What device initialization of the prompt rows uploads from.
use super::OriginalPromptRows;

/// The arena lease the rows of a chunk live in and the optional chunk-wide staged input (embedding rows and PLE
/// updates) they are initialized from; `None` means the per-token host rows are uploaded instead.
pub(in crate::qwen_forward) struct RowsUpload<'stage, 'arena, 'loan, 'ctx> {
    pub(in crate::qwen_forward) lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
    pub(in crate::qwen_forward) stage: Option<leleka_cuda_driver::PromptInputStage<'stage, 'ctx>>,
}
