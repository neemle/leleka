//! The operand groups the assembly of the full MTP draft owner takes.
use super::{Context, ModelBinding, OriginalMtpRequest, OriginalNativeOutput, OriginalPromptEmbedding, QwenSession};
use std::path::Path;

/// The target model and session an MTP draft is attached to, with the device context both live on.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct DraftAttachmentTarget<'a, 'ctx> {
    pub(in crate::qwen_forward) binding: &'a ModelBinding,
    pub(in crate::qwen_forward) session: &'a QwenSession<'ctx>,
    pub(in crate::qwen_forward) context: &'ctx Context<'ctx>,
}

/// The target-side tables the draft layer reads: the prompt embedding and the native output head.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct DraftAttachmentTables<'a, 'ctx> {
    pub(in crate::qwen_forward) embedding: &'a OriginalPromptEmbedding<'ctx>,
    pub(in crate::qwen_forward) output: &'a OriginalNativeOutput<'ctx>,
}

/// What `MtpDrafter::load` receives from an RT directory: the request and the directory it is read from.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct RtMtpLoad<'a> {
    pub(in crate::qwen_forward) request: &'a OriginalMtpRequest,
    pub(in crate::qwen_forward) directory: &'a Path,
}
