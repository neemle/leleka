//! The two target origins a verified-window draft transition is checked against.
use super::TargetStepOrigin;

/// The target origin before a verified window and the origin it moves to: the committed one, or for a draft launched
/// while the commit is still enqueued the prospective one. The independent MTP ring is anchored at `before`.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct WindowOrigins<'a> {
    pub(in crate::qwen_forward) before: &'a TargetStepOrigin,
    pub(in crate::qwen_forward) after: &'a TargetStepOrigin,
}
