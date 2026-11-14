//! Default `ConversationOptions` and the prompt-prefix helpers the manager uses: picture positions below a limit,
//! the "saved point is a prefix of the request" test, and the classification of allocation failures.

use super::{ConvError, ConversationImageKey, ConversationOptions};

impl Default for ConversationOptions {
    fn default() -> Self {
        Self {
            prompt_cache: 6,
            prompt_cache_every: 16384,
            conversation_cache_bytes: 0, // opt in: host RAM for independent conversations
            conversation_cache_slots: 4,
            conversation_cache_min_free_bytes: 2560 * 1024 * 1024,
            incremental_capture: true,
            reread_checkpoints: false,
        }
    }
}

/// Prompt positions of the pictures below `limit` (`imgs_below`).
pub fn images_below(all: &[ConversationImageKey], limit: usize) -> Vec<ConversationImageKey> {
    all.iter().filter(|key| key.start < limit as i64).copied().collect()
}

/// The saved point `pre` (tokens and pictures) is exactly the start of
/// `ids`, and at most `ids.len() - 1` long: the last token always starts the
/// first verify window.
pub fn starts_with(
    pre: &[i32],
    pre_imgs: &[ConversationImageKey],
    ids: &[i32],
    req_imgs: &[ConversationImageKey],
) -> bool {
    let l = pre.len();
    if l < 1 || l + 1 > ids.len() || ids[..l] != *pre {
        return false;
    }
    images_below(req_imgs, l) == pre_imgs
}

pub(super) fn is_allocation(error: &ConvError) -> bool {
    error.0.ends_with("allocation failed")
}
