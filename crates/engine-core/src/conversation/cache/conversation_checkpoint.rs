//! Byte accounting of a saved checkpoint and of a layer's K/V buffers, the reuse bookkeeping for retained K/V, and
//! the `ParkedConversation` view of a host-memory `SavedConversation` (live and checkpoint keys, steering, size).

use super::{
    CheckpointKey, ConversationBuffer, ConversationCheckpoint, ConversationImageKey, ConversationKv,
    ConversationKvReuse, ParkedConversation, SavedConversation, size_of,
};

impl ConversationCheckpoint {
    pub fn bytes(&self) -> usize {
        let mut n = self.ids.capacity() * size_of::<i32>()
            + self.imgs.capacity() * size_of::<ConversationImageKey>()
            + self.gdn.capacity()
            + self.ple.capacity()
            + self.tails.capacity()
            + self.dead.capacity()
            + self.block_pos.capacity()
            + self.stage_parts.capacity() * size_of::<ConversationCheckpoint>();
        for part in &self.stage_parts {
            n += part.bytes();
        }
        n
    }
}

impl ConversationKv {
    pub fn bytes(&self) -> usize {
        self.k.bytes() + self.v.bytes() + self.k_scale.bytes() + self.v_scale.bytes() + self.pooled.bytes()
    }

    pub fn buffers(&self) -> [&ConversationBuffer; 5] {
        [&self.k, &self.v, &self.k_scale, &self.v_scale, &self.pooled]
    }

    pub fn buffers_mut(&mut self) -> [&mut ConversationBuffer; 5] {
        [&mut self.k, &mut self.v, &mut self.k_scale, &mut self.v_scale, &mut self.pooled]
    }
}

impl ConversationKvReuse {
    pub fn bytes(&self) -> usize {
        let mut n = self.kv.capacity() * size_of::<ConversationKv>();
        for layer in &self.kv {
            n += layer.bytes();
        }
        n
    }
}

impl Default for SavedConversation {
    fn default() -> Self {
        Self {
            geometry: [0; 18],
            layer_lo: 0,
            layer_hi: 0,
            live: ConversationCheckpoint::default(),
            checkpoints: Vec::new(),
            kv: Vec::new(),
            cvec: true,
        }
    }
}

impl SavedConversation {
    pub fn bytes(&self) -> usize {
        let mut n = self.live.bytes()
            + self.checkpoints.capacity() * size_of::<ConversationCheckpoint>()
            + self.kv.capacity() * size_of::<ConversationKv>();
        for checkpoint in &self.checkpoints {
            n += checkpoint.bytes();
        }
        for layer in &self.kv {
            n += layer.bytes();
        }
        n
    }
}

impl ParkedConversation for SavedConversation {
    fn live_ids(&self) -> &[i32] {
        &self.live.ids
    }
    fn live_images(&self) -> &[ConversationImageKey] {
        &self.live.imgs
    }
    fn checkpoint_keys(&self) -> Vec<CheckpointKey<'_>> {
        self.checkpoints.iter().map(|c| CheckpointKey { ids: &c.ids, imgs: &c.imgs }).collect()
    }
    fn cvec(&self) -> bool {
        self.cvec
    }
    fn bytes(&self) -> usize {
        SavedConversation::bytes(self)
    }
}

/// Length of the reusable prefix of `prompt` held by a saved point, or 0.
/// The last prompt token always starts the next verify window, so a point at
/// least as long as the prompt never matches. Images wholly inside the point
/// must match one for one; images past it are irrelevant.
pub fn prefix_len<T>(ids: &[i32], imgs: &[ConversationImageKey], prompt: &[T], images: &[ConversationImageKey]) -> i64
where
    T: Copy,
    i64: From<T>,
{
    let n = ids.len();
    if n == 0
        || n >= prompt.len()
        || !ids.iter().zip(prompt).all(|(&id, &token)| <i64 as From<i32>>::from(id) == <i64 as From<T>>::from(token))
    {
        return 0;
    }
    if images_match(imgs, images, n) { n as i64 } else { 0 }
}

/// The images that start inside the first `n` tokens are the saved point's own, one for one; images past it are
/// irrelevant.
fn images_match(imgs: &[ConversationImageKey], images: &[ConversationImageKey], n: usize) -> bool {
    let mut j = 0;
    for image in images {
        if image.start >= n as i64 {
            continue;
        }
        if j == imgs.len() || imgs[j] != *image {
            return false;
        }
        j += 1;
    }
    j == imgs.len()
}

/// [`prefix_len`] over a [`ConversationCheckpoint`] (`conversation_prefix`).
pub fn conversation_prefix<T>(checkpoint: &ConversationCheckpoint, prompt: &[T], images: &[ConversationImageKey]) -> i64
where
    T: Copy,
    i64: From<T>,
{
    prefix_len(&checkpoint.ids, &checkpoint.imgs, prompt, images)
}
