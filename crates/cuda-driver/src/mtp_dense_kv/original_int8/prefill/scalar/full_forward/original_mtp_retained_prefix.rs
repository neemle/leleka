//! Retained model weights of the MTP draft: the prefix roles and embedding (OriginalMtpRetainedPrefix) and the full
//! set with draft head and optional vocab subset (OriginalMtpRetainedFullWeights), with extent and disjointness checks.

use super::{
    BufferHandle, Context, DeviceBuffer, DraftShape, Error, FullForwardHead, OriginalMtpNativeEmbedding,
    OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix, OriginalMtpRetainedScalarWeights, PrefixEmbedding, Rc,
    Result, TAIL_FLAGS, TailLayout, aligned, checked, full_extents, role_extents,
};

impl<'ctx> OriginalMtpRetainedPrefix<'ctx> {
    pub fn from_scalar(bank: Rc<OriginalMtpRetainedScalarWeights<'ctx>>) -> Result<Self> {
        bank.validate_context(bank.prefix_context())?;
        Ok(Self {
            context: bank.prefix_context(),
            roles: bank.prefix_roles(),
            embedding: PrefixEmbedding::Device { bank },
        })
    }
    pub fn native(
        context: &'ctx Context<'ctx>,
        roles: [Rc<DeviceBuffer<'ctx>>; 11],
        embedding: OriginalMtpNativeEmbedding<'ctx>,
    ) -> Result<Self> {
        embedding.validate_context(context)?;
        let result = Self { context, roles, embedding: PrefixEmbedding::Native(embedding) };
        result.validate_context(context)?;
        Ok(result)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.check_roles(c)?;
        match &self.embedding {
            PrefixEmbedding::Device { bank } => bank.validate_context(c),
            PrefixEmbedding::Native(e) => e.validate_context(c),
        }
    }
    fn check_roles(&self, c: &Context<'_>) -> Result<()> {
        let extents = role_extents(&c.serving().draft_shape());
        for (i, b) in self.roles.iter().enumerate() {
            checked(c, b, extents[i])?;
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for prior in self.roles.iter().take(i) {
                let p = prior.handle.ok_or(Error::ContextPoisoned)?;
                if partial_overlap(h, b, p, prior) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}
impl<'ctx> OriginalMtpRetainedFullWeights<'ctx> {
    pub fn retain(
        c: &'ctx Context<'ctx>,
        prefix: Rc<OriginalMtpRetainedPrefix<'ctx>>,
        roles: [Rc<DeviceBuffer<'ctx>>; 15],
        experts: Rc<DeviceBuffer<'ctx>>,
        head: FullForwardHead<'ctx>,
    ) -> Result<Self> {
        let FullForwardHead { weights: head, kind: head_kind, rows: vocab, id_vocabulary: id_vocab, subset, dispatch } =
            head;
        prefix.validate_context(c)?;
        if vocab == 0
            || vocab > 262144
            || id_vocab == 0
            || id_vocab > 262144
            || !crate::native_head_supported(head_kind)
        {
            return Err(Error::InvalidProjectionShape);
        }
        check_full_extents(c, (&roles, &experts, &head), (head_kind, vocab, id_vocab), &subset)?;
        check_full_disjoint(&prefix, (&roles, &experts, &head), &subset)?;
        Ok(Self { context: c, prefix, roles, experts, head, head_kind, vocab, id_vocab, subset, dispatch })
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.prefix.validate_context(c)?;
        let shape = c.serving().draft_shape();
        for (b, extent) in self.roles.iter().zip(full_extents(&shape)) {
            checked(c, b, extent)?;
        }
        checked(c, &self.experts, shape.expert_bank_bytes())?;
        checked(c, &self.head, crate::native_head_row_bytes(self.head_kind, shape.n)? * self.vocab)?;
        Ok(())
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + 19 * 2 * std::mem::size_of::<usize>()
    }
    /// Rows of the retained draft head: the subset width, else the vocabulary.
    pub fn head_rows(&self) -> usize {
        self.vocab
    }
    /// Token-id vocabulary the draft ids index (`n_vocab_`).
    pub fn id_vocabulary(&self) -> usize {
        self.id_vocab
    }
    /// Width of the retained draft-vocab subset, when one is bound.
    pub fn subset_rows(&self) -> Option<usize> {
        self.subset.as_ref().map(|_| self.vocab)
    }
}
/// An overlap that is not an exact alias (same address and size): shared roles are allowed, partial overlaps not.
fn partial_overlap(h: BufferHandle, b: &DeviceBuffer<'_>, other: BufferHandle, prior: &DeviceBuffer<'_>) -> bool {
    h.overlaps(b.bytes, other, prior.bytes) && !(h.qwen_address() == other.qwen_address() && b.bytes == prior.bytes)
}
type FullBuffers<'a, 'ctx> = (&'a [Rc<DeviceBuffer<'ctx>>; 15], &'a Rc<DeviceBuffer<'ctx>>, &'a Rc<DeviceBuffer<'ctx>>);
type FullSubset<'ctx> = Option<(Rc<DeviceBuffer<'ctx>>, Rc<DeviceBuffer<'ctx>>)>;
fn check_full_extents(
    c: &Context<'_>,
    (roles, experts, head): FullBuffers<'_, '_>,
    (head_kind, vocab, id_vocab): (u32, usize, usize),
    subset: &FullSubset<'_>,
) -> Result<()> {
    let shape = c.serving().draft_shape();
    for (b, extent) in roles.iter().zip(full_extents(&shape)) {
        checked(c, b, extent)?;
    }
    checked(c, experts, shape.expert_bank_bytes())?;
    let head_bytes = crate::native_head_row_bytes(head_kind, shape.n)?.checked_mul(vocab).ok_or(Error::InvalidSize)?;
    checked(c, head, head_bytes)?;
    check_subset_extents(c, (vocab, id_vocab), subset)
}
/// The draft-vocab subset maps `vocab` forward and `id_vocab` inverse entries; without one the sizes must agree.
fn check_subset_extents(c: &Context<'_>, (vocab, id_vocab): (usize, usize), subset: &FullSubset<'_>) -> Result<()> {
    if let Some((forward, inverse)) = subset {
        checked(c, forward, vocab * 4)?;
        checked(c, inverse, id_vocab * 4)?;
    } else if vocab != id_vocab {
        return Err(Error::InvalidProjectionShape);
    }
    Ok(())
}
fn check_full_disjoint<'ctx>(
    prefix: &OriginalMtpRetainedPrefix<'ctx>,
    (roles, experts, head): FullBuffers<'_, 'ctx>,
    subset: &FullSubset<'ctx>,
) -> Result<()> {
    let all =
        prefix.roles.iter().chain(roles.iter()).chain([experts, head]).chain(subset.iter().flat_map(|(a, b)| [a, b]));
    let mut seen: Vec<&DeviceBuffer<'ctx>> = Vec::new();
    seen.try_reserve_exact(30).map_err(|_| Error::HostAllocation)?;
    for b in all {
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        for a in &seen {
            let ah = a.handle.ok_or(Error::ContextPoisoned)?;
            if partial_overlap(h, b, ah, a) {
                return Err(Error::OutputAliasesInput);
            }
        }
        seen.push(b);
    }
    Ok(())
}
/// The first 28 whole-role sizes, which do not depend on the vocabulary, the window or the coupled mode.
fn tail_fixed_sizes(shape: &DraftShape) -> [usize; 28] {
    let mut sizes = [0; 28];
    sizes[..14].copy_from_slice(&tail_attention_and_routing_sizes(shape));
    sizes[14..].copy_from_slice(&tail_expert_and_hyper_connection_sizes(shape));
    sizes
}
/// The query, attention, router and expert-output roles of the tail.
fn tail_attention_and_routing_sizes(shape: &DraftShape) -> [usize; 14] {
    let (n, used) = (shape.n, shape.experts_used);
    let attention = 4 * shape.attention_width();
    [
        4 * shape.query_rows(),
        attention,
        attention,
        attention,
        4 * n,
        4 * shape.experts,
        4 * used,
        4 * used,
        4 * used,
        4 * used * n,
        4 * used,
        4 * n,
        8 * used,
        4 * (used + 1),
    ]
}
/// The S2 scratch: the gate and up rows of the selected experts, their requantized hidden rows with the sums, and
/// the input block scales, each part 16-byte aligned.
fn tail_hit_scratch_bytes(shape: &DraftShape) -> usize {
    let hidden_blocks = shape.experts_used * (shape.ff / 32);
    let align16 = |bytes: usize| (bytes + 15) & !15;
    shape.experts_used * 2 * shape.ff * 4
        + align16(hidden_blocks * 34)
        + 2 * align16(hidden_blocks * 4)
        + align16(shape.n / 32 * 4)
}
/// The input quantization, S2 scratch, shared expert and hyper-connection roles of the tail.
fn tail_expert_and_hyper_connection_sizes(shape: &DraftShape) -> [usize; 14] {
    let (n, shared) = (shape.n, shape.shared_ff);
    [
        16,
        n / 32 * 34,
        n / 32 * 4,
        tail_hit_scratch_bytes(shape),
        shared * 4,
        shared * 4,
        16,
        shared * 2,
        4,
        2 * n,
        4 * n,
        4 * shape.hc_width(),
        2 * shape.hc_lr,
        TAIL_FLAGS * 4,
    ]
}
impl TailLayout {
    pub(super) fn new(shape: &DraftShape, vocab: usize, max_t: usize, coupled: bool) -> Result<Self> {
        // Scratch is literal Original whole-role carve, including shared unused Q8_K
        // area and legacy final GR BF16 branches, not an external partial Buffer view.
        let mut sizes = [0; 36];
        sizes[..28].copy_from_slice(&tail_fixed_sizes(shape));
        sizes[28..].copy_from_slice(&[
            if coupled { 64 } else { 0 },
            if coupled { (4096 + max_t) * 4 } else { 0 },
            if coupled { vocab.div_ceil(4096) * 64 * 8 } else { 0 },
            2 * max_t * 16,
            2 * max_t * 96,
            16,
            (max_t + 4) * 4,
            (max_t + 4) * 4,
        ]);
        let mut offsets = [0; 36];
        let mut bytes = 0usize;
        for (i, n) in sizes.into_iter().enumerate() {
            offsets[i] = bytes;
            bytes = bytes.checked_add(aligned(n)?).ok_or(Error::InvalidSize)?;
        }
        bytes = bytes.checked_add(aligned(vocab * 4)?).ok_or(Error::InvalidSize)?;
        Ok(Self { sizes, offsets, bytes })
    }
}
