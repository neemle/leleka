//! Private child of scalar producer. Genuine Rc whole-buffer retention, never a
//! claim that caller bytes are valid model weights or source/finite authority.
use super::{
    Context, DeviceBuffer, EmbeddingKind, Error, OriginalMtpEmbedding, OriginalMtpPrefillWeights,
    OriginalMtpScalarWeights, Rc, Result, checked, combine,
};
/// Root's binding-authenticated adapter supplies the actual eleven model owners
/// and actual retained whole embedding owner, in Original record_forward order.
/// Captured graphs retain this bank; temporary MtpMatrixRef is insufficient.
pub struct OriginalMtpRetainedScalarWeights<'ctx> {
    context: &'ctx Context<'ctx>,
    roles: [Rc<DeviceBuffer<'ctx>>; 11],
    embedding: Rc<DeviceBuffer<'ctx>>,
    kind: RetainedEmbedding,
}
#[derive(Clone, Copy)]
enum RetainedEmbedding {
    Native { i: i32, row_bytes: usize, vocab: usize },
    Compressed { bits: i32, bias: i32, group: usize, vocab: usize, offsets: bool },
}
/// Byte extent of each of the eleven retained role owners, in Original record_forward order.
const ROLE_EXTENTS: [usize; 11] = [
    10240,
    2560 * 80 * 34,
    40960,
    2560 * 80 * 34,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
    512 * 80 * 34,
    512 * 80 * 34,
    1024,
    4 * 10240 * 2,
];
impl RetainedEmbedding {
    fn of(kind: &EmbeddingKind) -> Self {
        match kind {
            EmbeddingKind::Native { kind, row_bytes, vocab } => {
                Self::Native { i: *kind, row_bytes: *row_bytes, vocab: *vocab }
            }
            EmbeddingKind::Compressed { bits, bias, group, vocab, offsets, .. } => {
                Self::Compressed { bits: *bits, bias: *bias, group: *group, vocab: *vocab, offsets: *offsets }
            }
        }
    }
}
impl<'ctx> OriginalMtpRetainedScalarWeights<'ctx> {
    pub(super) fn prefix_context(&self) -> &'ctx Context<'ctx> {
        self.context
    }
    pub(super) fn prefix_roles(&self) -> [Rc<DeviceBuffer<'ctx>>; 11] {
        self.roles.clone()
    }
    pub fn retain(
        context: &'ctx Context<'ctx>,
        roles: [Rc<DeviceBuffer<'ctx>>; 11],
        embedding: Rc<DeviceBuffer<'ctx>>,
        descriptor: &OriginalMtpEmbedding<'_, '_>,
    ) -> Result<Self> {
        if !std::ptr::eq(descriptor.table, Rc::as_ref(&embedding)) {
            return Err(Error::InvalidProjectionShape);
        }
        Self::check_roles(context, &roles, &embedding)?;
        let kind = RetainedEmbedding::of(&descriptor.kind);
        Ok(Self { context, roles, embedding, kind })
    }
    fn check_roles(
        context: &Context<'_>,
        roles: &[Rc<DeviceBuffer<'ctx>>; 11],
        embedding: &Rc<DeviceBuffer<'ctx>>,
    ) -> Result<()> {
        for (i, b) in roles.iter().enumerate() {
            checked(context, b, ROLE_EXTENTS[i])?;
        }
        checked(context, embedding, embedding.bytes)?;
        Self::reject_role_alias(roles, embedding)
    }
    fn reject_role_alias(roles: &[Rc<DeviceBuffer<'ctx>>; 11], embedding: &Rc<DeviceBuffer<'ctx>>) -> Result<()> {
        for (i, b) in roles.iter().enumerate() {
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for a in roles.iter().take(i).chain(std::iter::once(embedding)) {
                let other = a.handle.ok_or(Error::ContextPoisoned)?;
                if h.overlaps(b.bytes, other, a.bytes)
                    && !(h.qwen_address() == other.qwen_address() && b.bytes == a.bytes)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + 12 * 2 * std::mem::size_of::<usize>()
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if c.is_poisoned() || c.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for (i, b) in self.roles.iter().enumerate() {
            checked(c, b, ROLE_EXTENTS[i])?;
        }
        checked(c, &self.embedding, self.embedding.bytes)?;
        Ok(())
    }
    pub(super) fn loans(
        &self,
        context: &Context<'_>,
    ) -> Result<(OriginalMtpScalarWeights<'_, 'ctx>, OriginalMtpEmbedding<'_, 'ctx>)> {
        self.validate_context(context)?;
        let r = &self.roles;
        let input = OriginalMtpPrefillWeights {
            embedding_norm: &r[0],
            embedding_fc: &r[1],
            hidden_norm: &r[2],
            hidden_fc: &r[3],
            gr_norm: &r[4],
            gr_down: &r[5],
            gr_up: &r[6],
            key: &r[7],
            value: &r[8],
            key_norm: &r[9],
        };
        let embedding = match self.kind {
            RetainedEmbedding::Native { i, row_bytes, vocab } => {
                OriginalMtpEmbedding::native(&self.embedding, i, row_bytes, vocab)?
            }
            RetainedEmbedding::Compressed { bits, bias, group, vocab, offsets } => OriginalMtpEmbedding::compressed(
                &self.embedding,
                crate::CompressedEmbedding { bits, bias, group, vocab, offsets },
            )?,
        };
        Ok((OriginalMtpScalarWeights { input, gr_inject: &r[10] }, embedding))
    }
    pub fn with_whole_loans<R>(
        &self,
        context: &Context<'_>,
        f: impl FnOnce(OriginalMtpScalarWeights<'_, 'ctx>, OriginalMtpEmbedding<'_, 'ctx>) -> Result<R>,
    ) -> Result<R> {
        let (weights, embedding) = self.loans(context)?;
        combine(f(weights, embedding), self.validate_context(context))
    }
}
