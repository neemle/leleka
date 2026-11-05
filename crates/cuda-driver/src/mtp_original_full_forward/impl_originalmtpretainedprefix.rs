//! Moved out of the parent module by STRA-338: impl OriginalMtpRetainedPrefix, impl OriginalMtpRetainedFullWeights, impl TailLayout.

#[allow(unused_imports)]
use super::*;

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
        let result = Self {
            context,
            roles,
            embedding: PrefixEmbedding::Native(embedding),
        };
        result.validate_context(context)?;
        Ok(result)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        let extents = [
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
        for (i, b) in self.roles.iter().enumerate() {
            checked(c, b, extents[i])?;
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for prior in self.roles.iter().take(i) {
                let p = prior.handle.ok_or(Error::ContextPoisoned)?;
                if h.overlaps(b.bytes, p, prior.bytes)
                    && !(h.qwen_address() == p.qwen_address() && b.bytes == prior.bytes)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        match &self.embedding {
            PrefixEmbedding::Device { bank } => bank.validate_context(c),
            PrefixEmbedding::Native(e) => e.validate_context(c),
        }
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}
impl<'ctx> OriginalMtpRetainedFullWeights<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub fn retain(
        c: &'ctx Context<'ctx>,
        prefix: Rc<OriginalMtpRetainedPrefix<'ctx>>,
        roles: [Rc<DeviceBuffer<'ctx>>; 15],
        experts: Rc<DeviceBuffer<'ctx>>,
        head: Rc<DeviceBuffer<'ctx>>,
        head_kind: u32,
        vocab: usize,
        id_vocab: usize,
        subset: Option<(Rc<DeviceBuffer<'ctx>>, Rc<DeviceBuffer<'ctx>>)>,
        dispatch: NativeHeadDispatch,
    ) -> Result<Self> {
        prefix.validate_context(c)?;
        if vocab == 0
            || vocab > 262144
            || id_vocab == 0
            || id_vocab > 262144
            || !crate::native_head_supported(head_kind)
        {
            return Err(Error::InvalidProjectionShape);
        }
        for (i, b) in roles.iter().enumerate() {
            checked(c, b, FULL_EXTENTS[i])?;
        }
        checked(c, &experts, 512 * 1382400)?;
        checked(
            c,
            &head,
            crate::native_head_row_bytes(head_kind, 2560)?
                .checked_mul(vocab)
                .ok_or(Error::InvalidSize)?,
        )?;
        if let Some((forward, inverse)) = &subset {
            checked(c, forward, vocab * 4)?;
            checked(c, inverse, id_vocab * 4)?;
        } else if vocab != id_vocab {
            return Err(Error::InvalidProjectionShape);
        }
        let all = prefix
            .roles
            .iter()
            .chain(roles.iter())
            .chain([&experts, &head])
            .chain(subset.iter().flat_map(|(a, b)| [a, b]));
        let mut seen: Vec<&DeviceBuffer<'ctx>> = Vec::new();
        seen.try_reserve_exact(30)
            .map_err(|_| Error::HostAllocation)?;
        for b in all {
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for a in &seen {
                let ah = a.handle.ok_or(Error::ContextPoisoned)?;
                if h.overlaps(b.bytes, ah, a.bytes)
                    && !(h.qwen_address() == ah.qwen_address() && b.bytes == a.bytes)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
            seen.push(b);
        }
        Ok(Self {
            context: c,
            prefix,
            roles,
            experts,
            head,
            head_kind,
            vocab,
            id_vocab,
            subset,
            dispatch,
        })
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.prefix.validate_context(c)?;
        for (i, b) in self.roles.iter().enumerate() {
            checked(c, b, FULL_EXTENTS[i])?;
        }
        checked(c, &self.experts, 512 * 1382400)?;
        checked(
            c,
            &self.head,
            crate::native_head_row_bytes(self.head_kind, 2560)? * self.vocab,
        )?;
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
impl TailLayout {
    pub(super) fn new(vocab: usize, max_t: usize, coupled: bool) -> Result<Self> {
        let gu = 10 * 1280 * 4;
        let q80 = (10 * 20 * 34 + 15) & !15;
        let hs = (10 * 20 * 4 + 15) & !15;
        let xh = (80 * 4 + 15) & !15;
        // Scratch is literal Original whole-role carve, including shared unused Q8_K
        // area and legacy final GR BF16 branches, not an external partial Buffer view.
        let sizes = [
            49152,
            24576,
            24576,
            24576,
            10240,
            2048,
            40,
            40,
            40,
            102400,
            40,
            10240,
            80,
            44,
            16,
            2720,
            320,
            gu + q80 + 2 * hs + xh,
            640 * 4,
            640 * 4,
            16,
            640 * 2,
            4,
            5120,
            10240,
            40960,
            640,
            TAIL_FLAGS * 4,
            if coupled { 64 } else { 0 },
            if coupled { (4096 + max_t) * 4 } else { 0 },
            if coupled {
                vocab.div_ceil(4096) * 64 * 8
            } else {
                0
            },
            2 * max_t * 16,
            2 * max_t * 96,
            16,
            (max_t + 4) * 4,
            (max_t + 4) * 4,
        ];
        let mut offsets = [0; 36];
        let mut bytes = 0usize;
        for (i, n) in sizes.into_iter().enumerate() {
            offsets[i] = bytes;
            bytes = bytes.checked_add(aligned(n)?).ok_or(Error::InvalidSize)?;
        }
        bytes = bytes
            .checked_add(aligned(vocab * 4)?)
            .ok_or(Error::InvalidSize)?;
        Ok(Self {
            sizes,
            offsets,
            bytes,
        })
    }
}
