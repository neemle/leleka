//! Moved out of the parent module by STRA-338: impl Context (3).

#[allow(unused_imports)]
use super::*;



impl Context<'_> {

    pub(in super::super) fn kar_ple_call(
        &self,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
        value: u32,
    ) -> Result<()> {
        let (asset, layout, handles) = admission(
            self,
            buffers,
            Admission {
                operation,
                layout: qwen_ffi::kar_ple_layout(operation, value),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(operation, layout, handles, 0.0),
        )
    }

    /// Fixed experimental PLE row-cache scatter. Missing qualification refuses
    /// before native mutation. Zero misses must skip this call.
    pub fn kar_ple_scatter(
        &self,
        cache: &mut DeviceBuffer<'_>,
        updates: &DeviceBuffer<'_>,
        count: u32,
    ) -> Result<()> {
        self.kar_ple_call(Operation::KarPleScatter, &[cache, updates], count)
    }

    /// Decode exactly sixteen fixed L2 PLE rows. Partition count is derived
    /// from the exact four-FP16 book extent; the producer validates row data.
    pub fn kar_ple_decode(
        &self,
        cache: &DeviceBuffer<'_>,
        slots: &DeviceBuffer<'_>,
        books: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        if !books.bytes.is_multiple_of(8) {
            return Err(Error::InvalidQwenShape);
        }
        let parts = u32::try_from(books.bytes / 8).map_err(|_| Error::InvalidQwenShape)?;
        self.kar_ple_call(
            Operation::KarPleDecode,
            &[cache, slots, books, output],
            parts,
        )
    }

    pub(in super::super) fn qsa_call(
        &self,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
        value: u32,
    ) -> Result<()> {
        // These four fixed kernels bake the identity RoPE (a private theta word, no scaling arguments); the
        // committed assets cannot rotate a scaled context, so a scaled serving context must never reach them.
        if matches!(
            operation,
            Operation::QsaRopeQ
                | Operation::QsaRopeK
                | Operation::QsaRopeIndexQ
                | Operation::QsaIndexAppend
        ) && crate::serving_context::serving_context().rope_is_scaled()
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let (asset, layout, handles) = admission(
            self,
            buffers,
            Admission {
                operation,
                layout: qwen_ffi::qsa_layout(operation, value),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(operation, layout, handles, 0.0),
        )
    }

    /// Closed QSA split q gate; unqualified assets refuse before mutation.
    pub fn qsa_split_q_gate(
        &self,
        full: &DeviceBuffer<'_>,
        query: &mut DeviceBuffer<'_>,
        gate: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaSplit, &[full, query, gate], 0.0, false)
    }

    /// Closed QSA norm q; unqualified assets refuse before mutation.
    pub fn qsa_norm_q(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaNormQ, &[input, gamma, output], 0.0, false)
    }

    /// Closed QSA norm k; unqualified assets refuse before mutation.
    pub fn qsa_norm_k(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaNormK, &[input, gamma, output], 0.0, false)
    }

    /// Closed QSA norm index q; unqualified assets refuse before mutation.
    pub fn qsa_norm_index_q(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::QsaNormIndexQ,
            &[input, gamma, output],
            0.0,
            false,
        )
    }

    /// Closed QSA rope q; unqualified assets refuse before mutation.
    pub fn qsa_rope_q(
        &self,
        input: &DeviceBuffer<'_>,
        position: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qsa_call(Operation::QsaRopeQ, &[input, output], position)
    }

    /// Closed QSA rope k; unqualified assets refuse before mutation.
    pub fn qsa_rope_k(
        &self,
        input: &DeviceBuffer<'_>,
        position: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qsa_call(Operation::QsaRopeK, &[input, output], position)
    }

    /// Closed QSA rope index q; unqualified assets refuse before mutation.
    pub fn qsa_rope_index_q(
        &self,
        input: &DeviceBuffer<'_>,
        position: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qsa_call(Operation::QsaRopeIndexQ, &[input, output], position)
    }

    /// Closed QSA index append; unqualified assets refuse before mutation.
    pub fn qsa_index_append(
        &self,
        raw: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        prior: &DeviceBuffer<'_>,
        next: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        self.qsa_call(
            Operation::QsaIndexAppend,
            &[raw, gamma, prior, next],
            position,
        )
    }

    /// Closed QSA pack kv; unqualified assets refuse before mutation.
    pub fn qsa_pack_kv(
        &self,
        key: &DeviceBuffer<'_>,
        value: &DeviceBuffer<'_>,
        packed_key: &mut DeviceBuffer<'_>,
        packed_value: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::QsaPackKv,
            &[key, value, packed_key, packed_value],
            0.0,
            false,
        )
    }

    /// Closed QSA block scores; unqualified assets refuse before mutation.
    pub fn qsa_block_scores(
        &self,
        pooled: &DeviceBuffer<'_>,
        dead: &DeviceBuffer<'_>,
        index_query: &DeviceBuffer<'_>,
        scores: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        self.qsa_call(
            Operation::QsaBlockScores,
            &[pooled, dead, index_query, scores],
            position,
        )
    }

    /// Score only the exact initialized prefix of a bounded pooled-key owner.
    /// The original operation admission still checks shapes, context, aliases,
    /// qualification and budget. The scoped view never owns or frees memory.
    pub fn qsa_block_scores_prefix(
        &self,
        pooled: &DeviceBuffer<'_>,
        dead: &DeviceBuffer<'_>,
        index_query: &DeviceBuffer<'_>,
        scores: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        let layout = qwen_ffi::qsa_layout(Operation::QsaBlockScores, position)?;
        let bytes = layout.bytes[0];
        if bytes == 0 || bytes > pooled.bytes {
            return Err(Error::InvalidQwenShape);
        }
        let view = std::mem::ManuallyDrop::new(DeviceBuffer {
            context: pooled.context,
            handle: pooled.handle,
            bytes,
            _thread: std::marker::PhantomData,
            borrowed: false,
        });
        self.qsa_block_scores(&view, dead, index_query, scores, position)
    }
}
