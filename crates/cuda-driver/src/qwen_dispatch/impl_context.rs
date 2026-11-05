//! Moved out of the parent module by STRA-338: impl Context.

#[allow(unused_imports)]
use super::*;


impl Context<'_> {
    /// Source-defined fixed 2560-value embedding RMS normalization. The
    /// producer validates finite semantic output after completed dispatch.
    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_attention_down(
        &self,
        r: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        down: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        lo: &mut DeviceBuffer<'_>,
        rs: &mut DeviceBuffer<'_>,
        injout: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrAttentionDown,
            &[r, norm, down, inject, lo, rs, injout],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_attention_up(
        &self,
        r: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        lo: &DeviceBuffer<'_>,
        rs: &DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrAttentionUp,
            &[r, norm, up, lo, rs, mixed],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_mlp_down(
        &self,
        r: &DeviceBuffer<'_>,
        bo: &DeviceBuffer<'_>,
        inj: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        down: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        lo: &mut DeviceBuffer<'_>,
        rs: &mut DeviceBuffer<'_>,
        injout: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrMlpDown,
            &[r, bo, inj, norm, down, inject, lo, rs, injout],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_gr_mlp_up(
        &self,
        r: &DeviceBuffer<'_>,
        bo: &DeviceBuffer<'_>,
        inj: &DeviceBuffer<'_>,
        norm: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        lo: &DeviceBuffer<'_>,
        rs: &DeviceBuffer<'_>,
        rout: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpGrMlpUp,
            &[r, bo, inj, norm, up, lo, rs, rout, mixed],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_quantize_scaled_2560(
        &self,
        input: &DeviceBuffer<'_>,
        q: &mut DeviceBuffer<'_>,
        scales: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpQuant2560, &[input, q, scales], 0.0, false)
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_quantize_scaled_640(
        &self,
        input: &DeviceBuffer<'_>,
        q: &mut DeviceBuffer<'_>,
        scales: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpQuant640, &[input, q, scales], 0.0, false)
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_s2_gate_up_tile(
        &self,
        codes: &DeviceBuffer<'_>,
        halfscales: &DeviceBuffer<'_>,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpS2GateUp,
            &[codes, halfscales, q, xscales, out],
            0.0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_s2_down_tile(
        &self,
        codes: &DeviceBuffer<'_>,
        halfscales: &DeviceBuffer<'_>,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpS2Down,
            &[codes, halfscales, q, xscales, out],
            0.0,
            false,
        )
    }

    /// Original512-expert S2 bank; exactly640 gate then640 up results.
    /// No row/plane slices or caller geometry are exposed.
    pub fn mtp_s2_gate_up_full(
        &self,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.mtp_s2_full_call(Operation::MtpS2GateUpFull, bank, expert, q, xscales, out)
    }

    /// Original512-expert S2 bank; exactly2560 down results.
    pub fn mtp_s2_down_full(
        &self,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.mtp_s2_full_call(Operation::MtpS2DownFull, bank, expert, q, xscales, out)
    }

    #[allow(clippy::too_many_arguments)] // Two closed source ABIs, no caller geometry.
    pub(super) fn mtp_s2_full_call(
        &self,
        operation: Operation,
        bank: &DeviceBuffer<'_>,
        expert: u32,
        q: &DeviceBuffer<'_>,
        xscales: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let layout = qwen_ffi::mtp_s2_full_layout(operation, expert)?;
        let (asset, layout, handles) = admission(
            self,
            &[bank, q, xscales, out],
            Admission {
                operation,
                layout: Ok(layout),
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

    #[allow(clippy::too_many_arguments)] // Fixed source ABI operands, not caller selected geometry.
    pub fn mtp_swiglu_640(
        &self,
        gateup: &DeviceBuffer<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MtpS2Swiglu, &[gateup, out], 0.0, false)
    }
    pub fn mtp_embedding_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpEmbeddingNorm,
            &[input, gamma, output],
            0.0,
            false,
        )
    }
    /// Normalize all four hidden streams together over exactly 10240 values.
    pub fn mtp_hidden_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpHiddenNorm,
            &[input, gamma, output],
            0.0,
            false,
        )
    }
    /// Add the normalized embedding independently to each hidden stream.
    pub fn mtp_broadcast_f32(
        &self,
        hidden: &DeviceBuffer<'_>,
        embedding: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MtpBroadcast,
            &[hidden, embedding, output],
            0.0,
            false,
        )
    }

    /// Closed causal dense MTP attention, FP16 cell-major K/V in ascending
    /// window order. Position determines width; scratch and launch dimensions
    /// are internal. Completion is distinct from producer finite publication.
    pub fn mtp_dense_attend_f16(
        &self,
        query: &DeviceBuffer<'_>,
        keys: &DeviceBuffer<'_>,
        values: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        let chunk_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, position)?;
        let merge_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseMerge, position)?;
        let chunk_asset =
            qwen_ffi::asset(Operation::MtpDenseChunk).ok_or(Error::UnsupportedQwenOperation)?;
        let merge_asset =
            qwen_ffi::asset(Operation::MtpDenseMerge).ok_or(Error::UnsupportedQwenOperation)?;
        chunk_asset.validate(Operation::MtpDenseChunk)?;
        merge_asset.validate(Operation::MtpDenseMerge)?;
        if self.poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let inputs = [query, keys, values, &*output];
        let expected = [
            chunk_layout.bytes[0],
            chunk_layout.bytes[1],
            chunk_layout.bytes[2],
            merge_layout.bytes[3],
        ];
        for (i, buffer) in inputs.iter().enumerate() {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != expected[i] {
                return Err(Error::InvalidQwenShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle
                .validate_projection_extent(expected[i], if i < 3 { 16 } else { 4 })
                .map_err(|_| Error::InvalidQwenShape)?;
            for other in inputs.iter().take(i) {
                if handle.overlaps(
                    buffer.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let scratch = chunk_layout.bytes[3..6]
            .iter()
            .try_fold(256usize, |sum, size| sum.checked_add(*size))
            .ok_or(Error::InvalidQwenShape)?;
        if self
            .allocated
            .get()
            .checked_add(scratch)
            .is_none_or(|n| n > self.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        // Every allocation is retained by an owner through both synchronized
        // launches. Existing failed-free charges/poison policy remain active.
        let [acc, max, sum, padding] = owned_mtp_scratch(
            self,
            [
                chunk_layout.bytes[3],
                chunk_layout.bytes[4],
                chunk_layout.bytes[5],
                256,
            ],
        )?;
        let result = (|| {
            let (chunk, cl, ch) = admission(
                self,
                &[query, keys, values, &acc, &max, &sum],
                Admission {
                    operation: Operation::MtpDenseChunk,
                    layout: Ok(chunk_layout),
                    asset: Some(chunk_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            let (merge, ml, mh) = admission(
                self,
                &[&acc, &max, &sum, output],
                Admission {
                    operation: Operation::MtpDenseMerge,
                    layout: Ok(merge_layout),
                    asset: Some(merge_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            prepare_pair(self, &self.qwen_kernels, [chunk, merge])
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        chunk,
                        Arguments::with_layout(Operation::MtpDenseChunk, cl, ch, 0.0),
                    )
                })
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        merge,
                        Arguments::with_layout(Operation::MtpDenseMerge, ml, mh, 0.0),
                    )
                })
        })();
        let result = combine(result, acc.release());
        let result = combine(result, max.release());
        let result = combine(result, sum.release());
        combine(result, padding.release())
    }

    // Private transport-only adapter; original public attention remains exact.
    pub(in super::super) fn mtp_dense_attend_ring_f16(
        &self,
        query: &DeviceBuffer<'_>,
        keys: &DeviceBuffer<'_>,
        values: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        position: u32,
        offset: usize,
    ) -> Result<()> {
        let chunk_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseChunk, position)?;
        let merge_layout = qwen_ffi::mtp_dense_layout(Operation::MtpDenseMerge, position)?;
        let chunk_asset =
            qwen_ffi::asset(Operation::MtpDenseChunk).ok_or(Error::UnsupportedQwenOperation)?;
        let merge_asset =
            qwen_ffi::asset(Operation::MtpDenseMerge).ok_or(Error::UnsupportedQwenOperation)?;
        chunk_asset.validate(Operation::MtpDenseChunk)?;
        merge_asset.validate(Operation::MtpDenseMerge)?;
        if self.poisoned() {
            return Err(Error::ContextPoisoned);
        }
        // Full allocations are owned by the opaque ring. Only checked active
        // chronological spans enter the unchanged chunk/merge ABI.
        let inputs = [query, keys, values, &*output];
        let expected = [
            chunk_layout.bytes[0],
            super::super::mtp_dense_kv::HALF_RING_BYTES,
            super::super::mtp_dense_kv::HALF_RING_BYTES,
            merge_layout.bytes[3],
        ];
        let mut active = [query.handle.ok_or(Error::ContextPoisoned)?; 4];
        for (i, buffer) in inputs.iter().enumerate() {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != expected[i] {
                return Err(Error::InvalidQwenShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(expected[i], if i < 3 { 16 } else { 4 })?;
            for other in inputs.iter().take(i) {
                if handle.overlaps(
                    buffer.bytes,
                    other.handle.ok_or(Error::ContextPoisoned)?,
                    other.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            active[i] = if i == 1 || i == 2 {
                handle.checked_subspan(buffer.bytes, offset, chunk_layout.bytes[i])?
            } else {
                handle
            };
        }
        let scratch = chunk_layout.bytes[3..6]
            .iter()
            .try_fold(256usize, |sum, size| sum.checked_add(*size))
            .ok_or(Error::InvalidQwenShape)?;
        if self
            .allocated
            .get()
            .checked_add(scratch)
            .is_none_or(|n| n > self.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        // Every allocation is retained by an owner through both synchronized
        // launches. Existing failed-free charges/poison policy remain active.
        let [acc, max, sum, padding] = owned_mtp_scratch(
            self,
            [
                chunk_layout.bytes[3],
                chunk_layout.bytes[4],
                chunk_layout.bytes[5],
                256,
            ],
        )?;
        let result = (|| {
            let chunk = chunk_asset;
            let cl = chunk_layout;
            let mut ch = [active[0]; 9];
            ch[..6].copy_from_slice(&[
                active[0],
                active[1],
                active[2],
                acc.handle.ok_or(Error::ContextPoisoned)?,
                max.handle.ok_or(Error::ContextPoisoned)?,
                sum.handle.ok_or(Error::ContextPoisoned)?,
            ]);
            ranges_layout(Operation::MtpDenseChunk, cl, ch, cl.bytes, false)?;
            let (merge, ml, mh) = admission(
                self,
                &[&acc, &max, &sum, output],
                Admission {
                    operation: Operation::MtpDenseMerge,
                    layout: Ok(merge_layout),
                    asset: Some(merge_asset),
                    epsilon: 0.0,
                    in_place: false,
                },
            )?;
            prepare_pair(self, &self.qwen_kernels, [chunk, merge])
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        chunk,
                        Arguments::with_layout(Operation::MtpDenseChunk, cl, ch, 0.0),
                    )
                })
                .and_then(|()| {
                    execute(
                        self,
                        &self.qwen_kernels,
                        merge,
                        Arguments::with_layout(Operation::MtpDenseMerge, ml, mh, 0.0),
                    )
                })
        })();
        let result = combine(result, acc.release());
        let result = combine(result, max.release());
        let result = combine(result, sum.release());
        combine(result, padding.release())
    }

    pub(super) fn kar_ple_call(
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

    pub(super) fn qsa_call(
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

    /// Closed QSA block topk; unqualified assets refuse before mutation.
    pub fn qsa_block_topk(
        &self,
        scores: &DeviceBuffer<'_>,
        ids: &mut DeviceBuffer<'_>,
        position: u32,
    ) -> Result<()> {
        self.qsa_call(Operation::QsaBlockTopk, &[scores, ids], position)
    }

    /// Closed QSA attend; unqualified assets refuse before mutation.
    pub fn qsa_attend(
        &self,
        query: &DeviceBuffer<'_>,
        packed_key: &DeviceBuffer<'_>,
        packed_value: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        width: u32,
    ) -> Result<()> {
        self.qsa_call(
            Operation::QsaAttend,
            &[query, packed_key, packed_value, output],
            width,
        )
    }

    /// Closed QSA gate f32; unqualified assets refuse before mutation.
    pub fn qsa_gate_f32(
        &self,
        attention: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::QsaGate, &[attention, gate, output], 0.0, false)
    }

    /// Native quantized-expert SwiGLU on two fixed 640-value F32 vectors.
    pub fn moe_swiglu_f32(
        &self,
        gate: &DeviceBuffer<'_>,
        up: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::MoeSwiglu, &[gate, up, output], 0.0, false)
    }

    /// Original BF16-rounded activation and DOUBLE shared scalar reduction.
    pub fn moe_shared_scalar_f32_bf16(
        &self,
        input: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MoeSharedScalar,
            &[input, weights, output],
            0.0,
            false,
        )
    }

    /// Scale one shared 2560-value vector by its completed scalar gate.
    pub fn moe_shared_scale_f32(
        &self,
        input: &DeviceBuffer<'_>,
        scalar: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MoeSharedScale,
            &[input, scalar, output],
            0.0,
            false,
        )
    }

    /// Original ordered DOUBLE reduction of ten routed outputs plus shared.
    /// All buffers store F32; only the fixed kernel's accumulator is F64.
    pub fn moe_combine_f64(
        &self,
        parts: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        shared: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::MoeCombine,
            &[parts, weights, shared, output],
            0.0,
            false,
        )
    }

    /// Fixed PLE value projection: BF16-rounded activation, source double sum.
    pub fn ple_value_bf16_f32(
        &self,
        embedding: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::PleValue,
            &[embedding, weights, output],
            0.0,
            false,
        )
    }

    /// Complete fixed PLE Value projection; forty CTAs preserve each serial row sum.
    pub fn ple_value_full_bf16_f32(
        &self,
        embedding: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::PleValueFull,
            &[embedding, weights, output],
            0.0,
            false,
        )
    }

    /// Four PLE streams with the source's ordinary CUDA normalization profile.
    pub fn ple_grouped_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleNorm, &[input, gamma, output], 0.0, false)
    }

    pub fn ple_signed_gate_f32(
        &self,
        key: &DeviceBuffer<'_>,
        query: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleGate, &[key, query, output], 0.0, false)
    }

    pub fn ple_broadcast_f32(
        &self,
        value: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::PleBroadcast, &[value, gate, output], 0.0, false)
    }

    /// Nine row-fastest history entries per channel; candidate outputs disjoint.
    pub fn ple_conv_history_f32(
        &self,
        prior: &DeviceBuffer<'_>,
        normalized: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        next: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::PleConv,
            &[prior, normalized, weights, output, next],
            0.0,
            false,
        )
    }

    pub fn ple_residual_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        gated: &DeviceBuffer<'_>,
        convolution: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::PleResidual,
            &[residual, gated, convolution, output],
            0.0,
            false,
        )
    }

    /// Fixed decomposed GDN convolution over10240 channels and three prior taps.
    pub fn gdn_conv_silu_f32(
        &self,
        history: &DeviceBuffer<'_>,
        input: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
        next_history: &mut DeviceBuffer<'_>,
        raw: &mut DeviceBuffer<'_>,
        h: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::GdnConv,
            &[history, input, weights, next_history, raw, h],
            0.0,
            false,
        )
    }
    /// Normalizes32 Q/K rows. Only the first4096 F32 values are written.
    pub fn gdn_qk_l2_f32(
        &self,
        h: &DeviceBuffer<'_>,
        normalized: &mut DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<()> {
        self.qwen_call(Operation::GdnQk, &[h, normalized], epsilon, false)
    }
    pub fn gdn_beta_sigmoid_f32(
        &self,
        beta: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::GdnBeta, &[beta, output], 0.0, false)
    }
    pub fn gdn_gate_softplus_f32(
        &self,
        alpha: &DeviceBuffer<'_>,
        dt: &DeviceBuffer<'_>,
        a: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::GdnGate, &[alpha, dt, a, output], 0.0, false)
    }
    /// Fixed state[(row*48+head)*128+column]; outputs are disjoint candidates.
    #[allow(clippy::too_many_arguments)] // Eight distinct source-defined pointer operands.
    pub fn gdn_step_f32(
        &self,
        state: &DeviceBuffer<'_>,
        q: &DeviceBuffer<'_>,
        k: &DeviceBuffer<'_>,
        v: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        beta: &DeviceBuffer<'_>,
        next_state: &mut DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::GdnStep,
            &[state, q, k, v, gate, beta, next_state, output],
            0.0,
            false,
        )
    }
    /// The unchanged recurrence consumes fixed Q/K/V ranges of completed
    /// producer allocations. No general buffer view or range is exposed.
    #[allow(clippy::too_many_arguments)] // Seven fixed source-defined owners.
    pub fn gdn_step_from_products_f32(
        &self,
        state: &DeviceBuffer<'_>,
        qk: &DeviceBuffer<'_>,
        h: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        beta: &DeviceBuffer<'_>,
        next_state: &mut DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let original = Operation::GdnStep.layout();
        // Admit the WHOLE real allocations, including aliases outside the
        // consumed ranges, before deriving any private pointer operands.
        let mut whole = original;
        whole.bytes = [3145728, 40960, 40960, 192, 192, 3145728, 24576, 0, 0];
        whole.align = [4; 9];
        whole.count = 7;
        whole.outputs = 0b1100000;
        let (asset, _, owners) = admission(
            self,
            &[state, qk, h, gate, beta, next_state, output],
            Admission {
                operation: Operation::GdnStep,
                layout: Ok(whole),
                asset: qwen_ffi::asset(Operation::GdnStep),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        let q = owners[1].checked_subspan(40960, 0, 8192)?;
        let k = owners[1].checked_subspan(40960, 8192, 8192)?;
        let v = owners[2].checked_subspan(40960, 16384, 24576)?;
        let handles = [
            owners[0], q, k, v, owners[3], owners[4], owners[5], owners[6], owners[0],
        ];
        ranges_layout(Operation::GdnStep, original, handles, original.bytes, false)?;
        // Same asset, eight-operand ABI, geometry and completed execution as
        // the original separate-input method. Runtime retains full finite
        // producer checks and authenticated row ownership before this call.
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(Operation::GdnStep, original, handles, 0.0),
        )
    }
    pub fn gdn_out_norm_f32(
        &self,
        input: &DeviceBuffer<'_>,
        z: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        epsilon: f32,
    ) -> Result<()> {
        self.qwen_call(
            Operation::GdnOutNorm,
            &[input, z, gamma, output],
            epsilon,
            false,
        )
    }
    /// One fixed512-expert/top10 router. Exact whole buffers are logits2048B,
    /// IDs40B and weights40B; each is aligned4 and owned by this Context.
    /// The typed producer validates finite logits before upload and validates
    /// IDs/weights after readback. Driver success attests completion only.
    pub fn qwen_route_top10(
        &self,
        logits: &DeviceBuffer<'_>,
        ids: &mut DeviceBuffer<'_>,
        weights: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::RouteTop10, &[logits, ids, weights], 0.0, false)
    }
    /// BF16 weights × unchanged F32 vector, using the native adaptive MMVF
    /// schedule. All raw weight/activation bit patterns remain admissible.
    /// The output is publishable only after a successful completed return.
    pub fn bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        shape: crate::Bf16ProjectionShape,
    ) -> Result<()> {
        let (asset, layout, handles) = admission(
            self,
            &[weights, activation, output],
            Admission {
                operation: Operation::Bf16,
                layout: qwen_ffi::bf16_layout(shape.rows, shape.columns),
                asset: qwen_ffi::asset(Operation::Bf16),
                epsilon: 0.0,
                in_place: false,
            },
        )
        .map_err(|error| {
            if error == Error::InvalidQwenShape {
                Error::InvalidBf16ProjectionShape
            } else {
                error
            }
        })?;
        let arguments = Arguments::with_layout(Operation::Bf16, layout, handles, 0.0);
        execute(self, &self.qwen_kernels, asset, arguments)
    }
    pub(super) fn qwen_call(
        &self,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
        epsilon: f32,
        in_place: bool,
    ) -> Result<()> {
        let (asset, layout, handles) = admission(
            self,
            buffers,
            Admission {
                operation,
                layout: Ok(operation.layout()),
                asset: qwen_ffi::asset(operation),
                epsilon,
                in_place,
            },
        )?;
        execute(
            self,
            &self.qwen_kernels,
            asset,
            Arguments::with_layout(operation, layout, handles, epsilon),
        )
    }
    pub(in super::super) fn unload_qwen_kernels(&self) -> Result<()> {
        unload(self, &self.qwen_kernels)
    }

    /// Complete one fixed layer GR read using the original five kernels and
    /// original finite mask. Bit i denotes nonfinite values at stage i; the
    /// caller uses the first set bit before publishing a stage result. This
    /// opt-in composite has one final completion fence, never a pending result
    /// or generic asynchronous capability. The old per-launch methods remain.
    #[allow(clippy::too_many_arguments)] // Exact closed five-operation operand set.
    pub fn gr_read_chain_queued(
        &self,
        residual: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        down_weights: &DeviceBuffer<'_>,
        up_weights: &DeviceBuffer<'_>,
        epsilon: f32,
        xn: &mut DeviceBuffer<'_>,
        down: &mut DeviceBuffer<'_>,
        activated: &mut DeviceBuffer<'_>,
        gates: &mut DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<u32> {
        let inputs = [residual, gamma, down_weights, up_weights];
        let outputs = [&*xn, &*down, &*activated, &*gates, &*products, &*mixed];
        // Original per-operation layout, asset, Context and native index
        // checks, all completed before any registration/allocation/mutation.
        let admitted = [
            admission(
                self,
                &[residual, gamma, &*xn],
                Admission {
                    operation: Operation::Norm,
                    layout: Ok(Operation::Norm.layout()),
                    asset: qwen_ffi::asset(Operation::Norm),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[down_weights, &*xn, &*down],
                Admission {
                    operation: Operation::Down,
                    layout: Ok(Operation::Down.layout()),
                    asset: qwen_ffi::asset(Operation::Down),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[&*down, &*activated],
                Admission {
                    operation: Operation::DownSilu,
                    layout: Ok(Operation::DownSilu.layout()),
                    asset: qwen_ffi::asset(Operation::DownSilu),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[up_weights, &*activated, &*gates],
                Admission {
                    operation: Operation::Up,
                    layout: Ok(Operation::Up.layout()),
                    asset: qwen_ffi::asset(Operation::Up),
                    epsilon,
                    in_place: false,
                },
            )?,
            admission(
                self,
                &[&*xn, &*gates, &*products, &*mixed],
                Admission {
                    operation: Operation::LayerGate,
                    layout: Ok(Operation::LayerGate.layout()),
                    asset: qwen_ffi::asset(Operation::LayerGate),
                    epsilon,
                    in_place: false,
                },
            )?,
        ];
        // Per-stage alias checks alone cannot see future weights or another
        // stage output. Refuse every cross-stage alias before the first write.
        for (i, output) in outputs.iter().enumerate() {
            let handle = output.handle.ok_or(Error::ContextPoisoned)?;
            for input in inputs {
                if handle.overlaps(
                    output.bytes,
                    input.handle.ok_or(Error::ContextPoisoned)?,
                    input.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for prior in &outputs[..i] {
                if handle.overlaps(
                    output.bytes,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self
            .allocated
            .get()
            .checked_add(4)
            .ok_or(Error::InvalidQwenShape)?
            > self.budget
        {
            return Err(Error::BudgetExceeded);
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver")))]
        {
            return Err(Error::UnsupportedPlatform);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
        {
            let assets = std::array::from_fn(|i| admitted[i].0);
            let kernels = prepare_gr_read_set(self, assets)?;
            let status = self.allocate(4)?;
            let result = (|| {
                let status_handle = status.handle.ok_or(Error::ContextPoisoned)?;
                let mut arguments: [Arguments; 5] = std::array::from_fn(|i| {
                    let (asset, layout, handles) = admitted[i];
                    Arguments::with_layout(asset.operation, layout, handles, epsilon)
                });
                let handles = [
                    xn.handle.ok_or(Error::ContextPoisoned)?,
                    down.handle.ok_or(Error::ContextPoisoned)?,
                    activated.handle.ok_or(Error::ContextPoisoned)?,
                    gates.handle.ok_or(Error::ContextPoisoned)?,
                    products.handle.ok_or(Error::ContextPoisoned)?,
                    status_handle,
                ];
                let mut finite_arguments = ffi::GrReadGuardArguments::new(handles);
                // Owned host buffers outlive all attempted commands; never
                // pass stack/borrowed readback storage to an uncertain driver.
                let zero = vec![0u8; 4];
                let mut readback = vec![0u8; 4];
                let guard = self.enter()?;
                let mut commands = self.driver.api.copy_from(status_handle, &zero);
                for (i, argument) in arguments.iter_mut().enumerate() {
                    if commands.is_err() {
                        break;
                    }
                    commands = self.driver.api.launch_qwen(
                        kernels[i].function,
                        assets[i].operation,
                        argument,
                    );
                }
                if commands.is_ok() {
                    commands = self
                        .driver
                        .api
                        .launch_gr_read_guard(kernels[5].function, &mut finite_arguments);
                }
                if commands.is_ok() {
                    commands = self.driver.api.copy_to(status_handle, &mut readback);
                }
                // Fence ALL attempted same-stream commands even on a failed
                // enqueue. Launch/copy -> sync -> restore retains precedence.
                let sync = self.driver.api.synchronize();
                if sync.is_err() {
                    self.poison();
                    self.retain_driver();
                }
                let pop = guard.finish();
                if sync.is_err() || pop.is_err() {
                    std::mem::forget((arguments, finite_arguments, zero, readback));
                    return combine(combine(commands, sync), pop).map(|()| 0);
                }
                combine(combine(commands, sync), pop)?;
                let mask = u32::from_le_bytes(
                    readback
                        .as_slice()
                        .try_into()
                        .map_err(|_| Error::InvalidQwenShape)?,
                );
                if mask & !31 != 0 {
                    return Err(Error::InvalidDriverValue("GR finite witness"));
                }
                Ok(mask)
            })();
            combine(result, status.release())
        }
    }

    /// BF16[320,10240] weights × unchanged F32[10240] -> F32[320].
    /// The fixed asset must have a separate numerical qualification receipt.
    pub fn gr_down_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Down, &[weights, activation, output], 0.0, false)
    }
    /// BF16[10240,320] weights × unchanged F32[320] -> F32[10240].
    pub fn gr_up_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Up, &[weights, activation, output], 0.0, false)
    }
    /// BF16[4,10240] weights × unchanged F32[10240] -> F32[4].
    pub fn gr_inject_projection_bf16_f32(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::InjectProjection,
            &[weights, activation, output],
            0.0,
            false,
        )
    }
    /// Weighted RMS over four streams of2560 F32 elements. Epsilon is finite
    /// and nonnegative (including -0.0), matching the native launch refusal.
    /// Outputs publish only after completion and restoration.
    pub fn gr_norm_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        gamma: &DeviceBuffer<'_>,
        epsilon: f32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::Norm, &[residual, gamma, output], epsilon, false)
    }
    /// Fixed source-ordered division byHC=4 followed by SiLU on320 F32 values.
    pub fn gr_down_silu_hc_f32(
        &self,
        down: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(Operation::DownSilu, &[down, output], 0.0, false)
    }
    /// Layer GR: separate products and ascending stream fused accumulation.
    /// xn/gates/products are F32[4,2560], mixed is F32[2560].
    pub fn gr_gate_mean_layer_fused_f32(
        &self,
        xn: &DeviceBuffer<'_>,
        gates: &DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::LayerGate,
            &[xn, gates, products, mixed],
            0.0,
            false,
        )
    }
    /// Final GR: the qualified unfused product/add order, without injection.
    /// xn/gates/products are F32[4,2560], mixed is F32[2560].
    pub fn gr_gate_mean_final_unfused_f32(
        &self,
        xn: &DeviceBuffer<'_>,
        gates: &DeviceBuffer<'_>,
        products: &mut DeviceBuffer<'_>,
        mixed: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::FinalGate,
            &[xn, gates, products, mixed],
            0.0,
            false,
        )
    }
    /// Inject shared block_out[2560] with four scalar inject values into a
    /// separate residual[4,2560] output. All values/storage are F32.
    pub fn gr_inject_residual_f32(
        &self,
        residual: &DeviceBuffer<'_>,
        block_out: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::InjectResidual,
            &[residual, block_out, inject, output],
            0.0,
            false,
        )
    }
    /// Same-element in-place variant of the exact same fixed injection slot.
    /// The mutable buffer is both R and R_out; no partial alias is admitted.
    pub fn gr_inject_residual_in_place_f32(
        &self,
        residual: &mut DeviceBuffer<'_>,
        block_out: &DeviceBuffer<'_>,
        inject: &DeviceBuffer<'_>,
    ) -> Result<()> {
        self.qwen_call(
            Operation::InjectResidual,
            &[residual, block_out, inject, residual],
            0.0,
            true,
        )
    }
}
