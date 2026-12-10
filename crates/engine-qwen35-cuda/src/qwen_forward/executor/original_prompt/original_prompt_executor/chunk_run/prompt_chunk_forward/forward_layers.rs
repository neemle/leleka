//! The layer loop of `OriginalPromptExecutor::forward`, one helper per phase of a layer.

use super::{
    BoundLayerKind, Carrier, ChunkWork, DenseWeightCache, Error, InputStage, ModelBinding, MoeWeightCache,
    OriginalPromptExecutor, OriginalPromptTxn, PStage, PromptDeviceNormedRows, PromptDeviceRows, PromptWeights,
    QsaLayerDevices, Result, prof,
};
use crate::model_binding::weight_binding::BoundLayer;
use crate::qwen_forward::gr::GrRole;
use crate::qwen_forward::prompt_device_rows::PromptDeviceRead;

/// Diagnostic (`LELEKA_Q4_PREFILL_TAP=<dir>`, every layer with `LELEKA_Q4_PREFILL_TAP_ALL`, else layer 1 only): the
/// first rows of the residual R as it enters `index` (PLE applied), as
/// `<dir>/p<seq>-enter-L<index>-row<r>.f32`; the decode window's ladder frame `2 * index` is the same point.
fn tap_entering_layer<'w, 'arena, 'loan, 'ctx>(
    carrier: Carrier<'w, 'arena, 'loan, 'ctx>,
    index: u32,
) -> Carrier<'w, 'arena, 'loan, 'ctx> {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(directory) = std::env::var_os("LELEKA_Q4_PREFILL_TAP") else { return carrier };
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let write = |row: usize, values: Box<[f32]>| {
        let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
        let path = std::path::Path::new(&directory).join(format!("p{seq}-enter-L{index}-row{row}.f32"));
        std::fs::write(&path, bytes).unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
    };
    match carrier {
        Carrier::Plain(mut rows) => {
            for row in 0..4usize {
                match rows.tap_row(row) {
                    Ok(values) => write(row, values),
                    Err(_) => break,
                }
            }
            Carrier::Plain(rows)
        }
        Carrier::Normed(mut rows) => {
            for row in 0..4usize {
                match rows.tap_row(row) {
                    Ok(values) => write(row, values),
                    Err(_) => break,
                }
            }
            Carrier::Normed(rows)
        }
    }
}

/// One validation of the current row state, timed on its own.
fn validated<R>(check: impl FnOnce() -> Result<R>) -> Result<R> {
    let _span = prof::span(PStage::Validate, None);
    check()
}

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// Layer-major order: every layer completes all rows of the chunk before the next starts.
    pub(super) fn run_layers<'w, 'arena, 'loan>(
        &mut self,
        work: &mut ChunkWork<'w, '_, 'ctx>,
        mut carrier: Carrier<'w, 'arena, 'loan, 'ctx>,
    ) -> Result<Carrier<'w, 'arena, 'loan, 'ctx>> {
        let binding = work.weights.binding;
        for layer in binding.ordered_layers() {
            carrier = self.run_layer(layer, work, carrier)?;
        }
        Ok(carrier)
    }

    fn run_layer<'w, 'arena, 'loan>(
        &mut self,
        layer: &BoundLayer,
        work: &mut ChunkWork<'w, '_, 'ctx>,
        carrier: Carrier<'w, 'arena, 'loan, 'ctx>,
    ) -> Result<Carrier<'w, 'arena, 'loan, 'ctx>> {
        let weights = work.weights;
        let PromptWeights { binding, dense } = weights;
        let txn = work.txn;
        let index = layer.index();
        crate::bringup_trace!(
            "DBG[{:.0}s] forward layer {index} {:?} begin",
            crate::qwen_forward::original_serve_stack::dbg_el(),
            layer.kind()
        );
        let carrier = if index == 1 { self.apply_ple_rows(binding, dense, txn, carrier)? } else { carrier };
        let tap_every_layer = std::env::var_os("LELEKA_Q4_PREFILL_TAP_ALL").is_some();
        let carrier = if index == 1 || tap_every_layer { tap_entering_layer(carrier, index) } else { carrier };
        let mut read = self.read_attention(binding, dense, carrier, index)?;
        crate::bringup_trace!("DBG[{:.0}s] L{index} attn-read ok", crate::qwen_forward::original_serve_stack::dbg_el());
        validated(|| read.validate_original_rows(binding, dense))?;
        let ffn = self.complete_mixer(weights, txn, read, layer)?;
        crate::bringup_trace!("DBG[{:.0}s] L{index} mixer ok", crate::qwen_forward::original_serve_stack::dbg_el());
        let read = self.read_ffn(binding, dense, ffn, index).map_err(|e| super::trace_error("read_ffn", e))?;
        let carrier = self
            .complete_moe(weights, &mut *work.moe, read, index)
            .map_err(|e| super::trace_error("complete_moe", e))?;
        crate::bringup_trace!("DBG[{:.0}s] L{index} moe ok", crate::qwen_forward::original_serve_stack::dbg_el());
        Ok(carrier)
    }

    /// Per-layer-input embeddings join the residual after layer 0.
    fn apply_ple_rows<'w, 'arena, 'loan>(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        carrier: Carrier<'w, 'arena, 'loan, 'ctx>,
    ) -> Result<Carrier<'w, 'arena, 'loan, 'ctx>> {
        let drain = Some(self.context);
        let Carrier::Plain(mut rows) = carrier else {
            return Err(Error::IdentityMismatch);
        };
        validated(|| rows.validate_original_rows(binding, dense))?;
        let _span = prof::span(PStage::Ple, drain);
        let prompt = self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
        let prior = txn.ple_prior()?;
        let mut history = InputStage::prepare_original_prompt_history(binding, dense, self.context, txn)
            .map_err(|e| super::trace_error("ple history", e))?;
        rows = rows.apply_ple(binding, dense, prompt, &mut history).map_err(|e| super::trace_error("apply_ple", e))?;
        InputStage::finish_original_prompt_history(binding, txn, &prior, history)?;
        // The completed PLE operation changes the real row state.
        // Its output must pass fresh current-row validation.
        Ok(Carrier::Plain(rows))
    }

    fn read_attention<'arena, 'loan>(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        carrier: Carrier<'_, 'arena, 'loan, 'ctx>,
        index: u32,
    ) -> Result<PromptDeviceRead<'static, 'arena, 'loan, 'ctx>> {
        let drain = Some(self.context);
        let prompt = self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
        match carrier {
            Carrier::Plain(mut rows) => {
                validated(|| rows.validate_original_rows(binding, dense))?;
                let _span = prof::span(PStage::AttnRead, drain);
                rows.read(binding, dense, prompt, GrRole::Attention(index))
            }
            Carrier::Normed(mut rows) => {
                validated(|| rows.validate_original_rows(binding, dense))?;
                let _span = prof::span(PStage::AttnRead, drain);
                rows.read(binding, dense, prompt)
            }
        }
    }

    /// The token mixer (GDN or QSA) of the layer, fused with the next norm when `fused`.
    fn complete_mixer<'w, 'arena, 'loan>(
        &mut self,
        weights: PromptWeights<'w, 'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        read: PromptDeviceRead<'static, 'arena, 'loan, 'ctx>,
        layer: &BoundLayer,
    ) -> Result<Carrier<'w, 'arena, 'loan, 'ctx>> {
        let drain = Some(self.context);
        let mixer_span = prof::span(
            match layer.kind() {
                BoundLayerKind::Gdn => PStage::Gdn,
                BoundLayerKind::Qsa => PStage::Qsa,
            },
            drain,
        );
        let ffn = if self.fused {
            Carrier::Normed(self.mixer_normed(weights, txn, read, layer)?)
        } else {
            Carrier::Plain(self.mixer_plain(weights, txn, read, layer)?)
        };
        drop(mixer_span);
        Ok(ffn)
    }

    fn mixer_normed<'w, 'arena, 'loan>(
        &mut self,
        weights: PromptWeights<'w, 'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        read: PromptDeviceRead<'static, 'arena, 'loan, 'ctx>,
        layer: &BoundLayer,
    ) -> Result<PromptDeviceNormedRows<'w, 'static, 'arena, 'loan, 'ctx>> {
        let prompt = self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
        match layer.kind() {
            BoundLayerKind::Gdn => read.complete_original_gdn_normed(
                weights,
                txn,
                prompt,
                self.gdn.as_mut().ok_or(Error::IdentityMismatch)?,
            ),
            BoundLayerKind::Qsa => read.complete_original_qsa_normed(
                weights,
                txn,
                prompt,
                QsaLayerDevices {
                    layer_owner: self.layers[layer.index() as usize].as_mut().ok_or(Error::IdentityMismatch)?,
                    qsa: self.qsa.as_mut().ok_or(Error::IdentityMismatch)?,
                    transport: self.transport.as_mut().ok_or(Error::IdentityMismatch)?,
                    attention: self.attention.as_mut().ok_or(Error::IdentityMismatch)?,
                },
            ),
        }
    }

    fn mixer_plain<'arena, 'loan>(
        &mut self,
        weights: PromptWeights<'_, 'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        read: PromptDeviceRead<'static, 'arena, 'loan, 'ctx>,
        layer: &BoundLayer,
    ) -> Result<PromptDeviceRows<'static, 'arena, 'loan, 'ctx>> {
        let prompt = self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
        match layer.kind() {
            BoundLayerKind::Gdn => {
                read.complete_original_gdn(weights, txn, prompt, self.gdn.as_mut().ok_or(Error::IdentityMismatch)?)
            }
            BoundLayerKind::Qsa => read.complete_original_qsa(
                weights,
                txn,
                prompt,
                QsaLayerDevices {
                    layer_owner: self.layers[layer.index() as usize].as_mut().ok_or(Error::IdentityMismatch)?,
                    qsa: self.qsa.as_mut().ok_or(Error::IdentityMismatch)?,
                    transport: self.transport.as_mut().ok_or(Error::IdentityMismatch)?,
                    attention: self.attention.as_mut().ok_or(Error::IdentityMismatch)?,
                },
            ),
        }
    }

    fn read_ffn<'arena, 'loan>(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        mut ffn: Carrier<'_, 'arena, 'loan, 'ctx>,
        index: u32,
    ) -> Result<PromptDeviceRead<'static, 'arena, 'loan, 'ctx>> {
        let drain = Some(self.context);
        validated(|| match &mut ffn {
            Carrier::Plain(rows) => rows.validate_original_rows(binding, dense),
            Carrier::Normed(rows) => rows.validate_original_rows(binding, dense),
        })?;
        crate::bringup_trace!(
            "DBG[{:.0}s] L{index} ffn-validate ok",
            crate::qwen_forward::original_serve_stack::dbg_el()
        );
        let prompt = self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
        let ffn_span = prof::span(PStage::FfnRead, drain);
        let mut read = match ffn {
            Carrier::Plain(rows) => rows.read(binding, dense, prompt, GrRole::Ffn(index))?,
            Carrier::Normed(rows) => rows.read(binding, dense, prompt)?,
        };
        drop(ffn_span);
        validated(|| read.validate_original_rows(binding, dense))?;
        Ok(read)
    }

    fn complete_moe<'w, 'arena, 'loan>(
        &mut self,
        weights: PromptWeights<'w, 'ctx>,
        moe: &mut MoeWeightCache<'ctx>,
        read: PromptDeviceRead<'static, 'arena, 'loan, 'ctx>,
        index: u32,
    ) -> Result<Carrier<'w, 'arena, 'loan, 'ctx>> {
        let PromptWeights { binding, dense } = weights;
        let drain = Some(self.context);
        let prompt = self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
        let moe_span = prof::span(PStage::Moe, drain);
        // Literal fused GR norm is prohibited across PLE and final head.
        let carrier = if self.fused && index != 0 && index + 1 != binding.layer_count() {
            Carrier::Normed(read.complete_original_moe_normed(binding, dense, moe, prompt)?)
        } else {
            Carrier::Plain(read.complete_original_moe(binding, dense, moe, prompt)?)
        };
        drop(moe_span);
        Ok(carrier)
    }
}
