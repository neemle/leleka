//! Observation hooks and the report of the direct-Down proof: whether an arm uses the old split-and-pack or the
//! direct copy, recording of the copied packets, and their comparison. Also builds the chunk inputs of an arm. The
//! report is asserted only after the caller closed every cache, session and Context; it is not a full-target commit
//! proof.

use super::{
    CANCELLED_ON_COPY, COPIED, ChunkAttentionRow, ChunkFfnRow, DenseWeightCache, DetachedGrRead, DeviceBuffer,
    Dimension, DirectDownReport, Error, GdnStage, GrStage, InputStage, K, KarPleCache, LayerId, ModelBinding,
    MoeExpertStage, MoeRouteStage, N, OLD, Observation, PACKETS, PreparedMoeRow, QwenChunkTxn, QwenStepTxn, Result,
    TokenId, download_f32, validate_values,
};
use crate::qwen_forward::gdn::GdnLayerInput;

pub(in super::super) fn policy(actual: bool) -> bool {
    actual && !OLD.get()
}
pub(in super::super) fn copy_completed() {
    COPIED.set(true);
}
pub(in super::super) fn observe_packet(packet: &DeviceBuffer<'_>) -> Result<()> {
    PACKETS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(packets) = slot.as_mut() else {
            return Ok(());
        };
        if packets.len() >= 3 {
            return Err(Error::InvalidDimension);
        }
        packets.push(download_f32(packet, K * N)?);
        Ok(())
    })
}
impl Observation {
    pub(super) fn begin(old: bool) -> Result<Self> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        PACKETS.with(|slot| -> Result<()> {
            if slot.borrow().is_some() {
                return Err(Error::IdentityMismatch);
            }
            *slot.borrow_mut() = Some(rows);
            Ok(())
        })?;
        OLD.set(old);
        COPIED.set(false);
        CANCELLED_ON_COPY.set(false);
        Ok(Self)
    }
    pub(super) fn take(&self) -> Result<Vec<Box<[f32]>>> {
        PACKETS.with(|slot| slot.borrow_mut().take().ok_or(Error::IdentityMismatch))
    }
}
impl Drop for Observation {
    fn drop(&mut self) {
        OLD.set(false);
        COPIED.set(false);
        PACKETS.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}
impl DirectDownReport {
    /// The loaded caller retains this report, then closes every cache/session
    /// and Context before asserting. This is not an all48/target commit proof.
    pub(crate) fn assert_after_teardown(self) {
        assert_eq!(self.differences, 0);
        assert!(self.cancelled_after_copy && self.allocated_unchanged && self.reset_exact && self.guards);
        eprintln!(
            "direct native Down PASS exact_words={} original_copy_first=true real_rows=true \
            packet_mapping=true signedzero=true \
            postcopy_cancel=true cleanup_checked=true full_model=false speed_claim=false",
            self.words
        );
    }
}
pub(super) fn compare(a: &[Box<[f32]>], b: &[Box<[f32]>]) -> Result<(usize, usize)> {
    if a.len() != b.len() {
        return Err(Error::IdentityMismatch);
    }
    let mut differences = 0;
    let mut words = 0;
    for (a, b) in a.iter().zip(b) {
        if a.len() != b.len() {
            return Err(Error::InvalidDimension);
        }
        validate_values(a, a.len())?;
        validate_values(b, b.len())?;
        differences += a.iter().zip(b.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        words += a.len();
    }
    Ok((differences, words))
}
pub(super) fn arm_consume_inputs<'ctx>(
    binding: &ModelBinding,
    kar: &mut KarPleCache<'_>,
    chunk: &mut QwenChunkTxn<'_, 'ctx>,
) -> Result<()> {
    for index in 0..3 {
        let (token, position) = chunk.row_ids(index)?;
        chunk.input(index, |txn| InputStage::consume_kar(binding, kar, token, position, txn))?;
    }
    Ok(())
}
pub(super) fn arm_attention_reads<'ctx>(
    binding: &ModelBinding,
    dense: &DenseWeightCache<'ctx>,
    layer: LayerId,
    chunk: &mut QwenChunkTxn<'_, 'ctx>,
) -> Result<Vec<ChunkAttentionRow>> {
    let mut reads = Vec::new();
    reads.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    for index in 0..3 {
        reads.push(chunk.read_attention_column(index, layer, |txn| {
            let read = GrStage::apply(binding, layer, txn, Some(dense))?;
            GrStage::detach_attention(binding, read, txn)
        })?);
    }
    Ok(reads)
}
pub(super) fn arm_ffn_rows<'ctx>(
    binding: &ModelBinding,
    dense: &DenseWeightCache<'ctx>,
    layer: LayerId,
    chunk: &mut QwenChunkTxn<'_, 'ctx>,
    reads: &[ChunkAttentionRow],
) -> Result<Vec<ChunkFfnRow>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    for (index, read) in reads.iter().enumerate() {
        rows.push(chunk.prepare_attention_ffn(index, layer, read, |txn, residual| {
            arm_prepare_row(binding, dense, layer, txn, residual)
        })?);
    }
    Ok(rows)
}
pub(super) fn arm_prepare_row<'ctx>(
    binding: &ModelBinding,
    dense: &DenseWeightCache<'ctx>,
    layer: LayerId,
    txn: &mut QwenStepTxn<'_, 'ctx>,
    residual: &DetachedGrRead,
) -> Result<PreparedMoeRow> {
    let prior = txn.gdn_prior(layer)?;
    let mut attention =
        GdnStage::step(GdnLayerInput { binding, layer, input: residual.ready() }, &prior, txn, Some(dense))?;
    attention.validate_origin(&binding.identity())?;
    let pending = attention.take_pending()?;
    txn.stage_gdn(&prior, pending)?;
    let block =
        crate::qwen_forward::gr::AttentionBlockOutput { values: attention.output(), identity: attention.identity() };
    let retained = GrStage::inject_retained(binding, residual, block, txn, dense)?;
    let ffn = GrStage::read_retained_ffn(binding, retained, txn, dense)?;
    let route = MoeRouteStage::route_from_ffn(binding, layer, ffn.ready(), txn, Some(dense))?;
    MoeExpertStage::prepare_chunk_row(binding, layer, ffn, route, txn)
}
pub(super) fn arm_tokens() -> Result<(LayerId, [TokenId; 3])> {
    let layer = LayerId::new(0, Dimension::new(48)?)?;
    let vocab = Dimension::new(248320)?;
    Ok((layer, [TokenId::new(0, vocab)?, TokenId::new(1, vocab)?, TokenId::new(0, vocab)?]))
}
pub(super) fn arm_chunk_rows<'ctx>(
    binding: &ModelBinding,
    kar: &mut KarPleCache<'_>,
    dense: &DenseWeightCache<'ctx>,
    layer: LayerId,
    chunk: &mut QwenChunkTxn<'_, 'ctx>,
) -> Result<Vec<ChunkFfnRow>> {
    arm_consume_inputs(binding, kar, chunk)?;
    let reads = arm_attention_reads(binding, dense, layer, chunk)?;
    arm_ffn_rows(binding, dense, layer, chunk, &reads)
}
pub(super) fn cancel_probe(cancel_after_copy: bool) -> bool {
    let cancel = cancel_after_copy && COPIED.get();
    if cancel {
        CANCELLED_ON_COPY.set(true);
    }
    cancel
}
