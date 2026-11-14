//! Private canonical cell producer. It never represents a ready draft/residual.
#[cfg(test)]
use super::{Cell, MtpSession, Rc};
use super::{Error, ModelBinding, MoeWeightCache, MtpFrame, MtpInput, QwenSession, Result};
use crate::qwen_forward::session::chunk::{ChunkRowResidual, QwenChunkTxn};

// The same validated frame and canonical packed K/V tuple.
type CanonicalKvCell = (MtpFrame, Box<[u8]>, Box<[u8]>);

pub(in crate::qwen_forward) struct MtpKvOnlyProduct {
    frame: MtpFrame,
    key: Box<[u8]>,
    value: Box<[u8]>,
}
impl MtpKvOnlyProduct {
    pub(in crate::qwen_forward) fn consume(
        self,
        binding: &ModelBinding,
        target: &QwenSession<'_>,
        expected: &MtpFrame,
    ) -> Result<CanonicalKvCell> {
        self.frame.validate(binding, target)?;
        if !self.frame.same(expected) {
            return Err(Error::IdentityMismatch);
        }
        Ok((self.frame, self.key, self.value))
    }
}

/// The frame is minted only by the private warm owner from its real epoch and
/// this row's genuine target anchor. All identities are matched before CUDA.
pub(in crate::qwen_forward) fn produce_chunk_kv_only(
    binding: &ModelBinding,
    txn: &mut QwenChunkTxn<'_, '_>,
    row: &ChunkRowResidual,
    frame: &MtpFrame,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpKvOnlyProduct> {
    let mut product = None;
    txn.with_mtp_row(row, |target, position, next, streams, origin| {
        frame.validate(binding, target)?;
        if frame.position != position || frame.token != next || !frame.origin.same_prefix(&origin) {
            return Err(Error::IdentityMismatch);
        }
        let result = compute_kv_product(binding, target, (frame, streams), cache).map(|computed| {
            product = Some(computed);
        });
        if let Err(error) = &result {
            target.note_mtp_failure(error);
        }
        result
    })?;
    product.ok_or(Error::IdentityMismatch)
}

fn compute_kv_product(
    binding: &ModelBinding,
    target: &mut QwenSession<'_>,
    (frame, streams): (&MtpFrame, &[f32]),
    cache: &MoeWeightCache<'_>,
) -> Result<MtpKvOnlyProduct> {
    let input = MtpInput::compute(binding, target, frame.clone(), streams, cache)?;
    let read = super::super::mtp_gr::attention_read(binding, &input, target, cache)?;
    let (key, value) = super::super::mtp_attention::produce_kv_cell(binding, &read, target, cache)?;
    target.finish_mtp_device()?;
    frame.validate(binding, target)?;
    Ok(MtpKvOnlyProduct { frame: frame.clone(), key, value })
}

/// Changed-boundary numerical seam for a real loaded row. Original full
/// attention is the reference; only this row's genuine half K/V is compared.
/// No metadata-only ready state or model-quality claim is constructed.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) fn compare_kv_cell_on_loaded_input(
    binding: &ModelBinding,
    target: &mut QwenSession<'_>,
    draft: &MtpSession,
    input: &MtpInput,
    cache: &MoeWeightCache<'_>,
) -> Result<usize> {
    let failed = Rc::new(Cell::new(false));
    let result = compare_kv_cell_inner(binding, target, ComparedKvCell { draft, input }, cache, &failed);
    if failed.get() {
        target.note_mtp_failure(&Error::CudaExecution);
    }
    if let Err(error) = &result {
        target.note_mtp_failure(error);
    }
    result
}
/// The draft session and the draft input whose attention K/V cell is compared with the canonical producer.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
struct ComparedKvCell<'a> {
    draft: &'a MtpSession,
    input: &'a MtpInput,
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn compare_kv_cell_inner(
    binding: &ModelBinding,
    target: &mut QwenSession<'_>,
    compared: ComparedKvCell<'_>,
    cache: &MoeWeightCache<'_>,
    failed: &Rc<Cell<bool>>,
) -> Result<usize> {
    let ComparedKvCell { draft, input } = compared;
    use super::super::{mtp_attention, mtp_gr};
    let read = mtp_gr::attention_read(binding, input, target, cache)?;
    let owners = mtp_attention::MtpStepOwners { binding, session: target, cache };
    let reference = mtp_attention::MtpAttentionStage::run(owners, &read, draft, Rc::clone(failed))?;
    let (expected_k, expected_v) = reference.pending_kv().ring_last(input.frame())?;
    let read = mtp_gr::attention_read(binding, input, target, cache)?;
    let (actual_k, actual_v) = mtp_attention::produce_kv_cell(binding, &read, target, cache)?;
    target.finish_mtp_device()?;
    input.frame().validate(binding, target)?;
    if actual_k.as_ref() != expected_k || actual_v.as_ref() != expected_v {
        return Err(Error::IdentityMismatch);
    }
    Ok(expected_k.len() + expected_v.len())
}
