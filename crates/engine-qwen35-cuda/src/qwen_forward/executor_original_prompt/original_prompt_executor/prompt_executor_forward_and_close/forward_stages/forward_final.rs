//! STRA-338 size: the final row of `OriginalPromptExecutor::forward` (conditioning preview, sample, R trace).

use super::{
    Carrier, ChunkWork, DenseWeightCache, Error, ModelBinding, OriginalPromptExecutor, OriginalPromptSample,
    OriginalPromptTxn, PStage, PromptDeviceFinal, PromptDeviceRows, PromptWeights, Result, driver_error, prof,
    trace_error, trace_step,
};
use leleka_cuda_driver::OriginalDeviceResidual;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

/// FNV-1a over the little-endian bytes of one row.
fn fnv1a_row(row: &[f32]) -> u64 {
    let mut row_hash = FNV_OFFSET;
    for value in row.iter() {
        for byte in value.to_le_bytes() {
            row_hash ^= u64::from(byte);
            row_hash = row_hash.wrapping_mul(FNV_PRIME);
        }
    }
    row_hash
}

/// Hash of every row of the chunk's final residual and the per-row hashes (one drain per row).
fn hash_final_rows(residual: &mut OriginalDeviceResidual<'_, '_, '_>, count: usize) -> Result<(u64, Vec<u64>)> {
    let mut hash = FNV_OFFSET;
    let mut rows_hash = Vec::with_capacity(count);
    for index in 0..count {
        let row = residual.read_prompt_row(index).map_err(driver_error)?;
        let row_hash = fnv1a_row(&row);
        hash ^= row_hash;
        hash = hash.wrapping_mul(FNV_PRIME);
        rows_hash.push(row_hash);
    }
    Ok((hash, rows_hash))
}

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// Ends the chunk's expert stream, then previews the conditioning row and takes its sample.
    pub(super) fn prepare_final_row<'arena, 'loan>(
        &self,
        work: &mut ChunkWork<'_, '_, 'ctx>,
        carrier: Carrier<'_, 'arena, 'loan, 'ctx>,
    ) -> Result<(PromptDeviceRows<'static, 'arena, 'loan, 'ctx>, PromptDeviceFinal, OriginalPromptSample)> {
        let PromptWeights { binding, dense } = work.weights;
        let txn = work.txn;
        let Carrier::Plain(mut rows) = carrier else {
            return Err(Error::IdentityMismatch);
        };
        // the chunk's expert stream (if any) ended with the last MoE layer; never carried past the layers
        work.moe.end_prompt_stream()?;
        let final_span = prof::span(PStage::Final, Some(self.context as &dyn prof::Drain));
        trace_step("forward: all layers ok, final row");
        let preview = rows.preview_conditioning(binding, dense, txn);
        let final_row = preview.map_err(|error| trace_error("preview_conditioning", error))?;
        trace_step("final_row ok");
        Self::trace_prefill_r(binding, dense, txn, &mut rows, &final_row)?;
        let sample = OriginalPromptSample::conditioning(binding, &final_row, txn);
        let sample = sample.map_err(|error| trace_error("sample conditioning", error))?;
        trace_step("sample ok");
        drop(final_span);
        Ok((rows, final_row, sample))
    }

    /// Bring-up gate (LELEKA_TRACE_PREFILL_R=1): FNV-1a of the bits of every row of the chunk's final residual R
    /// (all four streams), for bit-exact A/B comparison of prefill variants. Slow (one drain per row); off by default.
    fn trace_prefill_r(
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        rows: &mut PromptDeviceRows<'_, '_, '_, 'ctx>,
        final_row: &PromptDeviceFinal,
    ) -> Result<()> {
        if !crate::settings::process().diagnostics.trace_prefill_r {
            return Ok(());
        }
        let first = txn.start_position();
        let count = txn.len();
        let hash = rows.with_final_residual(PromptWeights::new(binding, dense), txn, final_row, |residual| {
            hash_final_rows(residual, count)
        })?;
        eprintln!(
            "PREFILL-R first={first} rows={count} fnv1a64={:016x} first_row={:016x} last_row={:016x}",
            hash.0,
            hash.1[0],
            hash.1[count - 1]
        );
        Ok(())
    }
}
