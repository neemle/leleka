//! Batched initial staging of an Original prompt chunk (child of `native_prompt_device`, which owns the private
//! command/arena helpers used here). See `OriginalPromptDevice::initialize_staged`.
use super::stage_phases::stage_commands;
use super::{
    DeviceBuffer, NativeBatchWorkspace, OriginalDeviceResidual, OriginalPromptDevice, OriginalPromptRows, Result,
};
#[cfg(test)]
use super::{
    BufferHandle, CStr, Context, Error, GR_ENTRIES, GR_PTX, GrNativeProfile, PleBf16Mode, PleClosedWeights, S, bytes,
};

/// The chunk's initial rows in their cheap form: what `initialize_rows` would assemble on the host, as it is
/// before assembly.
pub struct PromptInputStage<'a, 'ctx> {
    /// The distinct token-embedding rows of the chunk, 2560 little-endian f32 each.
    pub embedding_rows: &'a [u8],
    /// Per chunk row, the index into `embedding_rows` of its embedding.
    pub embedding_index: &'a [u32],
    /// The KAR PLE row cache (64 MiB of 64-byte slots) and the partition books it decodes with.
    pub ple_cache: &'a mut DeviceBuffer<'ctx>,
    pub ple_books: &'a DeviceBuffer<'ctx>,
    /// Cache update records (u32 slot, 50 payload bytes, u16 partition; 56 bytes each) for the rows the cache lacked.
    pub ple_updates: &'a [u8],
    /// Per chunk row, the cache slot of each of its sixteen PLE rows.
    pub ple_slots: &'a [u32],
}

impl<'ctx> OriginalPromptDevice<'ctx> {
    /// `initialize_rows` without the host assembly of the 10240-float residual rows and the 2560-float PLE rows:
    /// the chunk's distinct embedding rows land in the (still unused) Block span and one kernel broadcasts them to
    /// the four residual streams; the PLE rows are scattered into the KAR cache (cache misses only) and decoded by
    /// one kernel straight into the PleEmbedding span. Same bytes as `initialize_rows`: the broadcast is a copy and
    /// the decode is `leleka_kar_ple_decode`'s arithmetic. A non-finite embedding or PLE value, a bad cache slot
    /// or partition, refuses with the same `NonFiniteMmqOutput` class as the host path.
    pub fn initialize_staged<'arena, 'loan>(
        &mut self,
        mut lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        input: PromptInputStage<'_, 'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.profile_tag = "init";
        self.validate(&lease, workspace)?;
        let t = lease.rows();
        let (unique, misses, parts) = self.check_stage_input(t, &input)?;
        let sp = self.stage_spans(&lease, workspace, &input, (t, unique, misses, parts))?;
        self.upload_stage(&mut lease, workspace, &input, &sp)?;
        self.run_stage(&mut lease, workspace, stage_commands(&sp)?, t)?;
        Ok(OriginalDeviceResidual { lease })
    }
}

#[cfg(test)]
#[path = "prefill_stage_gpu.rs"]
mod gpu_tests;
#[cfg(test)]
#[path = "prefill_stage_gr_gpu.rs"]
mod gr_gpu_tests;
