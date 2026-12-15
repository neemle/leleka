//! Executes one recorded MTP prefill command list on the device and settles it: uploads staging data, launches every
//! kernel/copy/GEMM, waits on stream and device, reads back the status words and poisons the prefill on failure.

use super::{
    BufferHandle, Cmd, Error, FLAG_WORDS, NativeBatchWorkspace, OriginalMtpPrefill, OriginalPromptRows,
    PrefillGeometry, Result, combine, zero_bytes,
};
use crate::CurrentGuard;
use crate::ple_batch_ffi::Blas;
use crate::ple_batch_ffi::{GemmDims, GemmOperands, GemmScalars};

/// The device status words and the host image they are read back into.
struct StatusRead<'a> {
    status: BufferHandle,
    readback: &'a mut [u8],
}

impl<'ctx> OriginalMtpPrefill<'ctx> {
    pub(in super::super) fn run(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        w: &mut NativeBatchWorkspace<'ctx>,
        cmds: Vec<Cmd>,
        staging: Vec<(BufferHandle, Vec<u8>)>,
    ) -> Result<()> {
        let mut job = RunJob::new(cmds, staging)?;
        let status = self.checked_status()?;
        let blas = w.blas()?;
        let g = match self.context.enter() {
            Ok(g) => g,
            Err(e) => return Err(self.run_error(rows, w, e)),
        };
        let operation = self.execute(status, &mut job, blas);
        let settled = self.settle(g, blas, operation, StatusRead { status, readback: &mut job.readback });
        if settled.failed() {
            self.mark_run_failed(rows, w);
        }
        if settled.lost() {
            std::mem::forget(job);
            self.context.retain_driver();
            return settled.into_result();
        }
        settled.into_result()?;
        self.check_readback(&job.readback)
    }
    fn checked_status(&self) -> Result<BufferHandle> {
        let status = self.status.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        status.validate_projection_extent(FLAG_WORDS * 4, 4)?;
        for i in 0..5 {
            self.module(i)?;
        }
        Ok(status)
    }
    fn mark_run_failed(&mut self, rows: &mut OriginalPromptRows<'_, '_, '_>, w: &mut NativeBatchWorkspace<'ctx>) {
        self.poison();
        rows.mark_failed();
        w.mark_failed();
    }
    fn run_error(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        w: &mut NativeBatchWorkspace<'ctx>,
        e: Error,
    ) -> Error {
        self.mark_run_failed(rows, w);
        e
    }
    fn execute(&self, status: BufferHandle, job: &mut RunJob, blas: &Blas) -> Result<()> {
        let api = &self.context.driver.api;
        api.copy_from(status, &job.zero)?;
        for (dst, bytes) in &job.staging {
            api.copy_from(*dst, bytes)?;
        }
        api.synchronize()?;
        for c in &mut job.cmds {
            self.launch_cmd(blas, c)?;
        }
        Ok(())
    }
    fn launch_cmd(&self, blas: &Blas, c: &mut Cmd) -> Result<()> {
        match c {
            Cmd::Kernel { asset, index, grid, block, shared, args } => {
                self.modules[*asset].as_ref().map_or(Err(Error::ContextPoisoned), |m| {
                    let geometry =
                        PrefillGeometry { grid: *grid, block: *block, shared: *shared, stream: blas.stream() };
                    m.launch(*index, geometry, args)
                })
            }
            Cmd::Copy { dst, src, bytes } => self.modules[0]
                .as_ref()
                .map_or(Err(Error::ContextPoisoned), |m| m.copy(*dst, *src, *bytes, blas.stream())),
            Cmd::Gemm { x, w, y, rows, n, k, alpha, beta } => {
                let dims = GemmDims { tokens: *rows, outputs: *n, depth: *k };
                blas.gemm_bf16(GemmOperands { x: *x, w: *w, y: *y }, dims, GemmScalars { alpha, beta })
            }
        }
    }
    fn settle(
        &self,
        g: CurrentGuard<'_, '_>,
        blas: &Blas,
        mut operation: Result<()>,
        words: StatusRead<'_>,
    ) -> Settled {
        let StatusRead { status, readback } = words;
        let stream = blas.synchronize();
        if operation.is_ok() && stream.is_ok() {
            operation = self.context.driver.api.copy_to(status, readback);
        }
        let device = self.context.driver.api.synchronize();
        let pop = g.finish();
        Settled { operation, stream, device, pop }
    }
    fn check_readback(&mut self, readback: &[u8]) -> Result<()> {
        for word in readback.as_chunks::<4>().0.iter() {
            if status_word(word)? > 1 {
                self.poison();
                return Err(Error::InvalidDriverValue("draft prefill status"));
            }
        }
        for (stage, word) in readback.as_chunks::<4>().0.iter().enumerate() {
            if status_word(word)? != 0 {
                return Err(Error::NonFiniteMmqOutput(STAGE_NAMES.get(stage).copied().unwrap_or("MTP INT8 encoded")));
            }
        }
        Ok(())
    }
}

/// Names of the status words the prefill kernels set; every later word is the INT8 encoder's.
const STAGE_NAMES: [&str; 15] = [
    "MTP embedding",
    "MTP embedding norm",
    "MTP FC embedding",
    "MTP hidden norm",
    "MTP FC hidden",
    "MTP broadcast",
    "MTP GR normalized",
    "MTP GR down",
    "MTP GR SiLU",
    "MTP GR up",
    "MTP GR mixed",
    "MTP K",
    "MTP V",
    "MTP K norm",
    "MTP K Rope",
];

fn status_word(word: &[u8]) -> Result<u32> {
    Ok(u32::from_le_bytes(word.try_into().map_err(|_| Error::InvalidSize)?))
}

/// The host buffers of one `run`; they are leaked (never freed) when the device may still read them.
struct RunJob {
    cmds: Vec<Cmd>,
    staging: Vec<(BufferHandle, Vec<u8>)>,
    zero: Vec<u8>,
    readback: Vec<u8>,
}

impl RunJob {
    fn new(cmds: Vec<Cmd>, staging: Vec<(BufferHandle, Vec<u8>)>) -> Result<Self> {
        let readback = zero_bytes(FLAG_WORDS * 4)?;
        let zero = zero_bytes(FLAG_WORDS * 4)?;
        Ok(Self { cmds, staging, zero, readback })
    }
}

/// The four outcomes a run settles: the work itself, the stream, the device and the context pop.
struct Settled {
    operation: Result<()>,
    stream: Result<()>,
    device: Result<()>,
    pop: Result<()>,
}

impl Settled {
    fn failed(&self) -> bool {
        self.operation.is_err() || self.lost()
    }
    /// The stream, the device or the pop failed: the device may still touch the host buffers.
    fn lost(&self) -> bool {
        self.stream.is_err() || self.device.is_err() || self.pop.is_err()
    }
    fn into_result(self) -> Result<()> {
        combine(combine(combine(self.operation, self.stream), self.device), self.pop)
    }
}
