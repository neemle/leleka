//! Accepted-prefix replay of the resident QSA index: after a verifier window keeps only some rows, re-appends them
//! from the raw keys to the resident image with the decode-append kernel and finite scans, and labels the launches.

use super::{
    A, Arguments, CAP, DeviceBuffer, Error, Launch, NativeBatchWorkspace, QsaPromptIndexWorkspace, Result, combine, ffi,
};
use leleka_cuda_model::serving_context::ServingContext;

/// The device spans one accepted-prefix replay reads and writes.
struct ReplayIo {
    raw: ffi::BufferHandle,
    gamma: ffi::BufferHandle,
    step: ffi::BufferHandle,
    status: ffi::BufferHandle,
    pooled: ffi::BufferHandle,
    tail: ffi::BufferHandle,
    dead: ffi::BufferHandle,
    bp: ffi::BufferHandle,
    serving: ServingContext,
}
/// The launches of a replay and the step rows they read.
type ReplayWork<'ctx> = (Vec<(Launch, Arguments)>, DeviceBuffer<'ctx>);
/// The position rows `[p, p + 1, (p + 1) / 4, min(p + 1, CAP)]` of `t` rows from `p0`, as little-endian `i32`.
fn replay_steps(p0: usize, t: usize) -> Result<Vec<u8>> {
    let mut steps = Vec::new();
    steps.try_reserve_exact(t * 16).map_err(|_| Error::HostAllocation)?;
    for row in 0..t {
        let p = p0 + row;
        for x in [p, p + 1, (p + 1) / 4, (p + 1).min(CAP)] {
            steps.extend((x as i32).to_le_bytes());
        }
    }
    Ok(steps)
}
/// The decode-append launch and the three finite scans of every replayed row.
fn replay_commands(p0: usize, t: usize, io: &ReplayIo) -> Result<Vec<(Launch, Arguments)>> {
    let mut commands = Vec::new();
    commands.try_reserve_exact(t * 4).map_err(|_| Error::HostAllocation)?;
    let theta = crate::qsa_index_ffi::theta();
    if !theta.is_finite() || theta <= 0.0 {
        return Err(Error::InvalidDriverValue("QSA theta"));
    }
    for row in 0..t {
        let p = p0 + row;
        let key = io.raw.checked_subspan(t * 512, row * 512, 512)?;
        let pos = io.step.checked_subspan(t * 16, row * 16, 4)?;
        commands.push((Launch::DecodeAppend, replay_append(io, key, pos, theta)?));
        for (h, n) in [(io.pooled, ((p + 1) / 4 + 1) * 128), (io.tail, 384), (io.dead, 128)] {
            commands.push((
                Launch::Scan(n as u32),
                Arguments::new(vec![A::Address(h), A::I64(n as i64), A::Address(io.status), A::U32(0)])?,
            ));
        }
    }
    Ok(commands)
}
fn replay_append(io: &ReplayIo, key: ffi::BufferHandle, pos: ffi::BufferHandle, theta: f32) -> Result<Arguments> {
    Arguments::for_launch(
        &io.serving,
        Launch::DecodeAppend,
        vec![
            A::Address(key),
            A::Address(pos),
            A::I32(0),
            A::Address(io.gamma),
            A::F32(1e-6),
            A::Address(io.tail),
            A::Address(io.dead),
            A::Address(io.pooled),
            A::Address(io.bp),
            A::I32(io.serving.geometry.cells() as i32),
            A::F32(theta),
        ],
    )
}
/// The spans a prefix replay re-appends from: the raw key rows of the accepted rows and the key norm weight.
#[derive(Clone, Copy)]
pub(in super::super) struct ReplayKeySpans {
    pub(in super::super) raw: ffi::BufferHandle,
    pub(in super::super) gamma: ffi::BufferHandle,
}
impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    /// Re-appends the `t` accepted rows from position `p0` to the resident index image.
    pub(in super::super) fn replay_resident_prefix(
        &mut self,
        p0: usize,
        t: usize,
        keys: ReplayKeySpans,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        let ReplayKeySpans { raw, gamma } = keys;
        self.check_replay(p0, t, (raw, gamma), ws)?;
        let [status, pooled, tail, dead, bp] = self.replay_handles()?;
        let step = self.upload_steps(p0, t)?;
        let sh = step.handle.ok_or(Error::ContextPoisoned)?;
        let io = ReplayIo { raw, gamma, step: sh, status, pooled, tail, dead, bp, serving: *self.context.serving() };
        let commands = replay_commands(p0, t, &io)?;
        let mut flags = [0u8; 64];
        self.run_replay(ws, status, (commands, step), &mut flags)?;
        self.check_replay_flags(&flags)
    }
    /// The status, pooled keys, tail, `dead` and block position spans of the image.
    fn replay_handles(&self) -> Result<[ffi::BufferHandle; 5]> {
        let status = self.handle(10, 64)?;
        let pooled = self.handle(0, self.sizes[0])?;
        let tail = self.handle(1, 1536)?;
        let dead = self.handle(2, 512)?;
        let bp = self.handle(3, 4)?;
        Ok([status, pooled, tail, dead, bp])
    }
    fn upload_steps(&self, p0: usize, t: usize) -> Result<DeviceBuffer<'ctx>> {
        let steps = replay_steps(p0, t)?;
        let mut step = self.context.allocate(t * 16)?;
        step.copy_from(&steps)?;
        Ok(step)
    }
    fn check_replay(
        &self,
        p0: usize,
        t: usize,
        (raw, gamma): (ffi::BufferHandle, ffi::BufferHandle),
        ws: &NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        if !(1..=8192).contains(&t) || p0.checked_add(t).is_none_or(|x| x > self.context.serving_geometry().cells()) {
            return Err(Error::InvalidQwenShape);
        }
        ws.validate_context(self.context)?;
        raw.validate_projection_extent(t * 512, 4)?;
        gamma.validate_projection_extent(512, 4)
    }
    fn run_replay(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        status: ffi::BufferHandle,
        mut work: ReplayWork<'ctx>,
        flags: &mut [u8; 64],
    ) -> Result<()> {
        let c = self.context;
        let g = c.enter().map_err(|e| {
            self.failed = true;
            ws.mark_failed();
            c.poison();
            c.retain_driver();
            e
        })?;
        let blas = ws.blas()?;
        let op = (|| -> Result<()> {
            c.driver.api.copy_from(status, &[0u8; 64])?;
            c.driver.api.synchronize()?;
            for (shape, args) in &mut work.0 {
                self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(*shape, blas.stream(), args)?;
            }
            Ok(())
        })();
        let sync = blas.synchronize();
        let read = if sync.is_ok() { c.driver.api.copy_to(status, flags) } else { Ok(()) };
        let pop = g.finish();
        self.settle_replay(ws, (op, sync, read, pop), work)
    }
    /// Poison the context when any step of the replay failed; the launches are leaked when the device may still read
    /// them.
    fn settle_replay(
        &mut self,
        ws: &mut NativeBatchWorkspace<'ctx>,
        (op, sync, read, pop): (Result<()>, Result<()>, Result<()>, Result<()>),
        work: ReplayWork<'ctx>,
    ) -> Result<()> {
        if op.is_err() || sync.is_err() || read.is_err() || pop.is_err() {
            let c = self.context;
            self.failed = true;
            ws.mark_failed();
            c.poison();
            c.retain_driver();
            if sync.is_err() || pop.is_err() {
                std::mem::forget(work);
            }
            return combine(combine(combine(op, sync), read), pop);
        }
        Ok(())
    }
    fn check_replay_flags(&mut self, flags: &[u8; 64]) -> Result<()> {
        if flags[4..].iter().any(|x| *x != 0)
            || u32::from_le_bytes(flags[..4].try_into().map_err(|_| Error::InvalidSize)?) > 1
        {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
            return Err(Error::InvalidDriverValue("QSA replay finite flags"));
        }
        if flags[0] != 0 {
            return Err(Error::NonFiniteMmqOutput("QSA accepted index replay"));
        }
        Ok(())
    }
}

pub(super) fn launch_label(launch: &Launch) -> (usize, &'static str) {
    match launch {
        Launch::First => (1, "first"),
        Launch::Blocks(_) => (2, "blocks (pool)"),
        Launch::Tail => (3, "tail"),
        Launch::Rms(_) => (4, "rms"),
        Launch::Rope(_) => (5, "rope"),
        Launch::Split(_) => (6, "split"),
        Launch::Scan(_) => (7, "finite scan"),
        Launch::ScoreScan(_) => (8, "score scan"),
        later => launch_label_later(later),
    }
}

/// The labels of the launches after the eighth; every earlier variant is answered by `launch_label`.
fn launch_label_later(launch: &Launch) -> (usize, &'static str) {
    match launch {
        Launch::Round(_) => (9, "round"),
        Launch::Tc { .. } => (10, "tc scores"),
        Launch::ScoreTail(_) => (11, "score tail"),
        Launch::Topk(_) => (12, "topk"),
        Launch::DecodeAppend => (13, "decode append"),
        Launch::DecodeScores => (14, "decode scores"),
        Launch::DecodeRms(_) => (15, "decode rms"),
        // the last variant; the first eight never reach this function
        _ => (16, "decode rope"),
    }
}
