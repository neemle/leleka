//! Result side of the QSA prompt index workspace: device-to-host readback of the final index state (pooled, tail,
//! dead rows, finite-checked), the accessors of states, prefixes and selections, and the close/Drop paths.

use super::{
    Context, DeviceBuffer, Error, QsaPromptIndexPrefix, QsaPromptIndexState, QsaPromptIndexWorkspace,
    QsaPromptSelection, Result, combine, ffi,
};

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    pub(super) fn read(&mut self, h: ffi::BufferHandle, n: usize) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
        bytes.resize(n, 0);
        let g = self.context.enter().map_err(|error| {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
            error
        })?;
        let copy = self.context.driver.api.copy_to(h, &mut bytes);
        let sync = self.context.driver.api.synchronize();
        let pop = g.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget(bytes);
            return combine(combine(copy, sync), pop).map(|()| unreachable!("failed readback remains primary"));
        }
        combine(combine(copy, sync), pop)?;
        Ok(bytes)
    }
    pub(super) fn final_state(&mut self, p0: usize, t: usize, initial_tail: &[f32]) -> Result<QsaPromptIndexState> {
        self.final_state_with(p0, t, initial_tail, None)
    }
    /// Reads back pooled, tail, dead and the rounded rows; `raw` overrides the workspace's own raw span.
    pub(super) fn final_state_with(
        &mut self,
        p0: usize,
        t: usize,
        initial_tail: &[f32],
        raw: Option<ffi::BufferHandle>,
    ) -> Result<QsaPromptIndexState> {
        let end = p0 + t;
        let sizes = [(end / 4 + 1) * 128 * 4, 384 * 4, 128 * 4];
        let mut values: Vec<Box<[f32]>> = Vec::new();
        values.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        for (i, size) in sizes.into_iter().enumerate() {
            let h = self.handle(i, size)?;
            values.push(self.read_finite(h, size, "QSA final index")?);
        }
        let h = match raw {
            Some(h) => h,
            None => self.handle(4, t * 128 * 4)?,
        };
        let rounded = self.read_finite(h, t * 128 * 4, "QSA rounded index rows")?;
        let mut old_tail = [0.0; 384];
        old_tail.copy_from_slice(initial_tail);
        let (end, p0, t) = (end as u32, p0 as u32, t as u32);
        let [pooled, tail, dead] = [values.remove(0), values.remove(0), values.remove(0)];
        Ok(QsaPromptIndexState { end, p0, t, initial_tail: old_tail, rounded, pooled, tail, dead })
    }
    /// Reads `bytes` of f32 values from the device and rejects any non-finite one.
    fn read_finite(&mut self, h: ffi::BufferHandle, bytes: usize, what: &'static str) -> Result<Box<[f32]>> {
        let raw = self.read(h, bytes)?;
        let mut v = Vec::new();
        v.try_reserve_exact(bytes / 4).map_err(|_| Error::HostAllocation)?;
        v.extend(raw.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
        if v.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput(what));
        }
        Ok(v.into_boxed_slice())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        self.failed = true;
        if let Some(m) = self.late.take() {
            result = combine(result, self.close_owned(m, |m| m.close()));
        }
        if let Some(m) = self.module.take() {
            result = combine(result, self.close_owned(m, |m| m.close()));
        }
        for b in &mut self.buffers {
            if let Some(b) = b.take() {
                result = combine(result, close_buffer(self.context, b));
            }
        }
        if result.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        result
    }
    /// Closes a kernel module under the context guard, or leaks it when the context is unusable.
    fn close_owned<M>(&self, m: M, close: impl FnOnce(M) -> Result<()>) -> Result<()> {
        if self.context.is_poisoned() {
            std::mem::forget(m);
            return Err(Error::ContextPoisoned);
        }
        match self.context.enter() {
            Ok(g) => combine(close(m), g.finish()),
            Err(e) => {
                std::mem::forget(m);
                Err(e)
            }
        }
    }
}
fn close_buffer<'ctx>(context: &Context<'ctx>, b: DeviceBuffer<'ctx>) -> Result<()> {
    if context.is_poisoned() {
        std::mem::forget(b);
        return Err(Error::ContextPoisoned);
    }
    b.release()
}
impl Drop for QsaPromptIndexWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl QsaPromptIndexPrefix<'_> {
    pub fn end_position(&self) -> u32 {
        self.end
    }
    pub fn pooled(&self) -> &[f32] {
        &self.state.pooled[..self.end as usize / 4 * 128]
    }
    pub fn tail(&self) -> &[f32] {
        &self.tail
    }
    pub fn dead(&self) -> &[f32] {
        &self.state.dead
    }
}
impl QsaPromptIndexState {
    pub fn completed_prefix(&self, rows: u32) -> Result<QsaPromptIndexPrefix<'_>> {
        if rows == 0 || rows > self.t {
            return Err(Error::InvalidQwenShape);
        }
        let mut tail = self.initial_tail;
        for row in 0..rows as usize {
            let slot = (self.p0 as usize + row) % 4;
            if slot < 3 {
                tail[slot * 128..(slot + 1) * 128].copy_from_slice(&self.rounded[row * 128..(row + 1) * 128]);
            }
        }
        Ok(QsaPromptIndexPrefix { state: self, end: self.p0 + rows, tail })
    }
    pub fn end_position(&self) -> u32 {
        self.end
    }
    pub fn pooled(&self) -> &[f32] {
        &self.pooled
    }
    pub fn tail(&self) -> &[f32] {
        &self.tail
    }
    pub fn dead(&self) -> &[f32] {
        &self.dead
    }
}
impl QsaPromptSelection<'_, '_> {
    pub fn rows(&self) -> u32 {
        self.t
    }
    pub fn first_position(&self) -> u32 {
        self.p0
    }
    pub fn final_index(&self) -> &QsaPromptIndexState {
        &self.state
    }
    pub fn with_completed_buffers<T>(
        &self,
        f: impl FnOnce(&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>) -> Result<T>,
    ) -> Result<T> {
        if self.owner.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        f(
            self.outputs[2].as_ref().ok_or(Error::ContextPoisoned)?,
            self.outputs[3].as_ref().ok_or(Error::ContextPoisoned)?,
            self.outputs[4].as_ref().ok_or(Error::ContextPoisoned)?,
        )
    }
    pub fn with_completed_kv<T>(&self, f: impl FnOnce(&DeviceBuffer<'_>, &DeviceBuffer<'_>) -> Result<T>) -> Result<T> {
        if self.owner.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        f(
            self.outputs[0].as_ref().ok_or(Error::ContextPoisoned)?,
            self.outputs[1].as_ref().ok_or(Error::ContextPoisoned)?,
        )
    }
}
impl QsaPromptSelection<'_, '_> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        for b in &mut self.outputs {
            if let Some(b) = b.take() {
                let close = if self.owner.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    b.release()
                };
                if close.is_err() {
                    self.owner.failed = true;
                    self.owner.context.poison();
                    self.owner.context.retain_driver();
                }
                result = combine(result, close);
            }
        }
        result
    }
}
impl Drop for QsaPromptSelection<'_, '_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
