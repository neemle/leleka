//! Literal Original INT8 split-K decode/target-MTP attention, T1..3 (actual target/MTP miss-list bound).
//! Completion attests real full scans and a drained actual stream, not row provenance.
use crate::qsa_prompt_attention::QsaAttentionInputs;
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, LaunchGeometry, Module};
use crate::qsa_prompt_kv::{QsaKvSnapshot, QsaPromptKv, checked};
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
pub const QSA_NATIVE_DECODE_BYTES: usize = 53_899_268; //52,326,400B scratch +1,572,864B output +4B status
/// The split-K scratch, the merge grid (24 heads), the 6144-float query row and the finiteness scan of this decode are
/// the Flash-Next sizes. On another kernel set (Qwen4-35B has 16 heads) the merge would read partials of heads that do
/// not exist and take the rows at the wrong stride, so the decode refuses by name; the serving paths of Qwen4 do not
/// run it (STRA-414).
fn native_decode_geometry(dims: leleka_model_profile::Dims) -> Result<()> {
    if dims.heads == leleka_model_profile::FLASH_NEXT.geometry.dims().heads {
        Ok(())
    } else {
        Err(Error::InvalidDriverValue("QSA native decode is built for the Flash-Next head count only"))
    }
}
pub struct QsaNativeDecode<'ctx> {
    context: &'ctx Context<'ctx>,
    output: Option<DeviceBuffer<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<Module>,
    failed: bool,
}
pub struct QsaNativeDecodeCompletion<'loan, 'ctx> {
    owner: &'loan mut QsaNativeDecode<'ctx>,
    _kv: &'loan mut QsaPromptKv<'ctx>,
    _snapshot: &'loan QsaKvSnapshot,
    t: usize,
}
impl Context<'_> {
    pub fn qsa_native_decode(&self) -> Result<QsaNativeDecode<'_>> {
        QsaNativeDecode::new(self)
    }
}
impl<'ctx> QsaNativeDecode<'ctx> {
    fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let n = QSA_NATIVE_DECODE_BYTES + 128 * 1024 * 1024;
        if c.allocated_bytes().checked_add(n).is_none_or(|x| x > c.budget) || c.memory_info()?.0 < n {
            return Err(Error::BudgetExceeded);
        }
        let m = load_decode_module(c)?;
        let mut o = Self { context: c, output: None, scratch: None, status: None, module: Some(m), failed: false };
        if let Err(e) = o.allocate_buffers() {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    /// The output bank, the split-K scratch and the status word; at least 128 MiB of device memory must stay free.
    fn allocate_buffers(&mut self) -> Result<()> {
        let c = self.context;
        self.output = Some(c.allocate(1_572_864)?);
        self.scratch = Some(c.allocate(52_326_400)?);
        self.status = Some(c.allocate(4)?);
        if c.memory_info()?.0 < 128 * 1024 * 1024 {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.output.as_ref().map_or(0, DeviceBuffer::len)
            + self.status.as_ref().map_or(0, DeviceBuffer::len)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    fn validate(&self) -> Result<()> {
        if self.is_failed() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        checked(self.context, self.output.as_ref().ok_or(Error::ContextPoisoned)?, 1_572_864)?;
        checked(self.context, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)?;
        checked(self.context, self.scratch.as_ref().ok_or(Error::ContextPoisoned)?, 52_326_400)?;
        Ok(())
    }
    fn flags(&self) -> Result<u32> {
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?.copy_to_owned(4)?;
        Ok(u32::from_le_bytes(b.try_into().map_err(|_| Error::InvalidSize)?))
    }
    /// Enters the context; a failure poisons it, retains the driver and marks both owners failed.
    fn enter_or_fail(&mut self, w: &mut NativeBatchWorkspace<'ctx>) -> Result<crate::CurrentGuard<'ctx, 'ctx>> {
        match self.context.enter() {
            Ok(guard) => Ok(guard),
            Err(error) => {
                self.failed = true;
                w.mark_failed();
                self.context.poison();
                self.context.retain_driver();
                Err(error)
            }
        }
    }
    fn launch_pass(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        (index, geometry): (usize, LaunchGeometry),
        a: &mut Arguments,
    ) -> Result<()> {
        self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(index, geometry, w.blas()?.stream(), a)
    }
    /// Runs kernel `index` of the decode module on the workspace stream under the failure bookkeeping of the decode.
    fn run(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        index: usize,
        geometry: LaunchGeometry,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        let g = self.enter_or_fail(w)?;
        let dependency = self.context.driver.api.synchronize();
        let op = dependency.and_then(|()| self.launch_pass(w, (index, geometry), &mut a));
        let sync = w.blas()?.synchronize();
        let pop = g.finish();
        if sync.is_err() || pop.is_err() {
            std::mem::forget(a);
        }
        if op.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
            w.mark_failed();
        }
        combine(combine(op, sync), pop)
    }
    /// Q/IDs/steps must be genuine completed full producer buffers. Width is steps[3].
    /// Driver admission is whole shape/Context/alias and exact bounds; Root authenticates
    /// selected provenance/current origin before calling, and consumes only current rows.
    pub fn attend<'loan>(
        &'loan mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        kv: &'loan mut QsaPromptKv<'ctx>,
        snapshot: &'loan QsaKvSnapshot,
        inputs: &QsaAttentionInputs<'_, '_>,
    ) -> Result<QsaNativeDecodeCompletion<'loan, 'ctx>> {
        let t = inputs.t;
        self.validate()?;
        native_decode_geometry(self.context.dims())?;
        w.validate_context(self.context)?;
        kv.validate_context(self.context)?;
        kv.validate_snapshot(snapshot)?;
        let handles = self.admit_inputs(w, inputs, |b| kv.reject_alias(b))?;
        let (status, out) = self.guard_pass(w, handles, (t, snapshot.next_position()))?;
        let (pools, table, _) = kv.resolved_addresses(w, snapshot, inputs)?;
        self.attention_passes(w, (pools, table), handles, (status, out, t))?;
        Ok(QsaNativeDecodeCompletion { owner: self, _kv: kv, _snapshot: snapshot, t })
    }
    /// The 1..=3 query rows and the Q/IDs/steps owners: exact sizes, no alias with the KV, the workspace, this
    /// decode's own buffers or each other. Returns the three device addresses.
    fn admit_inputs(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        inputs: &QsaAttentionInputs<'_, '_>,
        reject_kv_alias: impl Fn(&DeviceBuffer<'_>) -> Result<()>,
    ) -> Result<[u64; 3]> {
        let (q, ids, steps, t) = (inputs.q, inputs.ids, inputs.steps, inputs.t);
        if !(1..=3).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let qh = checked(self.context, q, t * 6144 * 4)?;
        let ih = checked(self.context, ids, t * 2051 * 4)?;
        let sh = checked(self.context, steps, t * 4 * 4)?;
        for b in [q, ids, steps] {
            self.reject_input_alias(w, b, &reject_kv_alias)?;
        }
        reject_mutual_alias([q, ids, steps])?;
        Ok([qh, ih, sh])
    }
    /// `b` overlaps neither the KV, the workspace nor this decode's own buffers.
    fn reject_input_alias(
        &self,
        w: &NativeBatchWorkspace<'ctx>,
        b: &DeviceBuffer<'_>,
        reject_kv_alias: &impl Fn(&DeviceBuffer<'_>) -> Result<()>,
    ) -> Result<()> {
        reject_kv_alias(b)?;
        w.reject_alias(b.handle.ok_or(Error::ContextPoisoned)?, b.bytes)?;
        self.reject_own_alias(b)
    }
    /// `b` overlaps none of this decode's output, status or scratch buffers.
    fn reject_own_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        for own in self.output.iter().chain(self.status.iter()).chain(self.scratch.iter()) {
            if own.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                own.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    /// Pre-admission scan and fence are mandatory before selected IDs can address pools. Returns the status and
    /// output addresses.
    fn guard_pass(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        [qh, ih, sh]: [u64; 3],
        (t, end): (usize, usize),
    ) -> Result<(u64, u64)> {
        let (status, out) = self.zero_status()?;
        let guard = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(t as i32),
            Arg::I32(2051),
            Arg::I32(end as i32),
            Arg::U64(status),
        ])?;
        self.run(w, 0, LaunchGeometry::new([64, 1, 1], 256, 0), guard)?;
        let flags = self.flags()?;
        if flags & 2 != 0 {
            return Err(Error::InvalidQwenShape);
        }
        if flags & 1 != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok((status, out))
    }
    /// Zeroes the status word; returns its address and the output bank's.
    fn zero_status(&mut self) -> Result<(u64, u64)> {
        self.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0; 4])?;
        let status = checked(self.context, self.status.as_ref().ok_or(Error::ContextPoisoned)?, 4)?;
        let out =
            self.output.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?.qwen_address();
        Ok((status, out))
    }
    /// The split-K scratch's partial-output, max and sum spans.
    fn scratch_addresses(&self) -> Result<[u64; 3]> {
        let scratch = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        let handle = scratch.handle.ok_or(Error::ContextPoisoned)?;
        let pa = handle.qwen_address();
        let pm = handle.checked_subspan(scratch.bytes, 811008, 3168)?.qwen_address();
        let pl = handle.checked_subspan(scratch.bytes, 814176, 3168)?.qwen_address();
        Ok([pa, pm, pl])
    }
    /// Chunk, merge and finiteness passes over the resolved pools.
    fn attention_passes(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        (pools, table): ([u64; 4], u64),
        [qh, ih, sh]: [u64; 3],
        (status, out, t): (u64, u64, usize),
    ) -> Result<()> {
        let [pa, pm, pl] = self.scratch_addresses()?;
        // Each query owns817600B; internal checked offsets mirror original single scratch layout.
        let mut chunk = vec![Arg::U64(qh)];
        chunk.extend(pools.map(Arg::U64));
        chunk.extend([Arg::U64(table), Arg::U64(ih), Arg::U64(sh), Arg::I32(2), Arg::I32(4), Arg::F32(1.0 / 16.0)]);
        chunk.extend([Arg::U64(pa), Arg::U64(pm), Arg::U64(pl), Arg::I32(33), Arg::I32(2051), Arg::I64(204400)]);
        self.run(w, 1, LaunchGeometry::new([33, 2, t as u32], 256, 0), Arguments::new(chunk)?)?;
        let merge = vec![Arg::U64(pa), Arg::U64(pm), Arg::U64(pl), Arg::I32(33), Arg::U64(out), Arg::I64(204400)];
        self.run(w, 2, LaunchGeometry::new([24, t as u32, 1], 256, 0), Arguments::new(merge)?)?;
        let scan = Arguments::new(vec![Arg::U64(out), Arg::I32((t * 6144) as i32), Arg::U64(status)])?;
        self.run(w, 3, LaunchGeometry::new([64, 1, 1], 256, 0), scan)?;
        if self.flags()? != 0 {
            return Err(Error::NonFiniteMmqOutput("qsa-prompt-attention"));
        }
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut r = Ok(());
        if let Some(m) = self.module.take() {
            if self.context.is_poisoned() {
                std::mem::forget(m);
                r = Err(Error::ContextPoisoned);
            } else {
                match self.context.enter() {
                    Ok(g) => {
                        r = combine(m.close(), g.finish());
                    }
                    Err(e) => {
                        std::mem::forget(m);
                        r = Err(e);
                    }
                }
            }
        }
        if let Some(b) = self.scratch.take() {
            r = combine(r, b.release());
        }
        if let Some(b) = self.status.take() {
            r = combine(r, b.release());
        }
        if let Some(b) = self.output.take() {
            r = combine(r, b.release());
        }
        r
    }
}
impl Drop for QsaNativeDecode<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl QsaNativeDecodeCompletion<'_, '_> {
    pub fn rows(&self) -> usize {
        self.t
    }
    /// The bank is a real whole64-row allocation; active rows are separately checked.
    /// No fabricated DeviceBuffer or public raw subspan is returned.
    pub fn with_output<R>(&self, f: impl FnOnce(&DeviceBuffer<'_>, usize) -> Result<R>) -> Result<R> {
        self.owner.validate()?;
        f(self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?, self.t)
    }
    pub fn into_values(self) -> Result<Box<[f32]>> {
        self.owner.validate()?;
        let mut all = Vec::new();
        all.try_reserve_exact(self.t * 6144 * 4).map_err(|_| Error::HostAllocation)?;
        all.resize(self.t * 6144 * 4, 0);
        crate::qsa_prompt_kv::read_range(self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?, 0, &mut all)?;
        let mut values = Vec::new();
        values.try_reserve_exact(self.t * 6144).map_err(|_| Error::HostAllocation)?;
        for b in all[..self.t * 6144 * 4].chunks_exact(4) {
            values.push(f32::from_le_bytes(b.try_into().map_err(|_| Error::InvalidSize)?));
        }
        Ok(values.into_boxed_slice())
    }
}

/// No two of the inputs overlap.
fn reject_mutual_alias(inputs: [&DeviceBuffer<'_>; 3]) -> Result<()> {
    for a in inputs {
        for b in inputs {
            if !std::ptr::eq(a, b)
                && a.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    a.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                )
            {
                return Err(Error::OutputAliasesInput);
            }
        }
    }
    Ok(())
}

/// Enters the context and loads the decode module there; a failed pop poisons the context.
fn load_decode_module(c: &Context<'_>) -> Result<Module> {
    let g = c.enter().map_err(|error| {
        c.poison();
        c.retain_driver();
        error
    })?;
    let load = Module::load(
        include_bytes!("qsa_native_decode.ptx"),
        &[
            c"leleka_qsa_prompt_guard",
            c"leleka_qsa_decode_chunk",
            c"leleka_qsa_decode_merge",
            c"leleka_qsa_prompt_output_guard",
        ],
    );
    let pop = g.finish();
    match load {
        Ok(m) => {
            if let Err(e) = pop {
                c.poisoned.set(true);
                std::mem::forget(m);
                return Err(e);
            }
            Ok(m)
        }
        Err(e) => combine(Err(e), pop),
    }
}

mod resident_decode;
pub use resident_decode::OriginalQsaResidentDecodeCompletion;

#[cfg(test)]
mod native_decode_geometry_tests {
    use super::native_decode_geometry;
    use leleka_model_profile::{FLASH_NEXT, QWEN4_35B};

    #[test]
    fn the_decode_runs_on_the_flash_next_heads_and_refuses_the_other_kernel_sets_by_name() {
        assert!(native_decode_geometry(FLASH_NEXT.geometry.dims()).is_ok());
        assert!(native_decode_geometry(QWEN4_35B.geometry.dims()).is_err());
    }
}
