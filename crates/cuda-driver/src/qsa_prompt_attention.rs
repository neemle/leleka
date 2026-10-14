//! Literal Original selected INT8 v2 MMA/exp2 prompt attention, admitted T1..8192.
//! Completion attests real full scans and a drained actual stream, not row provenance.
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, Module};
use crate::qsa_prompt_kv::{QsaKvSnapshot, QsaPromptKv, QsaPromptStage, checked};
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
/// Actual whole borrowed producer buffers; never a selection/finite certificate.
pub struct QsaAttentionInputs<'loan, 'buffers> {
    pub(crate) q: &'loan DeviceBuffer<'buffers>,
    pub(crate) ids: &'loan DeviceBuffer<'buffers>,
    pub(crate) steps: &'loan DeviceBuffer<'buffers>,
    pub(crate) t: usize,
}
impl<'loan, 'buffers> QsaAttentionInputs<'loan, 'buffers> {
    pub fn new(
        q: &'loan DeviceBuffer<'buffers>,
        ids: &'loan DeviceBuffer<'buffers>,
        steps: &'loan DeviceBuffer<'buffers>,
        t: usize,
    ) -> Result<Self> {
        if !(1..=8192).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        checked(q.context, q, t * 6144 * 4)?;
        checked(q.context, ids, t * 2051 * 4)?;
        checked(q.context, steps, t * 4 * 4)?;
        Ok(Self { q, ids, steps, t })
    }
}
pub const QSA_PROMPT_ATTENTION_BYTES: usize = 1_572_868; //64*6144 F32 +4B status
pub struct QsaPromptAttention<'ctx> {
    capacity: usize,
    context: &'ctx Context<'ctx>,
    output: Option<DeviceBuffer<'ctx>>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<Module>,
    failed: bool,
}
pub struct QsaPromptAttentionCompletion<'loan, 'ctx> {
    owner: &'loan mut QsaPromptAttention<'ctx>,
    _stage: &'loan QsaPromptStage<'ctx>,
    _snapshot: &'loan QsaKvSnapshot,
    t: usize,
}
impl Context<'_> {
    pub fn qsa_prompt_attention(&self) -> Result<QsaPromptAttention<'_>> {
        QsaPromptAttention::new(self)
    }
    pub fn qsa_prompt_attention_for_capacity(&self,capacity:usize)->Result<QsaPromptAttention<'_>> {
        QsaPromptAttention::new_capacity(self,capacity)
    }
}
impl<'ctx> QsaPromptAttention<'ctx> {
    fn new(c: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_capacity(c,64)
    }
    fn new_capacity(c:&'ctx Context<'ctx>,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidQwenShape);}
        if c.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let output_bytes=capacity.checked_mul(6144*4).ok_or(Error::BudgetExceeded)?;
        let n = output_bytes.checked_add(4+128*1024*1024).ok_or(Error::BudgetExceeded)?;
        if c.allocated_bytes()
            .checked_add(n)
            .is_none_or(|x| x > c.budget)
            || c.memory_info()?.0 < n
        {
            return Err(Error::BudgetExceeded);
        }
        let g = c.enter()?;
        let load = Module::load(
            include_bytes!("qsa_prompt_attention.ptx"),
            &[
                c"leleka_qsa_prompt_guard",
                c"leleka_qsa_prompt_attn",
                c"leleka_qsa_prompt_output_guard",
            ],
        );
        let pop = g.finish();
        let m = match load {
            Ok(m) => {
                if let Err(e) = pop {
                    c.poisoned.set(true);
                    std::mem::forget(m);
                    return Err(e);
                }
                m
            }
            Err(e) => return combine(Err(e), pop),
        };
        let mut o = Self {
            capacity, context: c,
            output: None,
            status: None,
            module: Some(m),
            failed: false,
        };
        let r = (|| {
            o.output = Some(c.allocate(output_bytes)?);
            o.status = Some(c.allocate(4)?);
            if c.memory_info()?.0 < 128 * 1024 * 1024 {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = r {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub fn prompt_device_bytes(capacity:usize)->Result<usize> {if !(1..=8192).contains(&capacity){return Err(Error::InvalidQwenShape);}Ok(capacity*6144*4+4)}
    pub fn capacity(&self)->usize {self.capacity}
    pub fn allocated_bytes(&self) -> usize {
        self.output.as_ref().map_or(0, DeviceBuffer::len)
            + self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    fn validate(&self) -> Result<()> {
        if self.is_failed() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        checked(
            self.context,
            self.output.as_ref().ok_or(Error::ContextPoisoned)?,
            self.capacity * 6144 * 4,
        )?;
        checked(
            self.context,
            self.status.as_ref().ok_or(Error::ContextPoisoned)?,
            4,
        )?;
        Ok(())
    }
    fn flags(&self) -> Result<u32> {
        let b = self
            .status
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .copy_to_owned(4)?;
        Ok(u32::from_le_bytes(
            b.try_into().map_err(|_| Error::InvalidSize)?,
        ))
    }
    fn run(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        index: usize,
        grid: [u32; 3],
        block: u32,
        shared: u32,
        mut a: Arguments,
    ) -> Result<()> {
        self.validate()?;
        w.validate_context(self.context)?;
        let g = self.context.enter()?;
        let dependency = self.context.driver.api.synchronize();
        let op = dependency.and_then(|()| {
            self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                index,
                grid,
                block,
                shared,
                w.blas()?.stream(),
                &mut a,
            )
        });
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
        stage: &'loan QsaPromptStage<'ctx>,
        kv: &QsaPromptKv<'ctx>,
        snapshot: &'loan QsaKvSnapshot,
        inputs: &QsaAttentionInputs<'_, '_>,
    ) -> Result<QsaPromptAttentionCompletion<'loan, 'ctx>> {
        let (q, ids, steps, t) = (inputs.q, inputs.ids, inputs.steps, inputs.t);
        self.validate()?;
        w.validate_context(self.context)?;
        stage.validate(self.context)?;
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let qh = checked(self.context, q, t * 6144 * 4)?;
        let ih = checked(self.context, ids, t * 2051 * 4)?;
        let sh = checked(self.context, steps, t * 4 * 4)?;
        for b in [q, ids, steps] {
            stage.reject_alias(b)?;
            w.reject_alias(b.handle.ok_or(Error::ContextPoisoned)?, b.bytes)?;
            for own in self.output.iter().chain(self.status.iter()) {
                if own.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    own.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        for a in [q, ids, steps] {
            for b in [q, ids, steps] {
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
        let (pools, table, end) = stage.completed_addresses(kv, snapshot)?;
        self.status
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .copy_from(&[0; 4])?;
        let status = checked(
            self.context,
            self.status.as_ref().ok_or(Error::ContextPoisoned)?,
            4,
        )?;
        let out = self
            .output
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .handle
            .ok_or(Error::ContextPoisoned)?
            .qwen_address();
        // Pre-admission scan and fence are mandatory before selected IDs can address pools.
        let guard = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(t as i32),
            Arg::I32(2051),
            Arg::I32(end as i32),
            Arg::U64(status),
        ])?;
        self.run(w, 0, [64, 1, 1], 256, 0, guard)?;
        let flags = self.flags()?;
        if flags & 2 != 0 {
            return Err(Error::InvalidQwenShape);
        }
        if flags & 1 != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(pools[0]),
            Arg::U64(pools[1]),
            Arg::U64(pools[2]),
            Arg::U64(pools[3]),
            Arg::U64(table),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(2),
            Arg::I32(4),
            Arg::F32(1.442_695_0_f32 / 16.0),
            Arg::U64(out),
            Arg::I32(2051),
        ])?;
        self.run(w, 1, [t as u32, 2, 1], 128, 45584, args)?;
        let scan = Arguments::new(vec![
            Arg::U64(out),
            Arg::I32((t * 6144) as i32),
            Arg::U64(status),
        ])?;
        self.run(w, 2, [64, 1, 1], 256, 0, scan)?;
        if self.flags()? != 0 {
            return Err(Error::NonFiniteMmqOutput("qsa-prompt-attention"));
        }
        Ok(QsaPromptAttentionCompletion {
            owner: self,
            _stage: stage,
            _snapshot: snapshot,
            t,
        })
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
        if let Some(b) = self.status.take() {
            r = combine(r, b.release());
        }
        if let Some(b) = self.output.take() {
            r = combine(r, b.release());
        }
        r
    }
}
impl Drop for QsaPromptAttention<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl QsaPromptAttentionCompletion<'_, '_> {
    pub fn rows(&self) -> usize {
        self.t
    }
    /// The bank is a real whole admitted-capacity allocation; active rows are separately checked.
    /// No fabricated DeviceBuffer or public raw subspan is returned.
    pub fn with_output<R>(
        &self,
        f: impl FnOnce(&DeviceBuffer<'_>, usize) -> Result<R>,
    ) -> Result<R> {
        self.owner.validate()?;
        f(
            self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?,
            self.t,
        )
    }
    pub fn into_values(self) -> Result<Box<[f32]>> {
        self.owner.validate()?;
        let mut all = Vec::new();
        all.try_reserve_exact(self.t * 6144 * 4)
            .map_err(|_| Error::HostAllocation)?;
        all.resize(self.t * 6144 * 4, 0);
        crate::qsa_prompt_kv::read_range(
            self.owner.output.as_ref().ok_or(Error::ContextPoisoned)?,
            0,
            &mut all,
        )?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(self.t * 6144)
            .map_err(|_| Error::HostAllocation)?;
        for b in all[..self.t * 6144 * 4].chunks_exact(4) {
            values.push(f32::from_le_bytes(
                b.try_into().map_err(|_| Error::InvalidSize)?,
            ));
        }
        Ok(values.into_boxed_slice())
    }
}

#[path = "qsa_prompt_device_attention.rs"]
mod device_attention;

#[path="qsa_resident_attention.rs"]
mod resident_attention;

pub use resident_attention::OriginalQsaResidentAttention;
