//! Literal Original BF16/cuBLAS PLE projection plus causal native postops.
//! Actual row products carry transport/finite evidence only, never a PleOwner,
//! binding, token, position, journal or session capability.
use crate::ple_batch_ffi::{BatchArg as A, Blas, KernelArguments, KernelModule};
use crate::{
    Context, DeviceBuffer, Error, NativeBatchWorkspace, PleClosedRefusal, PleClosedWeights, Result,
    combine, ffi::BufferHandle,
};
use std::ffi::CStr;

const SIZES: [usize; 15] = [
    655360, 2621440, 368640, 2621440, 655360, 2621440, 2621440, 1024, 2621440, 2621440, 2621440,
    23592960, 327680, 327680, 2560,
];
pub const PLE_BATCH_QUEUE_BYTES: usize = 44_281_344;
const RESERVE: usize = 128 * 1024 * 1024;
const REFUSALS: [PleClosedRefusal; 10] = [
    PleClosedRefusal::Key,
    PleClosedRefusal::Value,
    PleClosedRefusal::KeyNorm,
    PleClosedRefusal::QueryNorm,
    PleClosedRefusal::Gate,
    PleClosedRefusal::Gated,
    PleClosedRefusal::Normalized,
    PleClosedRefusal::Conv,
    PleClosedRefusal::History,
    PleClosedRefusal::Streams,
];
const ENTRIES: [&CStr; 7] = [
    c"ple_rms",
    c"ple_gate",
    c"ple_broadcast",
    c"ple_conv",
    c"ple_history",
    c"ple_snapshots",
    c"ple_finite",
];
// Root must replace BOTH with an actual compiled asset+SHA after source intake.
// The placeholder never becomes a runnable success stand-in.
const PACK_ENTRIES: [&CStr; 1] = [c"ple_pack"];
const PTX_SHA256: Option<[u8; 32]> = Some([95, 165, 201, 48, 244, 12, 180, 157, 158, 121, 163, 94, 25, 17, 198, 133, 129, 249, 44, 9, 119, 80, 239, 242, 140, 36, 94, 40, 112, 150, 74, 64]);
const PACK_PTX_SHA256: Option<[u8; 32]> = Some([1, 89, 40, 237, 226, 2, 66, 198, 49, 81, 48, 123, 213, 2, 191, 152, 244, 251, 88, 11, 173, 43, 125, 52, 114, 238, 187, 161, 18, 149, 48, 179]);
const PACK_PTX_BYTES: Option<usize> = Some(8276);
const PACK_PTX: &[u8] = concat!(include_str!("ple_bf16_pack.ptx"), "\0").as_bytes();
const PTX_BYTES: Option<usize> = Some(19699);
const PTX: &[u8] = concat!(include_str!("ple_native_batch.ptx"), "\0").as_bytes();
fn assets() -> Result<[&'static [u8]; 2]> {
    let expected = PTX_SHA256.ok_or(Error::UnsupportedQwenOperation)?;
    let bytes = PTX_BYTES.ok_or(Error::UnsupportedQwenOperation)?;
    if bytes.checked_add(1) != Some(PTX.len())
        || PTX.last() != Some(&0)
        || PTX[..bytes].contains(&0)
        || !PTX[..bytes].is_ascii()
        || crate::qwen_ffi::sha256(&PTX[..bytes]) != expected
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    let expected = PACK_PTX_SHA256.ok_or(Error::UnsupportedQwenOperation)?;
    let bytes = PACK_PTX_BYTES.ok_or(Error::UnsupportedQwenOperation)?;
    if bytes.checked_add(1) != Some(PACK_PTX.len())
        || PACK_PTX.last() != Some(&0)
        || PACK_PTX[..bytes].contains(&0)
        || !PACK_PTX[..bytes].is_ascii()
        || crate::qwen_ffi::sha256(&PACK_PTX[..bytes]) != expected
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok([PACK_PTX, PTX])
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleBf16Mode {
    HighOnly,
    HighAndLow,
}
pub struct PleBatchQueue<'ctx> {
    capacity: usize, sizes: [usize;15],
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 15],
    pack_module: Option<KernelModule>,
    module: Option<KernelModule>,
    mode: PleBf16Mode,
    failed: bool,
}
pub struct PleBatchRow {
    pub streams: Box<[f32]>,
    pub history: Box<[f32]>,
}
pub struct PleBatchCompletion<'loan, 'ctx> {
    owner: &'loan mut PleBatchQueue<'ctx>,
    rows: usize,
    next: usize,
    flags: Box<[u32]>,
}
impl PleBatchCompletion<'_, '_> {
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// Earliest chronological row, then the original ten-stage guard order.
    pub fn numerical_refusal(&self) -> Option<(usize, PleClosedRefusal)> {
        self.flags
            .iter()
            .enumerate()
            .find_map(|(i, flag)| (*flag != 0).then_some((i / 10, REFUSALS[i % 10])))
    }
    /// Single-use chronological consumption, from the actual completed whole
    /// result and history snapshot owners. None means the recorded numerical
    /// refusal; no numerical error is reclassified as CUDA transport failure.
    pub fn take_row(&mut self, index: usize) -> Result<Option<PleBatchRow>> {
        if index != self.next || index >= self.rows {
            return Err(Error::InvalidQwenShape);
        }
        if self.numerical_refusal().is_some() {
            return Ok(None);
        }
        let handles = self.owner.handles()?;
        let streams = handles[1].checked_subspan(self.owner.sizes[1], index * 40960, 40960)?;
        let history = handles[11].checked_subspan(self.owner.sizes[11], index * 368640, 368640)?;
        let mut sb = staging(40960)?;
        let mut hb = staging(368640)?;
        let mut sv = float_owner(10240)?;
        let mut hv = float_owner(92160)?;
        let context = self.owner.context;
        let guard = context.enter()?;
        let mut operation = context.driver.api.copy_to(streams, &mut sb);
        if operation.is_ok() {
            operation = context.driver.api.copy_to(history, &mut hb);
        }
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.owner.failed = true;
            context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((sb, hb, sv, hv));
            context.retain_driver();
            // Those genuine owners were retained, so no later statement may
            // borrow them even if a compiler cannot infer the failed drain.
            return combine(combine(operation, sync), pop)
                .and_then(|()| Err(Error::ContextPoisoned));
        }
        combine(combine(operation, sync), pop)?;
        decode(&sb, &mut sv);
        decode(&hb, &mut hv);
        self.next += 1;
        Ok(Some(PleBatchRow {
            streams: sv.into_boxed_slice(),
            history: hv.into_boxed_slice(),
        }))
    }
}
impl Context<'_> {
    pub fn ple_batch_queue(&self, mode: PleBf16Mode) -> Result<PleBatchQueue<'_>> {
        PleBatchQueue::new(self, mode)
    }
    pub fn ple_batch_queue_for_prompt(&self, mode:PleBf16Mode, capacity:usize)->Result<PleBatchQueue<'_>> {
        PleBatchQueue::new_capacity(self,mode,capacity)
    }
}
impl<'ctx> PleBatchQueue<'ctx> {
    fn new(context: &'ctx Context<'ctx>, mode: PleBf16Mode) -> Result<Self> {
        Self::new_capacity(context,mode,64)
    }
    fn new_capacity(context:&'ctx Context<'ctx>,mode:PleBf16Mode,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidQwenShape);}
        let mut sizes=SIZES; for (i,size) in sizes.iter_mut().enumerate() {if i!=2 {*size=(*size/64).checked_mul(capacity).ok_or(Error::BudgetExceeded)?;}}
        let ptx = assets()?; // explicit pending refusal before any allocation/module.
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let required = sizes.iter().try_fold(0usize,|sum,n|sum.checked_add(*n).ok_or(Error::BudgetExceeded))?
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            capacity, sizes, context,
            buffers: std::array::from_fn(|_| None),
            pack_module: None,
            module: None,
            mode,
            failed: false,
        };
        let operation = (|| {
            for (i, bytes) in sizes.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(bytes)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                owner.pack_module = Some(KernelModule::load(ptx[0], &PACK_ENTRIES)?);
                owner.module = Some(KernelModule::load(ptx[1], &ENTRIES)?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            combine(load, pop)?;
            owner.handles()?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(error) = operation {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    pub fn prompt_device_bytes(capacity:usize)->Result<usize> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidQwenShape);}
        Ok(368640+(PLE_BATCH_QUEUE_BYTES-368640)/64*capacity)
    }
    pub fn capacity(&self)->usize {self.capacity}
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.handles().map(|_| ())
    }
    fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers[i].as_ref().ok_or(Error::ContextPoisoned)
    }
    fn handles(&self) -> Result<[BufferHandle; 15]> {
        if self.is_failed() || self.module.is_none() || self.pack_module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 15];
        for (i, bytes) in self.sizes.into_iter().enumerate() {
            let b = self.buffer(i)?;
            if !std::ptr::eq(b.context, self.context) {
                return Err(Error::ContextMismatch);
            }
            if b.bytes != bytes {
                return Err(Error::InvalidQwenShape);
            }
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            h.validate_projection_extent(bytes, 4)?;
            for (j, other) in handles.iter().take(i).enumerate() {
                if h.overlaps(bytes, *other, self.sizes[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            handles[i] = h;
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    fn weight(&self, w: &DeviceBuffer<'_>, bytes: usize, alignment: u64) -> Result<BufferHandle> {
        if !std::ptr::eq(w.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if w.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = w.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, alignment)?;
        for (owned, count) in self.handles()?.into_iter().zip(self.sizes) {
            if h.overlaps(bytes, owned, count) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    /// Literal original batch profile, explicit hi-only or hi+low; no automatic
    /// equivalence to the old F32 MMVF reduction is asserted. Actual binding,
    /// row/position/history provenance must be supplied by the runtime caller.
    pub fn compose<'loan>(
        &'loan mut self,
        workspace: &mut NativeBatchWorkspace<'_>,
        weights: PleClosedWeights<'_, '_>,
        embedding: &[f32],
        streams: &[f32],
        history: &[f32],
    ) -> Result<PleBatchCompletion<'loan, 'ctx>> {
        workspace.validate_context(self.context)?;
        let h = self.handles()?;
        for (handle, bytes) in h.into_iter().zip(self.sizes) {
            workspace.reject_alias(handle, bytes)?;
        }
        if !embedding.len().is_multiple_of(2560) {
            return Err(Error::InvalidQwenShape);
        }
        let rows = embedding.len() / 2560;
        if !(1..=self.capacity).contains(&rows) || streams.len() != rows * 10240 || history.len() != 92160 {
            return Err(Error::InvalidQwenShape);
        }
        if embedding
            .iter()
            .chain(streams)
            .chain(history)
            .any(|v| !v.is_finite())
        {
            return Err(Error::InvalidDriverValue("PLE batch source finite"));
        }
        let key = self.weight(weights.key, 52428800, 2)?;
        let value = self.weight(weights.value, 13107200, 2)?;
        let mut aux = [h[0]; 4];
        for (i, w) in weights.aux.iter().enumerate() {
            aux[i] = self.weight(
                w,
                if i == 3 { 81920 } else { 40960 },
                if i == 3 { 2 } else { 4 },
            )?;
        }
        for (weight, bytes) in [
            (key, 52428800),
            (value, 13107200),
            (aux[0], 40960),
            (aux[1], 40960),
            (aux[2], 40960),
            (aux[3], 81920),
        ] {
            workspace.reject_alias(weight, bytes)?;
        }
        let t = rows as i32;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(24)
            .map_err(|_| Error::HostAllocation)?;
        let pack_low = if self.mode == PleBf16Mode::HighAndLow {
            A::Address(h[13])
        } else {
            A::NullAddress
        };
        push(
            &mut commands,
            0,
            (rows * 2560).div_ceil(256) as u32,
            256,
            vec![
                A::Address(h[0]),
                A::Address(h[12]),
                pack_low,
                A::I64(i64::from(t) * 2560),
            ],
        );
        for (out, n, w) in [(3, 10240, key), (4, 2560, value)] {
            commands.push(Command::Gemm {
                input: h[12],
                weight: w,
                output: h[out],
                rows: t,
                n,
                alpha: 1.0,
                beta: 0.0,
            });
            if self.mode == PleBf16Mode::HighAndLow {
                commands.push(Command::Gemm {
                    input: h[13],
                    weight: w,
                    output: h[out],
                    rows: t,
                    n,
                    alpha: 1.0,
                    beta: 1.0,
                });
            }
            scan(
                &mut commands,
                h[out],
                h[14],
                n,
                t,
                if out == 3 { 0 } else { 1 },
            );
        }
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[3]), A::Address(aux[0]), A::Address(h[5])],
        );
        scan(&mut commands, h[5], h[14], 10240, t, 2);
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[1]), A::Address(aux[1]), A::Address(h[6])],
        );
        scan(&mut commands, h[6], h[14], 10240, t, 3);
        push(
            &mut commands,
            2,
            (rows * 4) as u32,
            512,
            vec![
                A::Address(h[5]),
                A::Address(h[6]),
                A::Address(h[7]),
                A::F32(1.0 / 2560.0f32.sqrt()),
            ],
        );
        scan(&mut commands, h[7], h[14], 4, t, 4);
        push(
            &mut commands,
            3,
            (rows * 40) as u32,
            256,
            vec![
                A::Address(h[4]),
                A::Address(h[7]),
                A::Address(h[8]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[8], h[14], 10240, t, 5);
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[8]), A::Address(aux[2]), A::Address(h[9])],
        );
        scan(&mut commands, h[9], h[14], 10240, t, 6);
        push(
            &mut commands,
            4,
            (rows * 40) as u32,
            256,
            vec![
                A::Address(h[2]),
                A::Address(h[9]),
                A::Address(aux[3]),
                A::Address(h[1]),
                A::Address(h[8]),
                A::Address(h[10]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[10], h[14], 10240, t, 7);
        push(
            &mut commands,
            6,
            (rows * 360) as u32,
            256,
            vec![
                A::Address(h[2]),
                A::Address(h[9]),
                A::Address(h[11]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[11], h[14], 92160, t, 8);
        push(
            &mut commands,
            5,
            40,
            256,
            vec![A::Address(h[2]), A::Address(h[9]), A::I32(t)],
        );
        scan(&mut commands, h[1], h[14], 10240, t, 9);
        let e = float_staging(embedding)?;
        let s = float_staging(streams)?;
        let p = float_staging(history)?;
        let zero = staging(rows * 40)?;
        let mut statuses = staging(rows * 40)?;
        let mut flags = Vec::new();
        flags
            .try_reserve_exact(rows * 10)
            .map_err(|_| Error::HostAllocation)?;
        flags.resize(rows * 10, 0);
        let context = self.context;
        let guard = context.enter()?;
        let mut operation = context.driver.api.copy_from(h[0], &e);
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[1], &s);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[2], &p);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[14], &zero);
        }
        // Synchronous pageable H2D may return after staging before device DMA.
        // The private NON_BLOCKING vendor stream has no implicit default-stream
        // dependency: prove completion of real source uploads before enqueuing.
        if operation.is_ok() {
            operation = context.driver.api.synchronize();
        }
        let blas = workspace.blas()?;
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let pack = self.pack_module.as_ref().ok_or(Error::ContextPoisoned)?;
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(blas, pack, module);
        }
        let sync = blas.synchronize();
        if operation.is_ok() && sync.is_ok() {
            operation = context.driver.api.copy_to(h[14], &mut statuses);
        }
        let all = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            workspace.mark_failed();
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, e, s, p, zero, statuses, flags, weights));
            context.retain_driver();
            return combine(combine(combine(operation, sync), all), pop)
                .map(|()| unreachable!("uncertain PLE batch drain"));
        }
        combine(combine(combine(operation, sync), all), pop)?;
        for (flag, bytes) in flags.iter_mut().zip(statuses.as_chunks::<4>().0) {
            *flag = u32::from_le_bytes(*bytes);
            if *flag > 1 {
                self.failed = true;
                context.poisoned.set(true);
                return Err(Error::InvalidDriverValue("PLE batch finite status"));
            }
        }
        Ok(PleBatchCompletion {
            owner: self,
            rows,
            next: 0,
            flags: flags.into_boxed_slice(),
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        // No queued commands survive a successful compose. A poisoned owner
        // retains vendor/kernel/whole banks and the Driver instead of freeing.
        let guard = if self.context.is_poisoned() {
            None
        } else {
            match self.context.enter() {
                Ok(g) => Some(g),
                Err(e) => {
                    self.context.poisoned.set(true);
                    result = Err(e);
                    None
                }
            }
        };
        for module in [self.pack_module.take(), self.module.take()]
            .into_iter()
            .flatten()
        {
            let close = if self.context.is_poisoned() {
                std::mem::forget(module);
                Err(Error::ContextPoisoned)
            } else {
                module.close()
            };
            if close.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, close);
        }
        if let Some(g) = guard {
            let pop = g.finish();
            if pop.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, pop);
        }
        for slot in &mut self.buffers {
            if let Some(b) = slot.take() {
                let close = if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    b.release()
                };
                if close.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, close);
            }
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        result
    }
}
impl Drop for PleBatchQueue<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
enum Command {
    Kernel {
        index: usize,
        grid: u32,
        block: u32,
        args: Box<KernelArguments>,
    },
    Gemm {
        input: BufferHandle,
        weight: BufferHandle,
        output: BufferHandle,
        rows: i32,
        n: i32,
        alpha: f32,
        beta: f32,
    },
}
impl Command {
    fn launch(&mut self, blas: &Blas, pack: &KernelModule, module: &KernelModule) -> Result<()> {
        match self {
            Self::Kernel {
                index,
                grid,
                block,
                args,
            } => {
                if *index == 0 {
                    pack.launch(0, *grid, *block, blas.stream(), args)
                } else {
                    module.launch(*index - 1, *grid, *block, blas.stream(), args)
                }
            }
            Self::Gemm {
                input,
                weight,
                output,
                rows,
                n,
                alpha,
                beta,
            } => blas.gemm_bf16(*input, *weight, *output, *rows, *n, 2560, alpha, beta),
        }
    }
}
fn push(commands: &mut Vec<Command>, index: usize, grid: u32, block: u32, args: Vec<A>) {
    commands.push(Command::Kernel {
        index,
        grid,
        block,
        args: Box::new(KernelArguments::new(args)),
    });
}
fn scan(
    commands: &mut Vec<Command>,
    data: BufferHandle,
    status: BufferHandle,
    words: i32,
    rows: i32,
    role: i32,
) {
    push(
        commands,
        7,
        (words as u32 * rows as u32).div_ceil(256),
        256,
        vec![
            A::Address(data),
            A::Address(status),
            A::I32(words),
            A::I32(rows),
            A::I32(role),
        ],
    );
}
fn staging(count: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|_| Error::HostAllocation)?;
    v.resize(count, 0);
    Ok(v)
}
fn float_staging(values: &[f32]) -> Result<Vec<u8>> {
    let mut v = staging(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)?;
    for (x, b) in values.iter().zip(v.as_chunks_mut::<4>().0) {
        b.copy_from_slice(&x.to_le_bytes());
    }
    Ok(v)
}
fn float_owner(words: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(words)
        .map_err(|_| Error::HostAllocation)?;
    v.resize(words, 0.0);
    Ok(v)
}
fn decode(bytes: &[u8], values: &mut [f32]) {
    for (x, b) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *x = f32::from_le_bytes(*b);
    }
}
