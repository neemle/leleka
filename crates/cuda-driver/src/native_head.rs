//! Literal Original compressed NativeHead/NativeEmbed and verification head banks.
//! These are actual numerical owners, never session or accepted-prefix certificates.
#[path = "native_head_ffi.rs"]
#[allow(unsafe_code)]
mod abi;
#[path = "native_head_mapped.rs"]
#[allow(unsafe_code)]
mod mapped;
use crate::original_gpu_schedule::{
    OriginalCapture, OriginalGpuStream, OriginalGraphResources, resources,
};
use crate::{Context, DeviceBuffer, Error, Result, SamplerParams, SamplerPath, combine};
use abi::{Arg, Command, Module};
use mapped::MappedAllocation;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
// Only integration's pinned compiled Original assets can replace these None values.
const NATIVE_ASSET_PIN: Option<(usize, [u8; 32])> = Some((7398534, [129, 163, 153, 12, 20, 62, 69, 29, 172, 121, 72, 98, 207, 115, 63, 95, 65, 33, 245, 42, 160, 112, 80, 197, 110, 6, 28, 23, 99, 209, 71, 154]));
fn native_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("native_head_native.ptx"), "\0").as_bytes(), NATIVE_ASSET_PIN)
}
const IQ_ASSET_PIN: Option<(usize, [u8; 32])> = Some((753629, [102, 211, 230, 34, 238, 79, 184, 182, 113, 146, 138, 115, 218, 231, 3, 133, 228, 65, 93, 180, 122, 213, 52, 45, 94, 176, 210, 80, 123, 234, 181, 228]));
fn iq_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("native_head_iq.ptx"), "\0").as_bytes(), IQ_ASSET_PIN)
}
const SAMPLER_ASSET_PIN: Option<(usize, [u8; 32])> = Some((497892, [134, 61, 177, 61, 198, 80, 35, 32, 110, 177, 164, 95, 41, 212, 185, 144, 166, 89, 87, 186, 21, 215, 131, 194, 50, 155, 189, 136, 236, 97, 51, 63]));
fn sampler_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("native_head_sampler.ptx"), "\0").as_bytes(), SAMPLER_ASSET_PIN)
}
const RESERVE: usize = 128 * 1024 * 1024;
/// Actual sampling inputs, not a row, graph, or accepted-prefix certificate.
#[derive(Clone, Copy)]
pub struct NativeHeadSampling<'a, 'ctx> {
    pub position: u64,
    pub params: SamplerParams,
    pub history: Option<&'a DeviceBuffer<'ctx>>,
    pub history_len: usize,
    pub path: SamplerPath,
    pub enabled: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeHeadDispatch {
    pub multi_exact: bool,
    pub old_iq: bool,
}
impl Default for NativeHeadDispatch {
    fn default() -> Self {
        Self {
            multi_exact: true,
            old_iq: false,
        }
    }
}
impl NativeHeadDispatch {
    /// Original's read-once old IQ switch. Multi-exact remains its true default.
    pub fn from_original_environment() -> Self {
        #[cfg(unix)]
        let old_iq = std::env::var_os("STRATA_OLD_IQ_MMVQ").is_some_and(|v| {
            use std::os::unix::ffi::OsStrExt;
            let b = v.as_bytes();
            !b.is_empty() && b[0] != b'0'
        });
        #[cfg(not(unix))]
        let old_iq = std::env::var_os("STRATA_OLD_IQ_MMVQ").is_some_and(|v| {
            let b = v.to_string_lossy();
            !b.is_empty() && !b.starts_with('0')
        });
        Self {
            multi_exact: true,
            old_iq,
        }
    }
}

#[path = "mtp_original_native_embedding.rs"]
pub(crate) mod mtp_embedding;
pub use mtp_embedding::OriginalMtpNativeEmbedding;
pub fn native_head_supported(kind: u32) -> bool {
    matches!(
        kind,
        2 | 6 | 7 | 8 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 42
    )
}
pub fn native_embed_supported(kind: u32) -> bool {
    matches!(
        kind,
        7 | 8 | 11 | 12 | 13 | 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 30 | 42
    )
}
pub fn native_head_row_bytes(kind: u32, n: usize) -> Result<usize> {
    let (block, bytes) = match kind {
        2 | 20 => (32, 18),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        11 | 21 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        22 => (256, 82),
        23 => (256, 136),
        29 => (256, 56),
        42 => (64, 18),
        30 => (1, 2),
        _ => return Err(Error::UnsupportedQwenOperation),
    };
    if n == 0 || n % block != 0 {
        return Err(Error::InvalidQwenShape);
    }
    (n / block).checked_mul(bytes).ok_or(Error::InvalidSize)
}
fn geometry(n: usize, v: usize) -> Result<()> {
    if n == 0 || v == 0 || n > i32::MAX as usize || v > i32::MAX as usize || n % 256 != 0 {
        Err(Error::InvalidQwenShape)
    } else {
        Ok(())
    }
}
fn admission(c: &Context<'_>, charge: usize) -> Result<()> {
    let total = charge.checked_add(RESERVE).ok_or(Error::InvalidSize)?;
    if c.allocated_bytes()
        .checked_add(total)
        .is_none_or(|n| n > c.budget)
        || c.memory_info()?.0 < total
    {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
fn transport(e: &Error) -> bool {
    match e {
        Error::Driver { .. } | Error::ContextPoisoned | Error::UnexpectedContext => true,
        Error::Multiple { primary, secondary } => transport(primary) || transport(secondary),
        _ => false,
    }
}
fn address(b: &DeviceBuffer<'_>) -> Result<u64> {
    Ok(b.handle.ok_or(Error::ContextPoisoned)?.qwen_address())
}
fn admit(c: &Context<'_>, b: &DeviceBuffer<'_>, bytes: usize) -> Result<()> {
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if b.len() != bytes {
        return Err(Error::ShapeMismatch {
            expected: bytes,
            actual: b.len(),
        });
    }
    b.handle
        .ok_or(Error::ContextPoisoned)?
        .validate_projection_extent(bytes, 4)
}
// Original serve allocates all kVerifyMaxT*4096 history slots once, while
// each request lends only its actual contiguous T*h prefix to the sampler.
fn admit_history_prefix(c: &Context<'_>, b: &DeviceBuffer<'_>, bytes: usize) -> Result<()> {
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if bytes == 0 || bytes > b.len() {
        return Err(Error::ShapeMismatch {
            expected: bytes,
            actual: b.len(),
        });
    }
    b.handle
        .ok_or(Error::ContextPoisoned)?
        .checked_subspan(b.len(), 0, bytes)?
        .validate_projection_extent(bytes, 4)
}
fn disjoint(a: &DeviceBuffer<'_>, b: &DeviceBuffer<'_>) -> Result<()> {
    if a.handle.ok_or(Error::ContextPoisoned)?.overlaps(
        a.len(),
        b.handle.ok_or(Error::ContextPoisoned)?,
        b.len(),
    ) {
        Err(Error::OutputAliasesInput)
    } else {
        Ok(())
    }
}
/// The greedy argmax entry: the Original's, or the load-hoisted chain variant (bit-identical picks) when `LELEKA_CHAIN=head`.
fn greedy_entry() -> &'static str {
    if crate::original_verify::chain::flags().head { crate::original_verify::chain::E_SAMPLER_GREEDY } else { "sampler_greedy_kernel" }
}
fn cmd(name: &'static str, grid: [u32; 3], block: [u32; 3], args: Vec<Arg>) -> Result<Command> {
    Command::new(name, grid, block, 0, args)
}
struct Kernels {
    native: Option<Module>,
    iq: Option<Module>,
    sampler: Option<Module>,
    /// `chain_window.ptx` (claude/chain-kernels), loaded only when a chain group that launches from the head module set is on.
    chain: Option<Module>,
}
impl Kernels {
    fn load() -> Result<Self> {
        let n = native_asset().ok_or(Error::UnsupportedQwenOperation)?;
        let i = iq_asset().ok_or(Error::UnsupportedQwenOperation)?;
        let s = sampler_asset().ok_or(Error::UnsupportedQwenOperation)?;
        let mut owner = Self {
            native: None,
            iq: None,
            sampler: None,
            chain: None,
        };
        let op = (|| {
            owner.native = Some(Module::load(n, NATIVE_ENTRIES)?);
            owner.iq = Some(Module::load(i, IQ_ENTRIES)?);
            owner.sampler = Some(Module::load(s, SAMPLER_ENTRIES)?);
            if crate::original_verify::chain::flags().head {
                let chain = &crate::original_verify::chain::CHAIN;
                owner.chain = Some(Module::load(chain.sealed()?, chain.entries)?);
            }
            Ok(())
        })();
        if let Err(primary) = op {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    fn module(&self, name: &str) -> Result<&Module> {
        let m = if name.starts_with("chain_") {
            &self.chain
        } else if name.starts_with("head_n") || name == "head_quant" {
            &self.native
        } else if name.starts_with("head_i") || name.starts_with("head_embed") {
            &self.iq
        } else {
            &self.sampler
        };
        m.as_ref().ok_or(Error::ContextPoisoned)
    }
    fn close(mut self) -> Result<()> {
        let c = self.chain.take().map_or(Ok(()), Module::close);
        let s = self.sampler.take().map_or(Ok(()), Module::close);
        let i = self.iq.take().map_or(Ok(()), Module::close);
        let n = self.native.take().map_or(Ok(()), Module::close);
        combine(combine(combine(s, i), n), c)
    }
}
struct SamplingScratch<'ctx> {
    stream: usize,
    buffer: Option<DeviceBuffer<'ctx>>,
    entries: usize,
    failed: usize,
    retired: Vec<DeviceBuffer<'ctx>>,
}
// C++ MtpDrafter borrows NativeHead::weights() from the model-owned head.  The
// direct Rust port keeps that exact allocation, but represents the model-owner
// lifetime with Rc so a retained MTP graph cannot outlive the allocation during
// teardown.  This is an ownership translation only: it never copies or
// repacks the vocabulary matrix.
struct HeadOwned<'ctx> {
    context: &'ctx Context<'ctx>,
    weights: Option<Rc<DeviceBuffer<'ctx>>>,
    scalar_q8: Option<DeviceBuffer<'ctx>>,
    kernels: Option<Kernels>,
    kind: u32,
    n: usize,
    vocab: usize,
    dispatch: NativeHeadDispatch,
    failed: Cell<bool>,
    sampling: RefCell<Vec<SamplingScratch<'ctx>>>,
}
impl HeadOwned<'_> {
    fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed.get() || c.is_poisoned() || self.weights.is_none() || self.kernels.is_none()
        {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    fn close(&mut self) -> Result<()> {
        if self.weights.is_none()
            && self.scalar_q8.is_none()
            && self.kernels.is_none()
            && self.sampling.get_mut().is_empty()
        {
            return Ok(());
        }
        self.failed.set(true);
        if self.context.is_poisoned() {
            if let Some(b) = self.scalar_q8.take() {
                std::mem::forget(b);
            }
            if let Some(b) = self.weights.take() {
                std::mem::forget(b);
            }
            if let Some(k) = self.kernels.take() {
                std::mem::forget(k);
            }
            std::mem::forget(std::mem::take(self.sampling.get_mut()));
            self.context.retain_driver();
            return Err(Error::ContextPoisoned);
        }
        let sync = self.context.synchronize();
        if sync.is_err() {
            self.context.poison();
            return combine(sync, self.close());
        }
        let mut scratch = self.scalar_q8.take().map_or(Ok(()), DeviceBuffer::release);
        for mut slot in self.sampling.get_mut().drain(..) {
            if let Some(b) = slot.buffer.take() {
                scratch = combine(scratch, b.release());
            }
            for b in slot.retired {
                scratch = combine(scratch, b.release());
            }
        }
        let weights = self
            .weights
            .take()
            .map_or(Ok(()), |b| match Rc::try_unwrap(b) {
                Ok(b) => b.release(),
                Err(b) => {
                    drop(b);
                    Ok(())
                }
            });
        let guard = self.context.enter()?;
        let module = self.kernels.take().map_or(Ok(()), Kernels::close);
        let pop = guard.finish();
        if module.is_err() || pop.is_err() {
            self.context.poison();
        }
        combine(combine(combine(scratch, weights), module), pop)
    }
}
impl Drop for HeadOwned<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
pub struct OriginalNativeHead<'ctx> {
    inner: Rc<HeadOwned<'ctx>>,
}
impl<'ctx> Context<'ctx> {
    pub fn original_native_head(
        &'ctx self,
        kind: u32,
        n: usize,
        vocab: usize,
        payload: &[u8],
        dispatch: NativeHeadDispatch,
    ) -> Result<OriginalNativeHead<'ctx>> {
        geometry(n, vocab)?;
        if !native_head_supported(kind) {
            return Err(Error::UnsupportedQwenOperation);
        }
        let bytes = native_head_row_bytes(kind, n)?
            .checked_mul(vocab)
            .ok_or(Error::InvalidSize)?;
        if payload.len() != bytes {
            return Err(Error::ShapeMismatch {
                expected: bytes,
                actual: payload.len(),
            });
        }
        // Unsealed assets refuse before admission/allocation; modules have a real owner
        // before pop so an uncertain Context never drops their driver dependencies.
        if native_asset().is_none() || iq_asset().is_none() || sampler_asset().is_none() {
            return Err(Error::UnsupportedQwenOperation);
        }
        admission(
            self,
            bytes.checked_add(n / 32 * 36).ok_or(Error::InvalidSize)?,
        )?;
        let mut owner = HeadOwned {
            context: self,
            weights: None,
            scalar_q8: None,
            kernels: None,
            kind,
            n,
            vocab,
            dispatch,
            failed: Cell::new(false),
            sampling: RefCell::new(Vec::new()),
        };
        let op = (|| {
            let guard = self.enter()?;
            let load = match Kernels::load() {
                Ok(k) => {
                    owner.kernels = Some(k);
                    Ok(())
                }
                Err(e) => Err(e),
            };
            let pop = guard.finish();
            if pop.is_err() {
                self.poison();
                self.retain_driver();
            }
            combine(load, pop)?;
            let mut weights = self.allocate(bytes)?;
            weights.copy_from(payload)?;
            owner.weights = Some(Rc::new(weights));
            owner.scalar_q8 = Some(self.allocate(n / 32 * 36)?);
            Ok(())
        })();
        if let Err(primary) = op {
            return combine(Err(primary), owner.close());
        }
        Ok(OriginalNativeHead {
            inner: Rc::new(owner),
        })
    }
}
impl<'ctx> OriginalNativeHead<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate(c)
    }
    pub fn kind(&self) -> u32 {
        self.inner.kind
    }
    pub fn columns(&self) -> usize {
        self.inner.n
    }
    pub fn vocabulary(&self) -> usize {
        self.inner.vocab
    }
    pub fn dispatch(&self) -> NativeHeadDispatch {
        self.inner.dispatch
    }
    pub fn weight_bytes(&self) -> usize {
        self.inner.weights.as_ref().map_or(0, |buffer| buffer.len())
    }
    /// Original MtpDrafter::bind borrows this exact native-head allocation for
    /// its full-vocabulary logits path. The returned owner is the same device
    /// allocation; retaining it adds no staging buffer or data copy.
    pub fn retain_weights(&self) -> Result<Rc<DeviceBuffer<'ctx>>> {
        self.inner.validate(self.inner.context)?;
        Ok(Rc::clone(
            self.inner.weights.as_ref().ok_or(Error::ContextPoisoned)?,
        ))
    }
    pub fn rows(&self, t: usize) -> Result<OriginalNativeHeadRows<'ctx>> {
        OriginalNativeHeadRows::new(self.inner.clone(), t)
    }
    /// Literal NativeHead::run: same model-owned scalar Q8 scratch, one
    /// quantization plus native MMVQ on the supplied actual explicit stream.
    pub fn run<'a>(
        &'a mut self,
        stream: &'a mut OriginalGpuStream<'ctx>,
        mixed: &'a DeviceBuffer<'ctx>,
        logits: &'a mut DeviceBuffer<'ctx>,
    ) -> Result<NativeHeadProjectionFlight<'a, 'ctx>> {
        self.inner.validate(self.inner.context)?;
        stream.validate_context(self.inner.context)?;
        let q8 = self
            .inner
            .scalar_q8
            .as_ref()
            .ok_or(Error::ContextPoisoned)?;
        let mut commands = projection_commands(&self.inner, mixed, q8, logits, 1)?;
        let kernels = self.inner.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        for command in &commands {
            kernels.module(command.name)?.admit(command)?;
        }
        let op = stream.with_enqueue(|h| {
            if h == 0 {
                return Err(Error::InvalidQwenShape);
            }
            for command in &mut commands {
                kernels.module(command.name)?.launch(h, command)?;
            }
            Ok(())
        });
        if let Err(primary) = op {
            let sync = stream.synchronize();
            if sync.is_err() || self.inner.context.is_poisoned() {
                self.inner.failed.set(true);
                std::mem::forget(commands);
            }
            return combine(Err(primary), sync);
        }
        Ok(NativeHeadProjectionFlight {
            head: self,
            stream,
            _mixed: mixed,
            _logits: logits,
            commands: Some(commands),
            active: true,
        })
    }
    pub fn close(self) -> Result<()> {
        match Rc::try_unwrap(self.inner) {
            Ok(mut h) => h.close(),
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
}

fn projection_commands(
    head: &HeadOwned<'_>,
    mixed: &DeviceBuffer<'_>,
    q8: &DeviceBuffer<'_>,
    logits: &DeviceBuffer<'_>,
    t: usize,
) -> Result<Vec<Command>> {
    head.validate(head.context)?;
    let weights = head.weights.as_ref().ok_or(Error::ContextPoisoned)?;
    admit(head.context, mixed, t * head.n * 4)?;
    admit(head.context, q8, t * head.n / 32 * 36)?;
    admit(head.context, logits, t * head.vocab * 4)?;
    for (a, b) in [
        (mixed, q8),
        (mixed, logits),
        (q8, logits),
        (weights, mixed),
        (weights, q8),
        (weights, logits),
    ] {
        disjoint(a, b)?;
    }
    let mut commands = Vec::new();
    commands
        .try_reserve_exact(3)
        .map_err(|_| Error::HostAllocation)?;
    commands.push(cmd(
        "head_quant",
        [(head.n * t).div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        vec![
            Arg::Address(address(mixed)?),
            Arg::Address(address(q8)?),
            Arg::I32((head.n * t).try_into().map_err(|_| Error::InvalidSize)?),
        ],
    )?);
    let (name, grid, block, iq) = dispatch(head.kind, head.n, head.vocab, t, head.dispatch)?;
    let mut args = vec![Arg::Address(address(weights)?)];
    if iq {
        args.push(Arg::U64(native_head_row_bytes(head.kind, head.n)? as u64));
    }
    args.extend([
        Arg::Address(address(q8)?),
        Arg::Address(address(logits)?),
        Arg::I32(head.n as i32),
        Arg::I32(head.vocab as i32),
    ]);
    if iq {
        args.push(Arg::I32(t as i32));
    }
    commands.push(cmd(name, grid, block, args)?);
    Ok(commands)
}
/// Real fixed-T mixed, quantized activation, logits and mapped sampler output.
/// All graph-referenced owners stay in the closed graph resource itself.
pub struct OriginalNativeHeadRows<'ctx> {
    head: Rc<HeadOwned<'ctx>>,
    mixed: Option<DeviceBuffer<'ctx>>,
    q8: Option<DeviceBuffer<'ctx>>,
    logits: Option<DeviceBuffer<'ctx>>,
    mapped: Option<MappedAllocation>,
    commands: RefCell<Vec<Command>>,
    t: usize,
    failed: Cell<bool>,
}
impl<'ctx> OriginalNativeHeadRows<'ctx> {
    fn new(head: Rc<HeadOwned<'ctx>>, t: usize) -> Result<Self> {
        if !(1..=8).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        head.validate(head.context)?;
        let charge = t
            .checked_mul(head.n * 4 + head.n / 32 * 36 + head.vocab * 4)
            .ok_or(Error::InvalidSize)?;
        admission(head.context, charge)?;
        let mut owner = Self {
            head,
            mixed: None,
            q8: None,
            logits: None,
            mapped: None,
            commands: RefCell::new(Vec::new()),
            t,
            failed: Cell::new(false),
        };
        let op = (|| {
            owner.mixed = Some(owner.head.context.allocate(t * owner.head.n * 4)?);
            owner.q8 = Some(owner.head.context.allocate(t * owner.head.n / 32 * 36)?);
            owner.logits = Some(owner.head.context.allocate(t * owner.head.vocab * 4)?);
            let guard = owner.head.context.enter()?;
            let mapped = MappedAllocation::new(t * 4);
            let pop = guard.finish();
            if pop.is_err() {
                owner.head.context.poison();
                owner.head.context.retain_driver();
            }
            owner.mapped = Some(combine(mapped, pop)?);
            Ok(())
        })();
        if let Err(primary) = op {
            return combine(Err(primary), owner.close_inner());
        }
        Ok(owner)
    }
    pub fn rows(&self) -> usize {
        self.t
    }
    pub(crate) fn belongs_to(&self, head: &OriginalNativeHead<'ctx>) -> bool {
        Rc::ptr_eq(&self.head, &head.inner)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.head.validate(c)?;
        if self.failed.get()
            || self.mixed.is_none()
            || self.q8.is_none()
            || self.logits.is_none()
            || self.mapped.is_none()
        {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    /// The actual producer fills this whole destination; no host readiness is minted.
    pub fn mixed_mut(&mut self) -> Result<&mut DeviceBuffer<'ctx>> {
        self.validate_context(self.head.context)?;
        self.mixed.as_mut().ok_or(Error::ContextPoisoned)
    }
    fn buffer<'a>(&'a self, b: &'a Option<DeviceBuffer<'ctx>>) -> Result<&'a DeviceBuffer<'ctx>> {
        b.as_ref().ok_or(Error::ContextPoisoned)
    }
    fn output_address(&self) -> Result<u64> {
        self.mapped
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .address(0, self.t * 4)
    }
    fn projection(&self) -> Result<Vec<Command>> {
        self.validate_context(self.head.context)?;
        projection_commands(
            &self.head,
            self.buffer(&self.mixed)?,
            self.buffer(&self.q8)?,
            self.buffer(&self.logits)?,
            self.t,
        )
    }
    fn greedy(&self) -> Result<Command> {
        let mut p = SamplerParams::default();
        p.greedy = true;
        p.temperature = 0.0;
        Command::new(
            greedy_entry(),
            [self.t as u32, 1, 1],
            [1024, 1, 1],
            0,
            vec![
                Arg::Address(address(self.buffer(&self.logits)?)?),
                Arg::I32(self.head.vocab as i32),
                Arg::Address(0),
                Arg::I32(0),
                Arg::Params(p),
                Arg::I32(0),
                Arg::I32(0),
                Arg::Address(self.output_address()?),
            ],
        )
    }
    fn prepare_commands(&self, commands: &[Command]) -> Result<()> {
        self.commands
            .borrow_mut()
            .try_reserve_exact(commands.len())
            .map_err(|_| Error::HostAllocation)?;
        let k = self.head.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        for c in commands {
            k.module(c.name)?.admit(c)?;
        }
        Ok(())
    }
    fn submit(&self, stream: usize, mut commands: Vec<Command>) -> Result<()> {
        if stream == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let k = self.head.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut op = Ok(());
        for c in &mut commands {
            if op.is_ok() {
                op = k.module(c.name)?.launch(stream, c);
            }
        }
        self.commands.borrow_mut().extend(commands);
        if op.as_ref().err().is_some_and(transport) {
            self.failed.set(true);
            self.head.failed.set(true);
            self.head.context.poison();
        }
        op
    }
    /// Exact captured Verifier tail: one quantize ALL T, native MMVQ ALL T, greedy.
    pub fn capture_head_greedy(&mut self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        capture.validate_context(self.head.context)?;
        let mut c = self.projection()?;
        c.push(self.greedy()?);
        self.prepare_commands(&c)?;
        self.submit(capture.stream_handle(self.head.context)?, c)
    }
    pub fn enqueue_head_greedy<'a>(
        &'a mut self,
        stream: &'a mut OriginalGpuStream<'ctx>,
    ) -> Result<NativeHeadFlight<'a, 'ctx>> {
        stream.validate_context(self.head.context)?;
        let mut c = self.projection()?;
        c.push(self.greedy()?);
        self.prepare_commands(&c)?;
        let op = stream.with_enqueue(|h| self.submit(h, c));
        if let Err(primary) = op {
            return combine(Err(primary), stream.synchronize());
        }
        Ok(NativeHeadFlight {
            rows: self,
            stream,
            active: true,
        })
    }
    // Called ONLY by the genuine graph bridge after an actual launched graph drain,
    // or by NativeHeadFlight after its same-stream wait. No caller completion flag.
    pub(crate) fn finish_same_stream(
        &mut self,
        stream: &mut OriginalGpuStream<'ctx>,
        sampling: NativeHeadSampling<'_, 'ctx>,
    ) -> Result<NativeHeadSelection> {
        let NativeHeadSampling {
            position: pos0,
            params,
            history,
            history_len,
            path,
            enabled: head_sampling,
        } = sampling;
        self.validate_context(self.head.context)?;
        stream.validate_context(self.head.context)?;
        params.validate()?;
        if history_len > i32::MAX as usize {
            return Err(Error::InvalidSize);
        }
        if pos0.checked_add(self.t as u64 - 1).is_none() {
            return Err(Error::InvalidSize);
        }
        self.commands.borrow_mut().clear();
        if head_sampling && ((!params.greedy && params.temperature > 0.0) || history.is_some()) {
            let mut p = params;
            p.counter = pos0;
            // Original sampler ignores the history pointer entirely with penalties off.
            // An empty optional history must not create a zero-byte admission failure.
            let (history, history_len) = if p.penalty_last_n > 0 {
                let h = history.ok_or(Error::InvalidQwenShape)?;
                if history_len == 0 {
                    return Err(Error::InvalidQwenShape);
                }
                admit_history_prefix(
                    self.head.context,
                    h,
                    self.t
                        .checked_mul(history_len)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or(Error::InvalidSize)?,
                )?;
                disjoint(h, self.buffer(&self.mixed)?)?;
                disjoint(h, self.buffer(&self.q8)?)?;
                disjoint(h, self.buffer(&self.logits)?)?;
                (Some(h), history_len)
            } else {
                (None, 0)
            };
            let mut commands = self.sample_commands(
                p,
                history,
                history_len,
                path,
                stream.native_head_stream_key()?,
            )?;
            self.prepare_commands(&commands)?;
            let span_sample = crate::host_profile::span("head.sample_sync");
            let operation = stream.with_enqueue(|h| self.submit(h, std::mem::take(&mut commands)));
            let sync = stream.synchronize();
            drop(span_sample);
            combine(operation, sync)?;
            self.commands.borrow_mut().clear();
        }
        let _span_ids = crate::host_profile::span("head.read_ids");
        let ids = self
            .mapped
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .read_i32(self.t)?;
        if ids
            .iter()
            .any(|&id| id < 0 || id as usize >= self.head.vocab)
        {
            return Err(Error::InvalidDriverValue("Original NativeHead sampled id"));
        }
        Ok(NativeHeadSelection {
            ids,
            position: pos0,
            vocabulary: self.head.vocab,
        })
    }
    fn sample_commands(
        &self,
        p: SamplerParams,
        history: Option<&DeviceBuffer<'ctx>>,
        history_len: usize,
        path: SamplerPath,
        stream_key: usize,
    ) -> Result<Vec<Command>> {
        let history = history.map(address).transpose()?.unwrap_or(0);
        let logits = address(self.buffer(&self.logits)?)?;
        let output = self.output_address()?;
        let v = self.head.vocab as i32;
        let t = self.t as i32;
        let shared = if history != 0 && history_len > 0 && p.penalty_last_n > 0 {
            self.head.vocab.div_ceil(32) * 4
        } else {
            0
        };
        let mut c = Vec::new();
        c.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
        if p.greedy || p.temperature <= 0.0 {
            c.push(Command::new(
                greedy_entry(),
                [self.t as u32, 1, 1],
                [1024, 1, 1],
                shared.try_into().map_err(|_| Error::InvalidSize)?,
                vec![
                    Arg::Address(logits),
                    Arg::I32(v),
                    Arg::Address(history),
                    Arg::I32(history_len.try_into().map_err(|_| Error::InvalidSize)?),
                    Arg::Params(p),
                    Arg::I32(p.penalty_last_n),
                    Arg::I32(p.penalty_last_n),
                    Arg::Address(output),
                ],
            )?);
        } else if path == SamplerPath::Old {
            c.push(Command::new(
                "sampler_kernel",
                [self.t as u32, 1, 1],
                [1024, 1, 1],
                shared as u32,
                vec![
                    Arg::Address(logits),
                    Arg::I32(v),
                    Arg::I32(t),
                    Arg::Address(history),
                    Arg::I32(history_len as i32),
                    Arg::Params(p),
                    Arg::Address(output),
                ],
            )?);
        } else {
            let blocks = self.head.vocab.div_ceil(4096);
            let scratch = if path == SamplerPath::Split && blocks <= 64 {
                self.split_scratch(stream_key, 16 * blocks * 64)?
            } else {
                None
            };
            if let Some(scratch) = scratch {
                let k = if p.top_k > 0 && p.top_k < 64 {
                    p.top_k
                } else {
                    64
                }
                .min(v);
                c.push(cmd(
                    "sampler_split_part_kernel",
                    [blocks as u32, self.t as u32, 1],
                    [128, 1, 1],
                    vec![
                        Arg::Address(logits),
                        Arg::I32(v),
                        Arg::Address(history),
                        Arg::I32(history_len as i32),
                        Arg::Params(p),
                        Arg::I32(k),
                        Arg::I32(blocks as i32),
                        Arg::Address(scratch),
                    ],
                )?);
                c.push(cmd(
                    "sampler_split_merge_kernel",
                    [self.t as u32, 1, 1],
                    [32, 1, 1],
                    vec![
                        Arg::Address(scratch),
                        Arg::I32(blocks as i32),
                        Arg::I32(v),
                        Arg::Params(p),
                        Arg::I32(k),
                        Arg::Address(output),
                    ],
                )?);
            } else {
                c.push(Command::new(
                    "sampler_one_block_kernel",
                    [self.t as u32, 1, 1],
                    [1024, 1, 1],
                    shared as u32,
                    vec![
                        Arg::Address(logits),
                        Arg::I32(v),
                        Arg::Address(history),
                        Arg::I32(history_len as i32),
                        Arg::Params(p),
                        Arg::Address(output),
                    ],
                )?);
            }
        }
        Ok(c)
    }
    fn split_scratch(&self, stream_key: usize, entries: usize) -> Result<Option<u64>> {
        const CAP: usize = 64 * 64 * 64;
        if entries == 0 || entries > CAP {
            return Ok(None);
        }
        // Same per-(device, actual stream) lifetime as Original. All fixed-T banks
        // share this model owner; streams never share a scratch buffer.
        let mut slots = self
            .head
            .sampling
            .try_borrow_mut()
            .map_err(|_| Error::InvalidQwenShape)?;
        let at = match slots.iter().position(|slot| slot.stream == stream_key) {
            Some(at) => at,
            None => {
                slots
                    .try_reserve_exact(1)
                    .map_err(|_| Error::HostAllocation)?;
                slots.push(SamplingScratch {
                    stream: stream_key,
                    buffer: None,
                    entries: 0,
                    failed: 0,
                    retired: Vec::new(),
                });
                slots.len() - 1
            }
        };
        let slot = &mut slots[at];
        if slot.entries >= entries {
            return slot.buffer.as_ref().map(address).transpose();
        }
        if slot.failed != 0 && entries >= slot.failed {
            return Ok(None);
        }
        slot.retired
            .try_reserve_exact(1)
            .map_err(|_| Error::HostAllocation)?;
        let want = (2 * slot.entries).min(CAP).max(entries);
        for n in [want, entries] {
            // Admission refusal is the original allocation-failure fallback; do not
            // swallow a physical-query/Context failure as an allocation shortage.
            if let Err(e) = admission(self.head.context, n * 8) {
                if matches!(e, Error::BudgetExceeded) {
                    continue;
                }
                return Err(e);
            }
            match self.head.context.allocate(n * 8) {
                Ok(b) => {
                    if let Some(old) = slot.buffer.replace(b) {
                        slot.retired.push(old);
                    }
                    slot.entries = n;
                    return slot.buffer.as_ref().map(address).transpose();
                }
                Err(Error::BudgetExceeded)
                | Err(Error::Driver {
                    operation: "cuMemAlloc_v2",
                    code: 2,
                }) => {}
                Err(e) => return Err(e),
            }
        }
        slot.failed = entries;
        Ok(None)
    }
    /// Actual ALL-row logits, only after caller's genuine graph/flight completion.
    pub(crate) fn completed_logits(&self) -> Result<&DeviceBuffer<'ctx>> {
        self.validate_context(self.head.context)?;
        self.buffer(&self.logits)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.mixed.is_none()
            && self.q8.is_none()
            && self.logits.is_none()
            && self.mapped.is_none()
        {
            return Ok(());
        }
        self.failed.set(true);
        let context = self.head.context;
        let sync = context.synchronize();
        if sync.is_err() || context.is_poisoned() {
            context.poison();
            context.retain_driver();
            for b in [self.mixed.take(), self.q8.take(), self.logits.take()]
                .into_iter()
                .flatten()
            {
                std::mem::forget(b);
            }
            if let Some(m) = self.mapped.take() {
                std::mem::forget(m);
            }
            std::mem::forget(std::mem::take(self.commands.get_mut()));
            return combine(sync, Err(Error::ContextPoisoned));
        }
        self.commands.get_mut().clear();
        let mut result = Ok(());
        for b in [self.mixed.take(), self.q8.take(), self.logits.take()]
            .into_iter()
            .flatten()
        {
            result = combine(result, b.release());
        }
        let guard = context.enter()?;
        let mapped = self.mapped.take().map_or(Ok(()), |mut m| m.close());
        let pop = guard.finish();
        if mapped.is_err() || pop.is_err() {
            context.poison();
        }
        combine(combine(result, mapped), pop)
    }
}
impl Drop for OriginalNativeHeadRows<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl resources::Sealed for OriginalNativeHeadRows<'_> {}
impl OriginalGraphResources for OriginalNativeHeadRows<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        OriginalNativeHeadRows::validate_context(self, c)
    }
}
pub struct NativeHeadFlight<'a, 'ctx> {
    rows: &'a mut OriginalNativeHeadRows<'ctx>,
    stream: &'a mut OriginalGpuStream<'ctx>,
    active: bool,
}
impl<'ctx> NativeHeadFlight<'_, 'ctx> {
    pub fn finish(mut self, sampling: NativeHeadSampling<'_, 'ctx>) -> Result<NativeHeadSelection> {
        self.stream.synchronize()?;
        self.active = false;
        self.rows.finish_same_stream(self.stream, sampling)
    }
}
impl Drop for NativeHeadFlight<'_, '_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.stream.synchronize();
        }
    }
}
pub struct NativeHeadSelection {
    ids: Box<[i32]>,
    position: u64,
    vocabulary: usize,
}
impl NativeHeadSelection {
    pub fn ids(&self) -> &[i32] {
        &self.ids
    }
    pub fn position(&self) -> u64 {
        self.position
    }
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }
    pub fn into_ids(self) -> Box<[i32]> {
        self.ids
    }
}
struct EmbedOwned<'ctx> {
    context: &'ctx Context<'ctx>,
    mapped: Option<MappedAllocation>,
    device: Option<DeviceBuffer<'ctx>>,
    kernels: Option<Module>,
    kind: u32,
    n: usize,
    vocab: usize,
    row: usize,
    failed: Cell<bool>,
}
impl EmbedOwned<'_> {
    fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if self.failed.get()
            || c.is_poisoned()
            || self.kernels.is_none()
            || self.mapped.is_none() && self.device.is_none()
        {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    fn address(&self) -> Result<u64> {
        if let Some(m) = &self.mapped {
            m.address(0, self.row * self.vocab)
        } else {
            address(self.device.as_ref().ok_or(Error::ContextPoisoned)?)
        }
    }
    fn close(&mut self) -> Result<()> {
        if self.mapped.is_none() && self.device.is_none() && self.kernels.is_none() {
            return Ok(());
        }
        self.failed.set(true);
        let sync = self.context.synchronize();
        if sync.is_err() || self.context.is_poisoned() {
            self.context.poison();
            self.context.retain_driver();
            if let Some(m) = self.mapped.take() {
                std::mem::forget(m);
            }
            if let Some(d) = self.device.take() {
                std::mem::forget(d);
            }
            if let Some(k) = self.kernels.take() {
                std::mem::forget(k);
            }
            return combine(sync, Err(Error::ContextPoisoned));
        }
        let device = self.device.take().map_or(Ok(()), DeviceBuffer::release);
        let guard = self.context.enter()?;
        let mapped = self.mapped.take().map_or(Ok(()), |mut m| m.close());
        let kernels = self.kernels.take().map_or(Ok(()), Module::close);
        let pop = guard.finish();
        if mapped.is_err() || kernels.is_err() || pop.is_err() {
            self.context.poison();
        }
        combine(combine(combine(device, mapped), kernels), pop)
    }
}
impl Drop for EmbedOwned<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
pub struct OriginalNativeEmbed<'ctx> {
    inner: Rc<EmbedOwned<'ctx>>,
}
impl<'ctx> Context<'ctx> {
    pub fn original_native_embed(
        &'ctx self,
        kind: u32,
        n: usize,
        vocab: usize,
        payload: &[u8],
    ) -> Result<OriginalNativeEmbed<'ctx>> {
        geometry(n, vocab)?;
        if !native_embed_supported(kind) {
            return Err(Error::UnsupportedQwenOperation);
        }
        let row = native_head_row_bytes(kind, n)?;
        let bytes = row.checked_mul(vocab).ok_or(Error::InvalidSize)?;
        if payload.len() != bytes {
            return Err(Error::ShapeMismatch {
                expected: bytes,
                actual: payload.len(),
            });
        }
        let ptx = iq_asset().ok_or(Error::UnsupportedQwenOperation)?;
        let mut owner = EmbedOwned {
            context: self,
            mapped: None,
            device: None,
            kernels: None,
            kind,
            n,
            vocab,
            row,
            failed: Cell::new(false),
        };
        let operation = (|| {
            let guard = self.enter()?;
            let module = match Module::load(ptx, IQ_ENTRIES) {
                Ok(k) => {
                    owner.kernels = Some(k);
                    Ok(())
                }
                Err(e) => Err(e),
            };
            let pop = guard.finish();
            if pop.is_err() {
                self.poison();
                self.retain_driver();
            }
            combine(module, pop)?;
            let guard = self.enter()?;
            let mapped = MappedAllocation::new(bytes);
            let pop = guard.finish();
            if pop.is_err() {
                self.poison();
                self.retain_driver();
            }
            let mapped = combine(mapped, pop);
            match mapped {
                Ok(mut m) => {
                    m.write(0, payload)?;
                    owner.mapped = Some(m);
                }
                Err(Error::Driver {
                    operation: "cuMemHostAlloc",
                    ..
                }) => {
                    admission(self, bytes)?;
                    owner.device = Some(self.allocate(bytes)?);
                    owner
                        .device
                        .as_mut()
                        .ok_or(Error::ContextPoisoned)?
                        .copy_from(payload)?;
                    eprintln!(
                        "strata: native embedding: cannot pin {} MiB, kept in VRAM instead",
                        bytes >> 20
                    );
                }
                Err(error) => return Err(error),
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), owner.close());
        }
        Ok(OriginalNativeEmbed {
            inner: Rc::new(owner),
        })
    }
}
impl<'ctx> OriginalNativeEmbed<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate(c)
    }
    pub fn kind(&self) -> u32 {
        self.inner.kind
    }
    pub fn bytes(&self) -> usize {
        self.inner.row * self.inner.vocab
    }
    pub fn is_mapped(&self) -> bool {
        self.inner.mapped.is_some()
    }
    /// A non-owning whole-table [`DeviceBuffer`] over this embedding's table: the pinned host copy as the device sees it (kernels
    /// read the rows over PCIe, as the decode gather does) or, when pinning failed, the device copy. It frees nothing and is not
    /// charged to the context, so a second owner of the same token table (the prompt path's) costs no VRAM. The caller must
    /// stop using it before `close` and must not write through it.
    pub fn table_alias(&self) -> Result<DeviceBuffer<'ctx>> {
        self.inner.validate(self.inner.context)?;
        let bytes = self.bytes();
        let handle = crate::ffi::BufferHandle::registered_bank_alias(self.inner.address()?, bytes)?;
        Ok(DeviceBuffer {
            context: self.inner.context,
            handle: Some(handle),
            bytes,
            _thread: std::marker::PhantomData,
            borrowed: true,
        })
    }
    pub fn gather_one<'a>(
        &'a self,
        stream: &'a mut OriginalGpuStream<'ctx>,
        id: i64,
        output: &'a mut DeviceBuffer<'ctx>,
    ) -> Result<NativeEmbedFlight<'a, 'ctx>> {
        self.inner.validate(output.context)?;
        stream.validate_context(self.inner.context)?;
        if id < 0 || id as usize >= self.inner.vocab {
            return Err(Error::InvalidQwenShape);
        }
        admit(self.inner.context, output, self.inner.n * 4)?;
        if let Some(d) = &self.inner.device {
            disjoint(d, output)?;
        }
        let input = self
            .inner
            .address()?
            .checked_add(id as u64 * self.inner.row as u64)
            .ok_or(Error::InvalidSize)?;
        let mut command = cmd(
            "head_embed_one",
            [(self.inner.n / 256) as u32, 1, 1],
            [32, 1, 1],
            vec![
                Arg::I32(self.inner.kind as i32),
                Arg::Address(input),
                Arg::Address(address(output)?),
            ],
        )?;
        self.inner
            .kernels
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .admit(&command)?;
        let operation = stream.with_enqueue(|h| {
            self.inner
                .kernels
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .launch(h, &mut command)
        });
        if let Err(primary) = operation {
            let sync = stream.synchronize();
            if sync.is_err() || self.inner.context.is_poisoned() {
                std::mem::forget(command);
            }
            return combine(Err(primary), sync);
        }
        Ok(NativeEmbedFlight {
            embed: self,
            stream,
            _output: output,
            commands: Some(command),
            active: true,
        })
    }
    pub fn rows(&self, t: usize) -> Result<OriginalNativeEmbedRows<'ctx>> {
        if t == 0 || t > i32::MAX as usize {
            return Err(Error::InvalidQwenShape);
        }
        let charge = t
            .checked_mul(
                self.inner
                    .n
                    .checked_mul(4)
                    .and_then(|n| n.checked_add(4))
                    .ok_or(Error::InvalidSize)?,
            )
            .ok_or(Error::InvalidSize)?;
        admission(self.inner.context, charge)?;
        let tokens = self.inner.context.allocate(t * 4)?;
        let output = match self.inner.context.allocate(t * self.inner.n * 4) {
            Ok(b) => b,
            Err(primary) => return combine(Err(primary), tokens.release()),
        };
        Ok(OriginalNativeEmbedRows {
            embed: self.inner.clone(),
            tokens: Some(tokens),
            output: Some(output),
            commands: RefCell::new(Vec::new()),
            t,
        })
    }
    pub fn close(self) -> Result<()> {
        match Rc::try_unwrap(self.inner) {
            Ok(mut e) => e.close(),
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
}
pub struct NativeEmbedFlight<'a, 'ctx> {
    embed: &'a OriginalNativeEmbed<'ctx>,
    stream: &'a mut OriginalGpuStream<'ctx>,
    _output: &'a mut DeviceBuffer<'ctx>,
    commands: Option<Command>,
    active: bool,
}
impl NativeEmbedFlight<'_, '_> {
    pub fn wait(mut self) -> Result<()> {
        let r = self.stream.synchronize();
        if r.is_ok() {
            self.active = false;
            self.commands.take();
        } else {
            self.embed.inner.failed.set(true);
            if let Some(c) = self.commands.take() {
                std::mem::forget(c);
            }
        }
        r
    }
}
impl Drop for NativeEmbedFlight<'_, '_> {
    fn drop(&mut self) {
        if self.active && self.stream.synchronize().is_err() {
            self.embed.inner.failed.set(true);
            if let Some(c) = self.commands.take() {
                std::mem::forget(c);
            }
        }
    }
}
pub struct OriginalNativeEmbedRows<'ctx> {
    embed: Rc<EmbedOwned<'ctx>>,
    tokens: Option<DeviceBuffer<'ctx>>,
    output: Option<DeviceBuffer<'ctx>>,
    commands: RefCell<Vec<Command>>,
    t: usize,
}
impl<'ctx> OriginalNativeEmbedRows<'ctx> {
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.embed.validate(c)?;
        if self.tokens.is_none() || self.output.is_none() {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    pub fn tokens_mut(&mut self) -> Result<&mut DeviceBuffer<'ctx>> {
        self.validate_context(self.embed.context)?;
        self.tokens.as_mut().ok_or(Error::ContextPoisoned)
    }
    /// Real device destination for same-stream consumers; not a completion receipt.
    pub fn output_device(&self) -> Result<&DeviceBuffer<'ctx>> {
        self.validate_context(self.embed.context)?;
        self.output.as_ref().ok_or(Error::ContextPoisoned)
    }
    pub fn capture(&mut self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        capture.validate_context(self.embed.context)?;
        self.validate_context(self.embed.context)?;
        let tokens = self.tokens.as_ref().ok_or(Error::ContextPoisoned)?;
        let output = self.output_device()?;
        admit(self.embed.context, tokens, self.t * 4)?;
        admit(self.embed.context, output, self.t * self.embed.n * 4)?;
        disjoint(tokens, output)?;
        if let Some(d) = &self.embed.device {
            disjoint(d, output)?;
            disjoint(d, tokens)?;
        }
        let mut c = cmd(
            "head_embed_rows",
            [
                (self.embed.n / 256) as u32,
                self.t.try_into().map_err(|_| Error::InvalidSize)?,
                1,
            ],
            [32, 1, 1],
            vec![
                Arg::I32(self.embed.kind as i32),
                Arg::Address(self.embed.address()?),
                Arg::U64(self.embed.row as u64),
                Arg::Address(address(tokens)?),
                Arg::I64(self.embed.n as i64),
                Arg::Address(address(output)?),
            ],
        )?;
        self.commands
            .borrow_mut()
            .try_reserve_exact(1)
            .map_err(|_| Error::HostAllocation)?;
        let module = self.embed.kernels.as_ref().ok_or(Error::ContextPoisoned)?;
        module.admit(&c)?;
        let result = module.launch(capture.stream_handle(self.embed.context)?, &mut c);
        self.commands.borrow_mut().push(c);
        if result.as_ref().err().is_some_and(transport) {
            self.embed.failed.set(true);
            self.embed.context.poison();
        }
        result
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.tokens.is_none() && self.output.is_none() {
            return Ok(());
        }
        let c = self.embed.context;
        let sync = c.synchronize();
        if sync.is_err() || c.is_poisoned() {
            c.poison();
            c.retain_driver();
            for b in [self.tokens.take(), self.output.take()]
                .into_iter()
                .flatten()
            {
                std::mem::forget(b);
            }
            std::mem::forget(std::mem::take(self.commands.get_mut()));
            return combine(sync, Err(Error::ContextPoisoned));
        }
        self.commands.get_mut().clear();
        let tokens = self.tokens.take().map_or(Ok(()), DeviceBuffer::release);
        let output = self.output.take().map_or(Ok(()), DeviceBuffer::release);
        combine(tokens, output)
    }
}
impl Drop for OriginalNativeEmbedRows<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl resources::Sealed for OriginalNativeEmbedRows<'_> {}
impl OriginalGraphResources for OriginalNativeEmbedRows<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        OriginalNativeEmbedRows::validate_context(self, c)
    }
}

const NATIVE_ENTRIES: &[&str] = &[
    "head_quant",
    "head_n2_s0",
    "head_n2_s1",
    "head_n2_t2_large",
    "head_n2_t2_small",
    "head_n2_t2_upstream",
    "head_n2_t3_large",
    "head_n2_t3_small",
    "head_n2_t3_upstream",
    "head_n2_t4_large",
    "head_n2_t4_small",
    "head_n2_t4_upstream",
    "head_n2_t5_large",
    "head_n2_t5_small",
    "head_n2_t5_upstream",
    "head_n2_t6_large",
    "head_n2_t6_small",
    "head_n2_t6_upstream",
    "head_n2_t7_large",
    "head_n2_t7_small",
    "head_n2_t7_upstream",
    "head_n2_t8_large",
    "head_n2_t8_small",
    "head_n2_t8_upstream",
    "head_n6_s0",
    "head_n6_s1",
    "head_n6_t2_large",
    "head_n6_t2_small",
    "head_n6_t2_upstream",
    "head_n6_t3_large",
    "head_n6_t3_small",
    "head_n6_t3_upstream",
    "head_n6_t4_large",
    "head_n6_t4_small",
    "head_n6_t4_upstream",
    "head_n6_t5_large",
    "head_n6_t5_small",
    "head_n6_t5_upstream",
    "head_n6_t6_large",
    "head_n6_t6_small",
    "head_n6_t6_upstream",
    "head_n6_t7_large",
    "head_n6_t7_small",
    "head_n6_t7_upstream",
    "head_n6_t8_large",
    "head_n6_t8_small",
    "head_n6_t8_upstream",
    "head_n8_s0",
    "head_n8_s1",
    "head_n8_t2_large",
    "head_n8_t2_small",
    "head_n8_t2_upstream",
    "head_n8_t3_large",
    "head_n8_t3_small",
    "head_n8_t3_upstream",
    "head_n8_t4_large",
    "head_n8_t4_small",
    "head_n8_t4_upstream",
    "head_n8_t5_large",
    "head_n8_t5_small",
    "head_n8_t5_upstream",
    "head_n8_t6_large",
    "head_n8_t6_small",
    "head_n8_t6_upstream",
    "head_n8_t7_large",
    "head_n8_t7_small",
    "head_n8_t7_upstream",
    "head_n8_t8_large",
    "head_n8_t8_small",
    "head_n8_t8_upstream",
    "head_n20_s0",
    "head_n20_s1",
    "head_n20_t2_large",
    "head_n20_t2_small",
    "head_n20_t2_upstream",
    "head_n20_t3_large",
    "head_n20_t3_small",
    "head_n20_t3_upstream",
    "head_n20_t4_large",
    "head_n20_t4_small",
    "head_n20_t4_upstream",
    "head_n20_t5_large",
    "head_n20_t5_small",
    "head_n20_t5_upstream",
    "head_n20_t6_large",
    "head_n20_t6_small",
    "head_n20_t6_upstream",
    "head_n20_t7_large",
    "head_n20_t7_small",
    "head_n20_t7_upstream",
    "head_n20_t8_large",
    "head_n20_t8_small",
    "head_n20_t8_upstream",
    "head_n11_s0",
    "head_n11_s1",
    "head_n11_t2_large",
    "head_n11_t2_small",
    "head_n11_t2_upstream",
    "head_n11_t3_large",
    "head_n11_t3_small",
    "head_n11_t3_upstream",
    "head_n11_t4_large",
    "head_n11_t4_small",
    "head_n11_t4_upstream",
    "head_n11_t5_large",
    "head_n11_t5_small",
    "head_n11_t5_upstream",
    "head_n11_t6_large",
    "head_n11_t6_small",
    "head_n11_t6_upstream",
    "head_n11_t7_large",
    "head_n11_t7_small",
    "head_n11_t7_upstream",
    "head_n11_t8_large",
    "head_n11_t8_small",
    "head_n11_t8_upstream",
    "head_n12_s0",
    "head_n12_s1",
    "head_n12_t2_large",
    "head_n12_t2_small",
    "head_n12_t2_upstream",
    "head_n12_t3_large",
    "head_n12_t3_small",
    "head_n12_t3_upstream",
    "head_n12_t4_large",
    "head_n12_t4_small",
    "head_n12_t4_upstream",
    "head_n12_t5_large",
    "head_n12_t5_small",
    "head_n12_t5_upstream",
    "head_n12_t6_large",
    "head_n12_t6_small",
    "head_n12_t6_upstream",
    "head_n12_t7_large",
    "head_n12_t7_small",
    "head_n12_t7_upstream",
    "head_n12_t8_large",
    "head_n12_t8_small",
    "head_n12_t8_upstream",
    "head_n13_s0",
    "head_n13_s1",
    "head_n13_t2_large",
    "head_n13_t2_small",
    "head_n13_t2_upstream",
    "head_n13_t3_large",
    "head_n13_t3_small",
    "head_n13_t3_upstream",
    "head_n13_t4_large",
    "head_n13_t4_small",
    "head_n13_t4_upstream",
    "head_n13_t5_large",
    "head_n13_t5_small",
    "head_n13_t5_upstream",
    "head_n13_t6_large",
    "head_n13_t6_small",
    "head_n13_t6_upstream",
    "head_n13_t7_large",
    "head_n13_t7_small",
    "head_n13_t7_upstream",
    "head_n13_t8_large",
    "head_n13_t8_small",
    "head_n13_t8_upstream",
    "head_n14_s0",
    "head_n14_s1",
    "head_n14_t2_large",
    "head_n14_t2_small",
    "head_n14_t2_upstream",
    "head_n14_t3_large",
    "head_n14_t3_small",
    "head_n14_t3_upstream",
    "head_n14_t4_large",
    "head_n14_t4_small",
    "head_n14_t4_upstream",
    "head_n14_t5_large",
    "head_n14_t5_small",
    "head_n14_t5_upstream",
    "head_n14_t6_large",
    "head_n14_t6_small",
    "head_n14_t6_upstream",
    "head_n14_t7_large",
    "head_n14_t7_small",
    "head_n14_t7_upstream",
    "head_n14_t8_large",
    "head_n14_t8_small",
    "head_n14_t8_upstream",
    "head_n23_s0",
    "head_n23_s1",
    "head_n23_t2_large",
    "head_n23_t2_small",
    "head_n23_t2_upstream",
    "head_n23_t3_large",
    "head_n23_t3_small",
    "head_n23_t3_upstream",
    "head_n23_t4_large",
    "head_n23_t4_small",
    "head_n23_t4_upstream",
    "head_n23_t5_large",
    "head_n23_t5_small",
    "head_n23_t5_upstream",
    "head_n23_t6_large",
    "head_n23_t6_small",
    "head_n23_t6_upstream",
    "head_n23_t7_large",
    "head_n23_t7_small",
    "head_n23_t7_upstream",
    "head_n23_t8_large",
    "head_n23_t8_small",
    "head_n23_t8_upstream",
    "head_n42_s0",
    "head_n42_s1",
    "head_n42_t2_large",
    "head_n42_t2_small",
    "head_n42_t2_upstream",
    "head_n42_t3_large",
    "head_n42_t3_small",
    "head_n42_t3_upstream",
    "head_n42_t4_large",
    "head_n42_t4_small",
    "head_n42_t4_upstream",
    "head_n42_t5_large",
    "head_n42_t5_small",
    "head_n42_t5_upstream",
    "head_n42_t6_large",
    "head_n42_t6_small",
    "head_n42_t6_upstream",
    "head_n42_t7_large",
    "head_n42_t7_small",
    "head_n42_t7_upstream",
    "head_n42_t8_large",
    "head_n42_t8_small",
    "head_n42_t8_upstream",
];
const IQ_ENTRIES: &[&str] = &[
    "head_i7_old",
    "head_i16_old",
    "head_i16_c1",
    "head_i16_c2",
    "head_i16_c4",
    "head_i16_c8",
    "head_i17_old",
    "head_i17_c1",
    "head_i17_c2",
    "head_i17_c4",
    "head_i17_c8",
    "head_i18_old",
    "head_i18_c1",
    "head_i18_c2",
    "head_i18_c4",
    "head_i18_c8",
    "head_i21_old",
    "head_i21_c1",
    "head_i21_c2",
    "head_i21_c4",
    "head_i21_c8",
    "head_i22_old",
    "head_i22_c1",
    "head_i22_c2",
    "head_i22_c4",
    "head_i22_c8",
    "head_i29_old",
    "head_i29_c1",
    "head_i29_c2",
    "head_i29_c4",
    "head_i29_c8",
    "head_embed_one",
    "head_embed_rows",
];
const SAMPLER_ENTRIES: &[&str] = &[
    "sampler_greedy_kernel",
    "sampler_kernel",
    "sampler_one_block_kernel",
    "sampler_split_part_kernel",
    "sampler_split_merge_kernel",
];
fn dispatch(
    kind: u32,
    n: usize,
    v: usize,
    t: usize,
    p: NativeHeadDispatch,
) -> Result<(&'static str, [u32; 3], [u32; 3], bool)> {
    if !(1..=8).contains(&t) {
        return Err(Error::InvalidQwenShape);
    }
    if matches!(kind, 7 | 16 | 17 | 18 | 21 | 22 | 29) {
        let columns = if t == 1 {
            1
        } else if t == 2 {
            2
        } else if t <= 4 {
            4
        } else {
            8
        };
        let name = match (kind, if p.old_iq || kind == 7 { 0 } else { columns }) {
            (7, 0) => "head_i7_old",
            (16, 0) => "head_i16_old",
            (16, 1) => "head_i16_c1",
            (16, 2) => "head_i16_c2",
            (16, 4) => "head_i16_c4",
            (16, 8) => "head_i16_c8",
            (17, 0) => "head_i17_old",
            (17, 1) => "head_i17_c1",
            (17, 2) => "head_i17_c2",
            (17, 4) => "head_i17_c4",
            (17, 8) => "head_i17_c8",
            (18, 0) => "head_i18_old",
            (18, 1) => "head_i18_c1",
            (18, 2) => "head_i18_c2",
            (18, 4) => "head_i18_c4",
            (18, 8) => "head_i18_c8",
            (21, 0) => "head_i21_old",
            (21, 1) => "head_i21_c1",
            (21, 2) => "head_i21_c2",
            (21, 4) => "head_i21_c4",
            (21, 8) => "head_i21_c8",
            (22, 0) => "head_i22_old",
            (22, 1) => "head_i22_c1",
            (22, 2) => "head_i22_c2",
            (22, 4) => "head_i22_c4",
            (22, 8) => "head_i22_c8",
            (29, 0) => "head_i29_old",
            (29, 1) => "head_i29_c1",
            (29, 2) => "head_i29_c2",
            (29, 4) => "head_i29_c4",
            (29, 8) => "head_i29_c8",
            _ => return Err(Error::UnsupportedQwenOperation),
        };
        return Ok((name, [v.div_ceil(4) as u32, 1, 1], [32, 4, 1], true));
    }
    let (div, bpi) = match kind {
        2 => (32, 64),
        6 => (32, 64),
        8 => (32, 32),
        20 => (32, 64),
        11 => (256, 8),
        12 => (256, 8),
        13 => (256, 8),
        14 => (256, 4),
        23 => (256, 16),
        42 => (64, 64),
        _ => return Err(Error::UnsupportedQwenOperation),
    };
    let small = n / div < bpi;
    let upstream = t > 1 && !p.multi_exact;
    let mode = if t == 1 {
        if small { 0 } else { 1 }
    } else if upstream {
        2
    } else if small {
        3
    } else {
        4
    };
    let name = match (kind, t, mode) {
        (2, 1, 0) => "head_n2_s1",
        (2, 1, 1) => "head_n2_s0",
        (2, 2, 2) => "head_n2_t2_upstream",
        (2, 2, 3) => "head_n2_t2_small",
        (2, 2, 4) => "head_n2_t2_large",
        (2, 3, 2) => "head_n2_t3_upstream",
        (2, 3, 3) => "head_n2_t3_small",
        (2, 3, 4) => "head_n2_t3_large",
        (2, 4, 2) => "head_n2_t4_upstream",
        (2, 4, 3) => "head_n2_t4_small",
        (2, 4, 4) => "head_n2_t4_large",
        (2, 5, 2) => "head_n2_t5_upstream",
        (2, 5, 3) => "head_n2_t5_small",
        (2, 5, 4) => "head_n2_t5_large",
        (2, 6, 2) => "head_n2_t6_upstream",
        (2, 6, 3) => "head_n2_t6_small",
        (2, 6, 4) => "head_n2_t6_large",
        (2, 7, 2) => "head_n2_t7_upstream",
        (2, 7, 3) => "head_n2_t7_small",
        (2, 7, 4) => "head_n2_t7_large",
        (2, 8, 2) => "head_n2_t8_upstream",
        (2, 8, 3) => "head_n2_t8_small",
        (2, 8, 4) => "head_n2_t8_large",
        (6, 1, 0) => "head_n6_s1",
        (6, 1, 1) => "head_n6_s0",
        (6, 2, 2) => "head_n6_t2_upstream",
        (6, 2, 3) => "head_n6_t2_small",
        (6, 2, 4) => "head_n6_t2_large",
        (6, 3, 2) => "head_n6_t3_upstream",
        (6, 3, 3) => "head_n6_t3_small",
        (6, 3, 4) => "head_n6_t3_large",
        (6, 4, 2) => "head_n6_t4_upstream",
        (6, 4, 3) => "head_n6_t4_small",
        (6, 4, 4) => "head_n6_t4_large",
        (6, 5, 2) => "head_n6_t5_upstream",
        (6, 5, 3) => "head_n6_t5_small",
        (6, 5, 4) => "head_n6_t5_large",
        (6, 6, 2) => "head_n6_t6_upstream",
        (6, 6, 3) => "head_n6_t6_small",
        (6, 6, 4) => "head_n6_t6_large",
        (6, 7, 2) => "head_n6_t7_upstream",
        (6, 7, 3) => "head_n6_t7_small",
        (6, 7, 4) => "head_n6_t7_large",
        (6, 8, 2) => "head_n6_t8_upstream",
        (6, 8, 3) => "head_n6_t8_small",
        (6, 8, 4) => "head_n6_t8_large",
        (8, 1, 0) => "head_n8_s1",
        (8, 1, 1) => "head_n8_s0",
        (8, 2, 2) => "head_n8_t2_upstream",
        (8, 2, 3) => "head_n8_t2_small",
        (8, 2, 4) => "head_n8_t2_large",
        (8, 3, 2) => "head_n8_t3_upstream",
        (8, 3, 3) => "head_n8_t3_small",
        (8, 3, 4) => "head_n8_t3_large",
        (8, 4, 2) => "head_n8_t4_upstream",
        (8, 4, 3) => "head_n8_t4_small",
        (8, 4, 4) => "head_n8_t4_large",
        (8, 5, 2) => "head_n8_t5_upstream",
        (8, 5, 3) => "head_n8_t5_small",
        (8, 5, 4) => "head_n8_t5_large",
        (8, 6, 2) => "head_n8_t6_upstream",
        (8, 6, 3) => "head_n8_t6_small",
        (8, 6, 4) => "head_n8_t6_large",
        (8, 7, 2) => "head_n8_t7_upstream",
        (8, 7, 3) => "head_n8_t7_small",
        (8, 7, 4) => "head_n8_t7_large",
        (8, 8, 2) => "head_n8_t8_upstream",
        (8, 8, 3) => "head_n8_t8_small",
        (8, 8, 4) => "head_n8_t8_large",
        (20, 1, 0) => "head_n20_s1",
        (20, 1, 1) => "head_n20_s0",
        (20, 2, 2) => "head_n20_t2_upstream",
        (20, 2, 3) => "head_n20_t2_small",
        (20, 2, 4) => "head_n20_t2_large",
        (20, 3, 2) => "head_n20_t3_upstream",
        (20, 3, 3) => "head_n20_t3_small",
        (20, 3, 4) => "head_n20_t3_large",
        (20, 4, 2) => "head_n20_t4_upstream",
        (20, 4, 3) => "head_n20_t4_small",
        (20, 4, 4) => "head_n20_t4_large",
        (20, 5, 2) => "head_n20_t5_upstream",
        (20, 5, 3) => "head_n20_t5_small",
        (20, 5, 4) => "head_n20_t5_large",
        (20, 6, 2) => "head_n20_t6_upstream",
        (20, 6, 3) => "head_n20_t6_small",
        (20, 6, 4) => "head_n20_t6_large",
        (20, 7, 2) => "head_n20_t7_upstream",
        (20, 7, 3) => "head_n20_t7_small",
        (20, 7, 4) => "head_n20_t7_large",
        (20, 8, 2) => "head_n20_t8_upstream",
        (20, 8, 3) => "head_n20_t8_small",
        (20, 8, 4) => "head_n20_t8_large",
        (11, 1, 0) => "head_n11_s1",
        (11, 1, 1) => "head_n11_s0",
        (11, 2, 2) => "head_n11_t2_upstream",
        (11, 2, 3) => "head_n11_t2_small",
        (11, 2, 4) => "head_n11_t2_large",
        (11, 3, 2) => "head_n11_t3_upstream",
        (11, 3, 3) => "head_n11_t3_small",
        (11, 3, 4) => "head_n11_t3_large",
        (11, 4, 2) => "head_n11_t4_upstream",
        (11, 4, 3) => "head_n11_t4_small",
        (11, 4, 4) => "head_n11_t4_large",
        (11, 5, 2) => "head_n11_t5_upstream",
        (11, 5, 3) => "head_n11_t5_small",
        (11, 5, 4) => "head_n11_t5_large",
        (11, 6, 2) => "head_n11_t6_upstream",
        (11, 6, 3) => "head_n11_t6_small",
        (11, 6, 4) => "head_n11_t6_large",
        (11, 7, 2) => "head_n11_t7_upstream",
        (11, 7, 3) => "head_n11_t7_small",
        (11, 7, 4) => "head_n11_t7_large",
        (11, 8, 2) => "head_n11_t8_upstream",
        (11, 8, 3) => "head_n11_t8_small",
        (11, 8, 4) => "head_n11_t8_large",
        (12, 1, 0) => "head_n12_s1",
        (12, 1, 1) => "head_n12_s0",
        (12, 2, 2) => "head_n12_t2_upstream",
        (12, 2, 3) => "head_n12_t2_small",
        (12, 2, 4) => "head_n12_t2_large",
        (12, 3, 2) => "head_n12_t3_upstream",
        (12, 3, 3) => "head_n12_t3_small",
        (12, 3, 4) => "head_n12_t3_large",
        (12, 4, 2) => "head_n12_t4_upstream",
        (12, 4, 3) => "head_n12_t4_small",
        (12, 4, 4) => "head_n12_t4_large",
        (12, 5, 2) => "head_n12_t5_upstream",
        (12, 5, 3) => "head_n12_t5_small",
        (12, 5, 4) => "head_n12_t5_large",
        (12, 6, 2) => "head_n12_t6_upstream",
        (12, 6, 3) => "head_n12_t6_small",
        (12, 6, 4) => "head_n12_t6_large",
        (12, 7, 2) => "head_n12_t7_upstream",
        (12, 7, 3) => "head_n12_t7_small",
        (12, 7, 4) => "head_n12_t7_large",
        (12, 8, 2) => "head_n12_t8_upstream",
        (12, 8, 3) => "head_n12_t8_small",
        (12, 8, 4) => "head_n12_t8_large",
        (13, 1, 0) => "head_n13_s1",
        (13, 1, 1) => "head_n13_s0",
        (13, 2, 2) => "head_n13_t2_upstream",
        (13, 2, 3) => "head_n13_t2_small",
        (13, 2, 4) => "head_n13_t2_large",
        (13, 3, 2) => "head_n13_t3_upstream",
        (13, 3, 3) => "head_n13_t3_small",
        (13, 3, 4) => "head_n13_t3_large",
        (13, 4, 2) => "head_n13_t4_upstream",
        (13, 4, 3) => "head_n13_t4_small",
        (13, 4, 4) => "head_n13_t4_large",
        (13, 5, 2) => "head_n13_t5_upstream",
        (13, 5, 3) => "head_n13_t5_small",
        (13, 5, 4) => "head_n13_t5_large",
        (13, 6, 2) => "head_n13_t6_upstream",
        (13, 6, 3) => "head_n13_t6_small",
        (13, 6, 4) => "head_n13_t6_large",
        (13, 7, 2) => "head_n13_t7_upstream",
        (13, 7, 3) => "head_n13_t7_small",
        (13, 7, 4) => "head_n13_t7_large",
        (13, 8, 2) => "head_n13_t8_upstream",
        (13, 8, 3) => "head_n13_t8_small",
        (13, 8, 4) => "head_n13_t8_large",
        (14, 1, 0) => "head_n14_s1",
        (14, 1, 1) => "head_n14_s0",
        (14, 2, 2) => "head_n14_t2_upstream",
        (14, 2, 3) => "head_n14_t2_small",
        (14, 2, 4) => "head_n14_t2_large",
        (14, 3, 2) => "head_n14_t3_upstream",
        (14, 3, 3) => "head_n14_t3_small",
        (14, 3, 4) => "head_n14_t3_large",
        (14, 4, 2) => "head_n14_t4_upstream",
        (14, 4, 3) => "head_n14_t4_small",
        (14, 4, 4) => "head_n14_t4_large",
        (14, 5, 2) => "head_n14_t5_upstream",
        (14, 5, 3) => "head_n14_t5_small",
        (14, 5, 4) => "head_n14_t5_large",
        (14, 6, 2) => "head_n14_t6_upstream",
        (14, 6, 3) => "head_n14_t6_small",
        (14, 6, 4) => "head_n14_t6_large",
        (14, 7, 2) => "head_n14_t7_upstream",
        (14, 7, 3) => "head_n14_t7_small",
        (14, 7, 4) => "head_n14_t7_large",
        (14, 8, 2) => "head_n14_t8_upstream",
        (14, 8, 3) => "head_n14_t8_small",
        (14, 8, 4) => "head_n14_t8_large",
        (23, 1, 0) => "head_n23_s1",
        (23, 1, 1) => "head_n23_s0",
        (23, 2, 2) => "head_n23_t2_upstream",
        (23, 2, 3) => "head_n23_t2_small",
        (23, 2, 4) => "head_n23_t2_large",
        (23, 3, 2) => "head_n23_t3_upstream",
        (23, 3, 3) => "head_n23_t3_small",
        (23, 3, 4) => "head_n23_t3_large",
        (23, 4, 2) => "head_n23_t4_upstream",
        (23, 4, 3) => "head_n23_t4_small",
        (23, 4, 4) => "head_n23_t4_large",
        (23, 5, 2) => "head_n23_t5_upstream",
        (23, 5, 3) => "head_n23_t5_small",
        (23, 5, 4) => "head_n23_t5_large",
        (23, 6, 2) => "head_n23_t6_upstream",
        (23, 6, 3) => "head_n23_t6_small",
        (23, 6, 4) => "head_n23_t6_large",
        (23, 7, 2) => "head_n23_t7_upstream",
        (23, 7, 3) => "head_n23_t7_small",
        (23, 7, 4) => "head_n23_t7_large",
        (23, 8, 2) => "head_n23_t8_upstream",
        (23, 8, 3) => "head_n23_t8_small",
        (23, 8, 4) => "head_n23_t8_large",
        (42, 1, 0) => "head_n42_s1",
        (42, 1, 1) => "head_n42_s0",
        (42, 2, 2) => "head_n42_t2_upstream",
        (42, 2, 3) => "head_n42_t2_small",
        (42, 2, 4) => "head_n42_t2_large",
        (42, 3, 2) => "head_n42_t3_upstream",
        (42, 3, 3) => "head_n42_t3_small",
        (42, 3, 4) => "head_n42_t3_large",
        (42, 4, 2) => "head_n42_t4_upstream",
        (42, 4, 3) => "head_n42_t4_small",
        (42, 4, 4) => "head_n42_t4_large",
        (42, 5, 2) => "head_n42_t5_upstream",
        (42, 5, 3) => "head_n42_t5_small",
        (42, 5, 4) => "head_n42_t5_large",
        (42, 6, 2) => "head_n42_t6_upstream",
        (42, 6, 3) => "head_n42_t6_small",
        (42, 6, 4) => "head_n42_t6_large",
        (42, 7, 2) => "head_n42_t7_upstream",
        (42, 7, 3) => "head_n42_t7_small",
        (42, 7, 4) => "head_n42_t7_large",
        (42, 8, 2) => "head_n42_t8_upstream",
        (42, 8, 3) => "head_n42_t8_small",
        (42, 8, 4) => "head_n42_t8_large",
        _ => return Err(Error::UnsupportedQwenOperation),
    };
    let rows = if upstream {
        2
    } else if small {
        4
    } else {
        1
    };
    let nw = if upstream && t > 4 { 2 } else { 4 };
    Ok((name, [v.div_ceil(rows) as u32, 1, 1], [32, nw, 1], false))
}

/// Only already sealed, actual retained graph resources can expose an owned
/// head bank. Aggregate verifier resources implement this with their real field.
pub trait OriginalNativeHeadGraphResources<'ctx>: OriginalGraphResources {
    fn native_head_rows(&self) -> Result<&OriginalNativeHeadRows<'ctx>>;
    fn native_head_rows_mut(&mut self) -> Result<&mut OriginalNativeHeadRows<'ctx>>;
}
impl<'ctx> OriginalNativeHeadGraphResources<'ctx> for OriginalNativeHeadRows<'ctx> {
    fn native_head_rows(&self) -> Result<&OriginalNativeHeadRows<'ctx>> {
        Ok(self)
    }
    fn native_head_rows_mut(&mut self) -> Result<&mut OriginalNativeHeadRows<'ctx>> {
        Ok(self)
    }
}

pub struct NativeHeadProjectionFlight<'a, 'ctx> {
    head: &'a mut OriginalNativeHead<'ctx>,
    stream: &'a mut OriginalGpuStream<'ctx>,
    _mixed: &'a DeviceBuffer<'ctx>,
    _logits: &'a mut DeviceBuffer<'ctx>,
    commands: Option<Vec<Command>>,
    active: bool,
}
impl NativeHeadProjectionFlight<'_, '_> {
    pub fn wait(mut self) -> Result<()> {
        let op = self.stream.synchronize();
        if op.is_ok() {
            self.active = false;
            self.commands.take();
        } else {
            self.head.inner.failed.set(true);
            if let Some(c) = self.commands.take() {
                std::mem::forget(c);
            }
        }
        op
    }
}
impl Drop for NativeHeadProjectionFlight<'_, '_> {
    fn drop(&mut self) {
        if self.active && self.stream.synchronize().is_err() {
            self.head.inner.failed.set(true);
            if let Some(c) = self.commands.take() {
                std::mem::forget(c);
            }
        }
    }
}

/// Sealed-state of the three compiled native-head assets (`NATIVE`, `IQ`, `SAMPLER`). Probe only:
/// it allocates nothing and creates no kernel; the owners still refuse an unsealed asset themselves.
pub(crate) fn head_assets_sealed() -> [(&'static str, bool); 3] {
    [
        ("native_head.native", native_asset().is_some()),
        ("native_head.iq", iq_asset().is_some()),
        ("native_head.sampler", sampler_asset().is_some()),
    ]
}

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod alias_tests {
    use super::*;

    fn payload(bytes: usize) -> Vec<u8> {
        (0..bytes).map(|k| (k as u8).wrapping_mul(7).wrapping_add((k >> 8) as u8)).collect()
    }

    /// Needs any CUDA device: `cargo test -p leleka-cuda-driver --features cuda-driver --lib -- --ignored mapped_table_alias`.
    /// The alias `table_alias` returns is exactly a borrowed `DeviceBuffer` over a `cuMemHostAlloc` block's device pointer.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn mapped_table_alias_reads_the_host_bytes_and_costs_no_device_memory() {
        let driver = crate::Driver::load().unwrap();
        let context = driver.device(0).unwrap().create_context(256 << 20).unwrap();
        let bytes = 1360 * 1024;
        let expected = payload(bytes);
        let guard = context.enter().unwrap();
        let mapped = MappedAllocation::new(bytes);
        guard.finish().unwrap();
        let mut mapped = mapped.unwrap();
        mapped.write(0, &expected).unwrap();
        let handle = crate::ffi::BufferHandle::registered_bank_alias(mapped.address(0, bytes).unwrap(), bytes).unwrap();
        let alias = DeviceBuffer { context: &context, handle: Some(handle), bytes, _thread: std::marker::PhantomData, borrowed: true };
        assert_eq!(context.allocated_bytes(), 0, "an alias is not charged");
        let mut back = vec![0u8; bytes];
        alias.copy_to(&mut back).unwrap();
        assert!(back == expected, "the device reads the host copy through the alias");
        // dropping or releasing an alias frees nothing: a second alias of the same block still reads it
        drop(alias);
        let again = DeviceBuffer { context: &context, handle: Some(handle), bytes, _thread: std::marker::PhantomData, borrowed: true };
        let mut back = vec![0u8; bytes];
        again.copy_to(&mut back).unwrap();
        assert!(back == expected);
        again.release().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        let guard = context.enter().unwrap();
        let closed = mapped.close();
        guard.finish().unwrap();
        closed.unwrap();
    }

    /// Needs an sm_120 device (the sealed IQ PTX of the head/embedding): run on the 5090 server.
    #[test]
    #[ignore = "needs an sm_120 CUDA device (sealed PTX)"]
    fn native_embed_table_alias_reads_the_same_bytes_and_costs_no_device_memory() {
        let driver = crate::Driver::load().unwrap();
        let context = driver.device(0).unwrap().create_context(256 << 20).unwrap();
        // IQ4_XS (kind 23): 2560 columns are 10 blocks of 136 bytes = 1,360 bytes a row
        let (kind, n, vocab) = (23u32, 2560usize, 1024usize);
        let row = native_head_row_bytes(kind, n).unwrap();
        assert_eq!(row, 1360);
        let expected = payload(row * vocab);
        let embed = context.original_native_embed(kind, n, vocab, &expected).unwrap();
        let charged = context.allocated_bytes();
        let alias = embed.table_alias().unwrap();
        assert_eq!(alias.len(), expected.len());
        assert_eq!(context.allocated_bytes(), charged, "an alias is not charged");
        let mut back = vec![0u8; expected.len()];
        alias.copy_to(&mut back).unwrap();
        assert!(back == expected, "the alias reads the table's bytes");
        // it is a legal prompt-path table of this layout
        crate::OriginalMtpEmbedding::native(&alias, kind as i32, row, vocab).unwrap();
        drop(alias);
        assert_eq!(context.allocated_bytes(), charged);
        embed.close().unwrap();
    }
}
