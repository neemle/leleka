//! Exclusive resident transport. Every proof owns its actual workspace lease.
use super::*;
#[path = "mmq_native_activation.rs"]
pub(crate) mod native_activation;
#[path = "mmq_native_down.rs"]
mod native_down;
#[path = "iq3_native_integer_mma.rs"]
pub(crate) mod native_integer;
#[path = "mmq_original_group.rs"]
pub(crate) mod original_group;
const INPUT: usize = 0;
const CHUNK: usize = 1;
const GROUP: usize = 2;
const GATE: usize = 3;
const UP: usize = 4;
const HIDDEN: usize = 5;
const DOWN_Q8: usize = 6;
const DOWN: usize = 7;
const SCRATCH: usize = 8;
const IDS: usize = 9;
const STATUS: usize = 10;
// PTX is supplied only by ROOT's pinned GPU-hidden compiler. No placeholder artifact.
pub(crate) fn asset() -> Result<&'static [u8]> {
    let b = include_bytes!("mmq_resident_helpers.ptx");
    if b.last() != Some(&0) || !b[..b.len() - 1].is_ascii() || b[..b.len() - 1].contains(&0) {
        return Err(Error::InvalidDriverValue("MMQ resident artifact"));
    }
    if b.len() != 4046
        || crate::qwen_ffi::sha256(&b[..b.len() - 1])
            != [
                0x87, 0x0c, 0x6b, 0xc8, 0xa6, 0xec, 0x32, 0x0a, 0x05, 0x9c, 0x50, 0xbe, 0x9d, 0x5c,
                0x96, 0x2f, 0xed, 0xec, 0x86, 0x63, 0x4d, 0x98, 0x8f, 0xc0, 0xe6, 0xb9, 0xd7, 0xed,
                0xea, 0x11, 0x8d, 0x89,
            ]
    {
        return Err(Error::InvalidDriverValue("MMQ resident artifact digest"));
    }
    Ok(b)
}
// Each command owns its fixed ABI Box. Moving the vector never moves the
// pointees; all owners remain live until the final synchronize and context pop.
type DownCopyHandles = (ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle);
enum QueuedCommand {
    Helper(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    OriginalSwiglu(ffi::FunctionHandle, u32, ffi::MmqOriginalSwigluArguments),
    OriginalHelper(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    OriginalGather(ffi::FunctionHandle, u32, ffi::MmqOriginalGatherArguments),
    Quantize(ffi::FunctionHandle, Layout, ffi::MmqQuantArguments),
    NativeQuantize(ffi::FunctionHandle, u32, ffi::Q8QuantizeArguments),
    Project(ffi::FunctionHandle, Layout, u32, ffi::MmqArguments),
    Fixup(ffi::FunctionHandle, u32, ffi::MmqFixupArguments),
    Swiglu(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    NativeDown(ffi::FunctionHandle, u32, ffi::ProjectionArguments),
    NativeIntegerDot(ffi::FunctionHandle, u32, ffi::Iq3NativeIntegerArguments),
    NativeIntegerReduce(ffi::FunctionHandle, u32, ffi::Iq3NativeIntegerArguments),
}
impl QueuedCommand {
    fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::OriginalGather(f, words, args) => context
                .driver
                .api
                .launch_mmq_original_gather(*f, *words, args),
            Self::OriginalHelper(f, words, args) => context
                .driver
                .api
                .launch_mmq_original_group_helper(*f, *words, args),
            Self::OriginalSwiglu(f, rows, args) => context
                .driver
                .api
                .launch_mmq_original_swiglu(*f, *rows, args),
            Self::NativeIntegerDot(f, tokens, args) => context
                .driver
                .api
                .launch_iq3_native_integer(*f, *tokens, false, args),
            Self::NativeIntegerReduce(f, tokens, args) => context
                .driver
                .api
                .launch_iq3_native_integer(*f, *tokens, true, args),
            Self::Helper(f, words, args) => {
                context.driver.api.launch_mmq_resident(*f, *words, args)
            }
            Self::Quantize(f, layout, args) => context.driver.api.quantize_mmq(*f, *layout, args),
            Self::NativeQuantize(f, grid, args) => {
                context.driver.api.launch_q8_quantize(*f, *grid, args)
            }
            Self::Project(f, layout, grid, args) => {
                context.driver.api.project_mmq(*f, *layout, *grid, args)
            }
            Self::Fixup(f, grid, args) => context.driver.api.fixup_mmq(*f, *grid, args),
            Self::NativeDown(f, tokens, args) => context
                .driver
                .api
                .launch_grouped_projection(*f, 640, *tokens, args),
            Self::Swiglu(f, tokens, args) => context
                .driver
                .api
                .launch_grouped_swiglu(*f, 5, *tokens, args),
        }
    }
}
fn commands() -> Result<Vec<QueuedCommand>> {
    let mut result = Vec::new();
    // Closed stages need at most five commands, never an unbounded launch list.
    result
        .try_reserve_exact(5)
        .map_err(|_| Error::HostAllocation)?;
    Ok(result)
}
/// Explicit experimental workspace, precharged before lazy expert cache growth.
pub struct MmqWorkspace<'ctx> {
    experiment: Option<MmqExperiment<'ctx>>,
    context: &'ctx Context<'ctx>,
    helper: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; 3]>,
    buffers: [Option<DeviceBuffer<'ctx>>; 11],
    failed: bool,
    native_activation: Option<native_activation::NativeActivation<'ctx>>,
    native_integer: Option<native_integer::NativeInteger<'ctx>>,
    original_group: Option<original_group::OriginalGroupBank<'ctx>>,
}
pub struct MmqChunkActivation<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    tokens: u32,
    original: bool,
}
pub struct MmqGroupActivation<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    tokens: u32,
    original: bool,
}
pub struct MmqHidden<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    tokens: u32,
    original: bool,
}
/// Immutable actual finite Down output. No public mutable device view.
pub struct FiniteMmqOutput<'lease, 'ctx> {
    workspace: &'lease mut MmqWorkspace<'ctx>,
    tokens: u32,
}
impl Context<'_> {
    pub fn mmq_workspace(&self) -> Result<MmqWorkspace<'_>> {
        MmqWorkspace::new(self, false, false)
    }
}
impl Context<'_> {
    /// Explicit experimental native-half-Q8 policy, eagerly charged before cache growth.
    pub fn native_mmq_workspace(&self) -> Result<MmqWorkspace<'_>> {
        MmqWorkspace::new(self, true, false)
    }
}
impl Context<'_> {
    /// Experimental GU18 only: exact native Q8/HALF transport, raw int32 MMA dots,
    /// original integer truncation and warp float reduction. Separately charged 12.5 MiB.
    /// Requires ROOT's sealed PTX and numerical admission; serving never selects this API.
    pub fn native_integer_iq3_mmq_workspace(&self) -> Result<MmqWorkspace<'_>> {
        MmqWorkspace::new(self, true, true)
    }
}
impl Context<'_> {
    /// Explicit Original prompt kernels alongside the unchanged optional native
    /// operators. Unsealed additional templates refuse before any allocation.
    pub fn native_integer_iq3_mmq_original_formats_workspace(&self) -> Result<MmqWorkspace<'_>> {
        original_formats_asset(5)?;
        original_formats_asset(6)?;
        let mut owner = MmqWorkspace::new(self, true, true)?;
        let result = owner
            .experiment
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .enable_original_formats();
        if let Err(error) = result {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
}
impl<'ctx> MmqWorkspace<'ctx> {
    fn new(
        context: &'ctx Context<'ctx>,
        native_policy: bool,
        integer_policy: bool,
    ) -> Result<Self> {
        if integer_policy {
            if context.is_poisoned() || context.handle.is_none() {
                return Err(Error::ContextPoisoned);
            }
            // Refuse before allocating any module/buffer until compiled artifact is sealed.
            native_integer::asset()?;
            if !native_policy {
                return Err(Error::UnsupportedProjection);
            }
        }
        let experiment = context.mmq_experiment()?;
        let scratch = (experiment.sms as usize)
            .checked_mul(64 * 128 * 4)
            .ok_or(Error::BudgetExceeded)?;
        let sizes = [
            655360, 193536, 193536, 163840, 163840, 163840, 82944, 655360, scratch, 256, 4,
        ];
        let charge = sizes.iter().try_fold(
            if native_policy {
                native_activation::CHARGE
                    + if integer_policy {
                        native_integer::CHARGE
                    } else {
                        0
                    }
            } else {
                0
            },
            |a, b| a.checked_add(*b).ok_or(Error::BudgetExceeded),
        )?;
        if context
            .allocated_bytes()
            .checked_add(charge)
            .is_none_or(|n| n > context.budget)
        {
            return combine(Err(Error::BudgetExceeded), experiment.close());
        }
        let mut owner = Self {
            experiment: Some(experiment),
            context,
            helper: None,
            functions: None,
            buffers: std::array::from_fn(|_| None),
            failed: false,
            native_activation: None,
            native_integer: None,
            original_group: None,
        };
        let result = (|| {
            if native_policy {
                owner.native_activation = Some(native_activation::NativeActivation::new(context)?);
            }
            if integer_policy {
                owner.native_integer = Some(native_integer::NativeInteger::new(context)?);
            }
            let guard = context.enter()?;
            let loaded = (|| {
                let m = context.driver.api.load_mmq_resident()?;
                owner.helper = Some(m);
                let mut fs = Vec::new();
                fs.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
                for k in 0..3 {
                    fs.push(context.driver.api.mmq_resident_function(m, k)?);
                }
                owner.functions = Some(fs.try_into().map_err(|_| Error::InvalidProjectionShape)?);
                Ok(())
            })();
            combine(loaded, guard.finish())?;
            for (i, size) in sizes.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(size)?);
            }
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers
            .iter()
            .flatten()
            .map(|b| b.bytes)
            .sum::<usize>()
            + self
                .original_group
                .as_ref()
                .map_or(0, |b| b.allocated_bytes())
            + self
                .native_activation
                .as_ref()
                .map_or(0, |_| native_activation::CHARGE)
            + self
                .native_integer
                .as_ref()
                .map_or(0, |_| native_integer::CHARGE)
    }
    fn check(&self) -> Result<()> {
        if self.failed
            || self.context.is_poisoned()
            || self.context.handle.is_none()
            || self.functions.is_none()
            || self.experiment.is_none()
            || self.buffers.iter().any(Option::is_none)
        {
            return Err(Error::ContextPoisoned);
        }
        if let Some(integer) = &self.native_integer {
            integer.check()?;
            let native = self
                .native_activation
                .as_ref()
                .ok_or(Error::UnsupportedProjection)?
                .buffer()?;
            if integer.overlaps(native.handle.ok_or(Error::ContextPoisoned)?, native.bytes)? {
                return Err(Error::OutputAliasesInput);
            }
        }
        if let Some(native) = &self.native_activation {
            native.check()?;
        }
        Ok(())
    }
    fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        self.buffers[index].as_ref().ok_or(Error::ContextPoisoned)
    }
    fn handle(&self, index: usize, bytes: usize, alignment: u64) -> Result<ffi::BufferHandle> {
        let b = self.buffer(index)?;
        if bytes == 0 || bytes > b.bytes {
            return Err(Error::InvalidProjectionShape);
        }
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(b.bytes, alignment)?;
        Ok(h)
    }
    fn kernel(&self, kind: usize) -> Result<ffi::FunctionHandle> {
        self.check()?;
        self.functions
            .ok_or(Error::ContextPoisoned)
            .map(|f| f[kind])
    }
    fn fail<T>(&mut self, r: Result<T>) -> Result<T> {
        if r.is_err() {
            self.failed = true;
        }
        r
    }
    fn zero_command(&self, index: usize, bytes: usize) -> Result<QueuedCommand> {
        if !bytes.is_multiple_of(4) {
            return Err(Error::InvalidProjectionShape);
        }
        let h = self.handle(index, bytes, 4)?;
        Ok(QueuedCommand::Helper(
            self.kernel(0)?,
            (bytes / 4) as u32,
            ffi::MmqResidentArguments::zero(h, (bytes / 4) as u32),
        ))
    }
    #[cfg(test)]
    fn zero(&self, index: usize, bytes: usize) -> Result<()> {
        let mut commands = commands()?;
        commands.push(self.zero_command(index, bytes)?);
        self.run_queued(commands, None).map(|_| ())
    }
    fn run_queued(
        &self,
        mut commands: Vec<QueuedCommand>,
        status: Option<ffi::BufferHandle>,
    ) -> Result<u32> {
        self.check()?;
        if commands.is_empty() || commands.len() > 5 {
            return Err(Error::InvalidProjectionShape);
        }
        // Owned host destination, never a borrowed stack slice given to CUDA.
        // Even a failed copy can describe prior work and must retain its storage.
        let mut staging = bytes(4)?;
        let guard = self.context.enter()?;
        let mut operation = Ok(());
        for command in &mut commands {
            operation = command.launch(self.context);
            if operation.is_err() {
                break;
            }
        }
        if operation.is_ok()
            && let Some(status) = status
        {
            operation = self.context.driver.api.copy_to(status, &mut staging);
        }
        if operation.is_err() {
            self.context.poisoned.set(true);
        }
        // Identical primary/sync/pop precedence to Context::complete_launch.
        // No argument or status owner can drop before all attempted work ends.
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget((commands, staging));
            return combine(combine(operation, sync), pop).map(|_| 0);
        }
        combine(combine(operation, sync), pop)?;
        Ok(u32::from_le_bytes(staging.as_chunks::<4>().0[0]))
    }
    fn finish_finite(
        &self,
        mut commands: Vec<QueuedCommand>,
        index: usize,
        amount: usize,
        q8: bool,
    ) -> Result<()> {
        let tail = if q8 { 9216 } else { 0 };
        let bytes = if q8 {
            amount.checked_mul(144).and_then(|n| n.checked_add(tail))
        } else {
            amount.checked_mul(4)
        }
        .ok_or(Error::InvalidProjectionShape)?;
        let source = self.handle(index, bytes, 4)?;
        let status = self.handle(STATUS, 4, 4)?;
        if source.overlaps(self.buffer(index)?.bytes, status, 4) {
            return Err(Error::OutputAliasesInput);
        }
        // All validation and owner construction precede the first launch.
        if commands.len() > 3 {
            return Err(Error::InvalidProjectionShape);
        }
        commands.push(self.zero_command(STATUS, 4)?);
        commands.push(QueuedCommand::Helper(
            self.kernel(1)?,
            (bytes / 4) as u32,
            ffi::MmqResidentArguments::finite(
                source,
                status,
                u32::from(q8),
                amount as u32,
                tail as u32,
            ),
        ));
        match self.run_queued(commands, Some(status))? {
            0 => Ok(()),
            1 | 3 if q8 => Err(Error::InvalidQ8Activation),
            2 if q8 => Err(Error::InvalidDriverValue("MMQ dirty Q8 tail")),
            1 if !q8 => Err(Error::NonFiniteMmqOutput(match index {
                GATE => "Gate",
                UP => "Up",
                HIDDEN => "SwiGLU",
                DOWN => "Down",
                _ => "unknown",
            })),
            _ => Err(Error::InvalidDriverValue("MMQ finite witness")),
        }
    }
    #[cfg(test)]
    fn finite(&self, index: usize, amount: usize, q8: bool) -> Result<()> {
        self.finish_finite(commands()?, index, amount, q8)
    }
    fn quantize(&self, input: usize, packed: usize, l: Layout) -> Result<()> {
        self.quantize_with_operator(input, packed, l, false)
    }
    fn quantize_with_operator(
        &self,
        input: usize,
        packed: usize,
        l: Layout,
        original: bool,
    ) -> Result<()> {
        if !original && self.native_activation.is_some() {
            return self.quantize_native(input, packed, l);
        }
        let ih = self.handle(input, l.input, 16)?;
        let qh = self.handle(packed, l.packed, 16)?;
        if ih.overlaps(self.buffer(input)?.bytes, qh, self.buffer(packed)?.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        e.check()?;
        let mut commands = commands()?;
        commands.push(self.zero_command(packed, l.packed)?);
        commands.push(QueuedCommand::Quantize(
            e.quantizer.ok_or(Error::ContextPoisoned)?,
            l,
            ffi::MmqQuantArguments::new(ih, qh, l),
        ));
        self.finish_finite(commands, packed, l.payload / 144, true)
    }

    fn quantize_native(&self, input: usize, packed: usize, l: Layout) -> Result<()> {
        self.check()?;
        let ih = self.handle(input, l.input, 16)?;
        let qh = self.handle(packed, l.packed, 16)?;
        let sh = self.handle(STATUS, 4, 4)?;
        let sources = [
            (ih, self.buffer(input)?.bytes),
            (qh, self.buffer(packed)?.bytes),
            (sh, 4),
        ];
        for i in 0..sources.len() {
            for j in i + 1..sources.len() {
                if sources[i]
                    .0
                    .overlaps(sources[i].1, sources[j].0, sources[j].1)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let n = self
            .native_activation
            .as_ref()
            .ok_or(Error::InvalidProjectionShape)?;
        let nh = n.buffer()?.handle.ok_or(Error::ContextPoisoned)?;
        for b in self.buffers.iter().flatten() {
            if nh.overlaps(
                native_activation::CHARGE,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let mut cmds = commands()?;
        cmds.push(self.zero_command(STATUS, 4)?);
        n.append(&mut cmds, ih, qh, sh, l)?;
        // Preserve native status bits: never zero between native quantize and proof.
        cmds.push(QueuedCommand::Helper(
            self.kernel(1)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::finite(qh, sh, 1, (l.payload / 144) as u32, 9216),
        ));
        match self.run_queued(cmds, Some(sh))? {
            0 => Ok(()),
            _ => Err(Error::InvalidQ8Activation),
        }
    }

    fn project(
        &self,
        weights: &MmqWeights<'_>,
        packed: usize,
        out: usize,
        tokens: u32,
    ) -> Result<()> {
        self.project_with_operator(weights, packed, out, tokens, false)
    }
    fn project_with_operator(
        &self,
        weights: &MmqWeights<'_>,
        packed: usize,
        out: usize,
        tokens: u32,
        original: bool,
    ) -> Result<()> {
        self.check()?;
        let l = weights
            .format
            .adaptive_layout(tokens, MmqProfile::OriginalAdaptive)?;
        let w = weights.native_buffer()?;
        if !std::ptr::eq(self.context, weights.context) {
            return Err(Error::ContextMismatch);
        }
        let wh = w.handle.ok_or(Error::ContextPoisoned)?;
        wh.validate_projection_extent(w.bytes, 2)?;
        let ph = self.handle(packed, l.packed, 16)?;
        let oh = self.handle(out, l.output, 4)?;
        for (h, n) in [
            (ph, self.buffer(packed)?.bytes),
            (oh, self.buffer(out)?.bytes),
        ] {
            if wh.overlaps(w.bytes, h, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if ph.overlaps(self.buffer(packed)?.bytes, oh, self.buffer(out)?.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        if let Some(integer) = &self.native_integer
            && !original
        {
            if matches!(weights.format, MmqFormat::Iq2SGateUp) {
                return Err(Error::UnsupportedProjection);
            }
            if matches!(weights.format, MmqFormat::Iq3XxsGateUp) {
                if self.native_activation.is_none() || packed != GROUP || !matches!(out, GATE | UP)
                {
                    return Err(Error::UnsupportedProjection);
                }
                for b in self.buffers.iter().flatten() {
                    if integer.overlaps(b.handle.ok_or(Error::ContextPoisoned)?, b.bytes)? {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                let mut queued = commands()?;
                integer.append(&mut queued, wh, ph, oh, l)?;
                return self.finish_finite(queued, out, l.output / 4, false);
            }
        }
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        e.check()?;
        let tiles = l.rows / 128;
        let efficiency = 100 * tiles / (e.sms * tiles.div_ceil(e.sms));
        let grid = if efficiency >= 90 || crate::arch_ptx::stream_k_off() { tiles } else { e.sms };
        let fixup = !tiles.is_multiple_of(grid);
        let temp = if fixup {
            let n = grid as usize * l.tile.width() as usize * 128 * 4;
            let th = self.handle(SCRATCH, n, 4)?;
            for (h, b) in [
                (wh, w.bytes),
                (ph, self.buffer(packed)?.bytes),
                (oh, self.buffer(out)?.bytes),
            ] {
                if th.overlaps(self.buffer(SCRATCH)?.bytes, h, b) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            Some(th)
        } else {
            None
        };
        let mut commands = commands()?;
        if fixup {
            commands.push(
                self.zero_command(SCRATCH, grid as usize * l.tile.width() as usize * 128 * 4)?,
            );
        }
        let f = e.function(weights.format, l.tile, false)?;
        commands.push(QueuedCommand::Project(
            f,
            l,
            grid,
            ffi::MmqArguments::new(wh, ph, oh, temp, l),
        ));
        if let Some(th) = temp {
            let f = e.function(weights.format, l.tile, true)?;
            commands.push(QueuedCommand::Fixup(
                f,
                grid,
                ffi::MmqFixupArguments::new(oh, th, l),
            ));
        }
        self.finish_finite(commands, out, l.output / 4, false)
    }
    pub fn prepare_gate_up_chunk<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.prepare_gate_up_chunk_with_operator(values, tokens, false)
    }
    /// Mint an affine Original-prompt activation using the actual D4 quantizer,
    /// independently of this workspace's optional native integer operators.
    pub fn prepare_original_gate_up_chunk<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.check()?;
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        if e.original_functions.is_none() || e.original_fixups.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        self.prepare_gate_up_chunk_with_operator(values, tokens, true)
    }
    fn prepare_gate_up_chunk_with_operator<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
        original: bool,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.check()?;
        let l = MmqFormat::Iq3XxsGateUp.layout(tokens)?;
        if values.len() != l.input / 4 || values.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidQ8Activation);
        }
        let mut b = bytes(l.input)?;
        for (v, d) in values.iter().zip(b.as_chunks_mut::<4>().0) {
            *d = v.to_le_bytes();
        }
        let r = (|| {
            let dst = self.buffers[INPUT].as_mut().ok_or(Error::ContextPoisoned)?;
            // Only the complete current source prefix is read by the closed quantizer.
            dst.copy_from_range(0, &b)?;
            self.quantize_with_operator(INPUT, CHUNK, l, original)
        })();
        if matches!(
            &r,
            Err(Error::Driver { .. }) | Err(Error::Multiple { .. }) | Err(Error::UnexpectedContext)
        ) {
            self.context.poisoned.set(true);
        }
        self.fail(r)?;
        Ok(MmqChunkActivation {
            workspace: self,
            tokens,
            original,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut r = self.original_group.take().map_or(Ok(()), |n| n.close());
        r = combine(r, self.native_integer.take().map_or(Ok(()), |n| n.close()));
        r = combine(
            r,
            self.native_activation.take().map_or(Ok(()), |n| n.close()),
        );
        for b in &mut self.buffers {
            if let Some(b) = b.take() {
                let step = b.release();
                if step.is_err() {
                    self.context.poisoned.set(true);
                }
                r = combine(r, step);
            }
        }
        if let Some(m) = self.helper.take() {
            let step = match self.context.enter() {
                Ok(g) => combine(self.context.driver.api.unload(m), g.finish()),
                Err(e) => Err(e),
            };
            if step.is_err() {
                self.context.poisoned.set(true);
            }
            r = combine(r, step);
        }
        if let Some(e) = self.experiment.take() {
            r = combine(r, e.close());
        }
        r
    }
}
impl Drop for MmqWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'ctx> MmqChunkActivation<'_, 'ctx> {
    pub fn gather_gate_up<'lease>(
        &'lease mut self,
        indices: &[u32],
    ) -> Result<MmqGroupActivation<'lease, 'ctx>> {
        self.workspace.check()?;
        if indices.is_empty()
            || indices.len() > 64
            || indices.iter().any(|i| *i >= self.tokens)
            || indices.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(Error::InvalidProjectionShape);
        }
        let t = indices.len() as u32;
        let l = MmqFormat::Iq3XxsGateUp.layout(t)?;
        let w = &mut *self.workspace;
        let r = (|| {
            let mut ids = [0u8; 256];
            for (i, x) in indices.iter().enumerate() {
                ids[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            w.buffers[IDS]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from(&ids)?;
            let source = w.handle(
                CHUNK,
                MmqFormat::Iq3XxsGateUp.layout(self.tokens)?.packed,
                16,
            )?;
            let out = w.handle(GROUP, l.packed, 16)?;
            let ids = w.handle(IDS, 256, 4)?;
            for (a, an, b, bn) in [
                (source, w.buffer(CHUNK)?.bytes, out, w.buffer(GROUP)?.bytes),
                (ids, 256, out, w.buffer(GROUP)?.bytes),
            ] {
                if a.overlaps(an, b, bn) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            let mut commands = commands()?;
            commands.push(w.zero_command(GROUP, l.packed)?);
            commands.push(QueuedCommand::Helper(
                w.kernel(2)?,
                (l.payload / 4) as u32,
                ffi::MmqResidentArguments::gather(
                    source,
                    ids,
                    out,
                    self.tokens,
                    t,
                    l.padded_columns / 128,
                ),
            ));
            w.finish_finite(commands, GROUP, l.payload / 144, true)
        })();
        w.fail(r)?;
        Ok(MmqGroupActivation {
            workspace: w,
            tokens: t,
            original: self.original,
        })
    }
}
impl<'lease, 'ctx> MmqGroupActivation<'lease, 'ctx> {
    pub fn gate_up(
        self,
        gate: &MmqWeights<'_>,
        up: &MmqWeights<'_>,
    ) -> Result<MmqHidden<'lease, 'ctx>> {
        let admitted = |format| {
            matches!(format, MmqFormat::Iq3XxsGateUp | MmqFormat::Iq2SGateUp)
                || (self.original
                    && matches!(
                        format,
                        MmqFormat::Iq3SGateUp | MmqFormat::Iq4XsGateUp | MmqFormat::Iq4NlGateUp
                    ))
        };
        if !admitted(gate.format) || !admitted(up.format) {
            return Err(Error::InvalidProjectionShape);
        }
        let w = self.workspace;
        let t = self.tokens;
        if !self.original
            && w.native_integer.is_some()
            && (gate.format != MmqFormat::Iq3XxsGateUp || up.format != MmqFormat::Iq3XxsGateUp)
        {
            return Err(Error::UnsupportedProjection);
        }
        let r = (|| {
            if self.original {
                w.project_with_operator(gate, GROUP, GATE, t, true)?;
                w.project_with_operator(up, GROUP, UP, t, true)?;
            } else {
                w.project(gate, GROUP, GATE, t)?;
                w.project(up, GROUP, UP, t)?;
            }
            let a = w.handle(GATE, t as usize * 2560, 4)?;
            let b = w.handle(UP, t as usize * 2560, 4)?;
            let c = w.handle(HIDDEN, t as usize * 2560, 4)?;
            if c.overlaps(w.buffer(HIDDEN)?.bytes, a, w.buffer(GATE)?.bytes)
                || c.overlaps(w.buffer(HIDDEN)?.bytes, b, w.buffer(UP)?.bytes)
            {
                return Err(Error::OutputAliasesInput);
            }
            let guard = w.context.enter()?;
            let k = combine(
                w.context.fixed_kernel(FixedOperation::GroupedSwiglu),
                guard.finish(),
            )?;
            let mut commands = commands()?;
            commands.push(QueuedCommand::Swiglu(
                k.function,
                t,
                ffi::ProjectionArguments::new(a, b, c, 640, 640),
            ));
            w.finish_finite(commands, HIDDEN, t as usize * 640, false)
        })();
        w.fail(r)?;
        Ok(MmqHidden {
            workspace: w,
            tokens: t,
            original: self.original,
        })
    }
}
impl<'lease, 'ctx> MmqHidden<'lease, 'ctx> {
    pub fn down(self, weights: &MmqWeights<'_>) -> Result<FiniteMmqOutput<'lease, 'ctx>> {
        if !matches!(weights.format, MmqFormat::Iq4NlDown | MmqFormat::Q2Down) {
            return Err(Error::InvalidProjectionShape);
        }
        let w = self.workspace;
        let t = self.tokens;
        let r = (|| {
            let l = weights.format.layout(t)?;
            if self.original {
                w.quantize_with_operator(HIDDEN, DOWN_Q8, l, true)?;
                w.project_with_operator(weights, DOWN_Q8, DOWN, t, true)
            } else {
                w.quantize(HIDDEN, DOWN_Q8, l)?;
                if w.native_integer.is_some() {
                    w.project_native_down(weights, t)
                } else {
                    w.project(weights, DOWN_Q8, DOWN, t)
                }
            }
        })();
        w.fail(r)?;
        Ok(FiniteMmqOutput {
            workspace: w,
            tokens: t,
        })
    }
}
impl FiniteMmqOutput<'_, '_> {
    pub fn tokens(&self) -> u32 {
        self.tokens
    }
    pub fn copy_down_column_to_slot(
        &self,
        column: u32,
        destination: &mut DeviceBuffer<'_>,
        slot: u32,
    ) -> Result<()> {
        self.copy_down_columns_to_slots(&mut [(column, destination, slot)])
    }
    /// Copy a bounded group of actual finite Down columns into disjoint whole
    /// ten-slot packets. All copies finish before return; the caller publishes
    /// its route/coverage proofs only after this method succeeds.
    pub fn copy_down_columns_to_slots(
        &self,
        copies: &mut [(u32, &mut DeviceBuffer<'_>, u32)],
    ) -> Result<()> {
        let w = &*self.workspace;
        w.check()?;
        if copies.is_empty()
            || copies.len() > 64
            || copies.windows(2).any(|pair| pair[0].0 >= pair[1].0)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let source = w.handle(DOWN, self.tokens as usize * 10240, 4)?;
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(copies.len())
            .map_err(|_| Error::HostAllocation)?;
        // No device operation occurs until every owner/span is admitted.
        for (column, destination, slot) in copies.iter() {
            if *column >= self.tokens || *slot >= 10 || destination.bytes != 102400 {
                return Err(Error::InvalidProjectionShape);
            }
            if !std::ptr::eq(w.context, destination.context) {
                return Err(Error::ContextMismatch);
            }
            let target = destination.handle.ok_or(Error::ContextPoisoned)?;
            target.validate_projection_extent(102400, 4)?;
            if source.overlaps(w.buffer(DOWN)?.bytes, target, 102400)
                || handles
                    .iter()
                    .any(|(whole, _, _): &DownCopyHandles| whole.overlaps(102400, target, 102400))
            {
                return Err(Error::OutputAliasesInput);
            }
            let part =
                source.checked_subspan(w.buffer(DOWN)?.bytes, *column as usize * 10240, 10240)?;
            handles.push((target, target.moe_down_slot(*slot)?, part));
        }
        let guard = w.context.enter()?;
        let mut copy = Ok(());
        for (_, target, source) in &handles {
            copy = w.context.driver.api.copy_moe_down(*target, *source);
            if copy.is_err() {
                break;
            }
        }
        let sync = w.context.driver.api.synchronize();
        let pop = guard.finish();
        if copy.is_err() || sync.is_err() || pop.is_err() {
            w.context.poisoned.set(true);
        }
        // These are value-only handles; actual allocations stay borrowed and
        // context poisoning prevents uncertain release/reuse after any failure.
        combine(combine(copy, sync), pop)
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "mmq_resident_gpu.rs"]
mod mmq_resident_gpu_tests;

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "mmq_native_resident_gpu.rs"]
mod mmq_native_resident_gpu_tests;
