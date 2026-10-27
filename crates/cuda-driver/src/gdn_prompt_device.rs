//! Literal Original prompt GDN over the physical R/GR arena. No mixed or Block
//! payload roundtrip and no fabricated DeviceBuffer for a carved span.
use super::*;
use crate::original_prefill_arena::OriginalPromptSpan;
use crate::original_prefill_layout::PrefillPhase;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::{NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceGrRead};
const SCRATCH: usize = 52_428_800;
const HISTORY: usize = 122_880;
const RESERVE: usize = 128 << 20;

pub struct OriginalGdnPromptDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: usize,
    profile: crate::GrNativeProfile,
    batch: Option<GdnPrefillBatch<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    history: [Option<DeviceBuffer<'ctx>>; 2],
    /// `prefill_stage.cu`: element-parallel weight dequantization and the kernels with their guards folded in.
    stage: Option<KernelModule>,
    failed: bool,
}
/// Actual complete role owners; source/row/current prior are authenticated by runtime.
pub struct OriginalGdnPromptWeights<'w, 'ctx> {
    pub matrices: [&'w DeviceBuffer<'ctx>; 5], // QKV,Z,Out,Alpha,Beta
    pub formats: [GdnNativeFormat; 3],
    pub aux: [&'w DeviceBuffer<'ctx>; 4],
}
enum DeviceCommand {
    Kernel {
        function: ffi::FunctionHandle,
        grid: [u32; 3],
        block: [u32; 3],
        args: ffi::GdnPrefillArguments,
    },
    Gemm {
        bf16: bool,
        x: ffi::BufferHandle,
        w: ffi::BufferHandle,
        y: ffi::BufferHandle,
        n: i32,
        k: i32,
        ldy: i32,
        offset: usize,
        beta: f32,
    },
    /// A `prefill_stage` kernel (1-D grid, 256 threads).
    Stage {
        index: usize,
        grid: u32,
        block: u32,
        args: KernelArguments,
    },
}
impl<'ctx> Context<'ctx> {
    pub fn original_gdn_prompt_device(
        &'ctx self,
        capacity: usize,
        profile: crate::GrNativeProfile,
    ) -> Result<OriginalGdnPromptDevice<'ctx>> {
        OriginalGdnPromptDevice::new(self, capacity, profile)
    }
}
impl<'ctx> OriginalGdnPromptDevice<'ctx> {
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(SCRATCH + 2 * HISTORY + STATUS_BYTES)
    }
    fn new(
        context: &'ctx Context<'ctx>,
        capacity: usize,
        profile: crate::GrNativeProfile,
    ) -> Result<Self> {
        let required = Self::device_bytes(capacity)?
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            capacity,
            profile,
            batch: None,
            scratch: None,
            history: [None, None],
            stage: None,
            failed: false,
        };
        let operation = (|| -> Result<()> {
            owner.batch = Some(context.gdn_prefill_batch_for_prompt(capacity)?);
            owner.scratch = Some(context.allocate(SCRATCH)?);
            for slot in &mut owner.history {
                *slot = Some(context.allocate(HISTORY)?)
            }
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = operation {
            let _ = owner.close();
            return Err(e);
        }
        Ok(owner)
    }
    pub fn is_failed(&self) -> bool {
        self.failed
            || self.context.is_poisoned()
            || self.batch.as_ref().is_none_or(GdnPrefillBatch::is_failed)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.batch
            .as_ref()
            .map_or(0, GdnPrefillBatch::allocated_bytes)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
            + self
                .history
                .iter()
                .flatten()
                .map(DeviceBuffer::len)
                .sum::<usize>()
    }
    /// Consumes the actual affine GR read. `state` is untouched prior; only
    /// `next_state` is written. Runtime alone may adopt it after this clean drain.
    #[allow(clippy::too_many_arguments)]
    pub fn produce<'arena, 'loan>(
        &mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: OriginalGdnPromptWeights<'_, 'ctx>,
        state: &DeviceBuffer<'ctx>,
        next_state: &DeviceBuffer<'ctx>,
        history: &[f32],
    ) -> Result<(OriginalDeviceBlock<'arena, 'loan, 'ctx>, Box<[f32]>)> {
        let lease = read.lease();
        let t = read.rows();
        if self.is_failed() || lease.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !read.context_matches(self.context) {
            return Err(Error::ContextMismatch);
        }
        if !(1..=self.capacity).contains(&t) || history.len() != HISTORY_WORDS {
            return Err(Error::InvalidQwenShape);
        }
        if history.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("GDN prior history"));
        }
        workspace.validate_context(self.context)?;
        let batch = self.batch.as_ref().ok_or(Error::ContextPoisoned)?;
        let status = batch.status_handle()?;
        let mut bindings = Bindings::new();
        let mut buffer =
            |role: Role, b: &DeviceBuffer<'_>, bytes: usize| -> Result<ffi::BufferHandle> {
                if !std::ptr::eq(b.context, self.context) {
                    return Err(Error::ContextMismatch);
                }
                if b.len() != bytes {
                    return Err(Error::InvalidQwenShape);
                }
                let h = b.handle.ok_or(Error::ContextPoisoned)?;
                h.validate_projection_extent(bytes, 4)?;
                workspace.reject_alias(h, bytes)?;
                if h.overlaps(bytes, status, STATUS_BYTES) {
                    return Err(Error::OutputAliasesInput);
                }
                bindings.bind(role, h, bytes)?;
                Ok(h)
            };
        let scratch = buffer(
            Role::Scratch,
            self.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
            SCRATCH,
        )?;
        let hin = buffer(
            Role::History,
            self.history[0].as_ref().ok_or(Error::ContextPoisoned)?,
            HISTORY,
        )?;
        let hout = buffer(
            Role::NextHistory,
            self.history[1].as_ref().ok_or(Error::ContextPoisoned)?,
            HISTORY,
        )?;
        let sin = buffer(Role::StateIn, state, STATE_WORDS * 4)?;
        let sout = buffer(Role::StateOut, next_state, STATE_WORDS * 4)?;
        let mut w = [sin; 5];
        for (i, role, n, k) in [
            (0, Role::QkvW, C, N),
            (1, Role::ZW, ZV, N),
            (2, Role::OutW, N, ZV),
            (3, Role::AlphaW, HV, N),
            (4, Role::BetaW, HV, N),
        ] {
            let bytes = if i < 3 {
                weights.formats[i].matrix_bytes(n, k)?
            } else {
                n * k * 2
            };
            w[i] = buffer(role, weights.matrices[i], bytes)?;
        }
        let mut a = [sin; 4];
        for (i, role, n) in [
            (0, Role::ConvW, C * 4 * 4),
            (1, Role::Dt, HV * 4),
            (2, Role::SsmA, HV * 4),
            (3, Role::Gamma, S * 4),
        ] {
            a[i] = buffer(role, weights.aux[i], n)?;
        }
        drop(buffer);
        let mut carved = |role: Role,
                          phase: Option<(&str, usize)>,
                          common: Option<(OriginalPromptSpan, usize)>|
         -> Result<ffi::BufferHandle> {
            let (h, capacity, bytes) = if let Some((name, width)) = phase {
                let (h, n) = lease.span(PrefillPhase::Gdn, name)?;
                (h, n, t * width)
            } else {
                let (r, width) = common.ok_or(Error::InvalidQwenShape)?;
                let (h, n) = lease.common_span(r)?;
                (h, n, t * width)
            };
            let h = h.checked_subspan(capacity, 0, bytes)?;
            h.validate_projection_extent(bytes, 2)?;
            workspace.reject_alias(h, bytes)?;
            if h.overlaps(bytes, status, STATUS_BYTES) {
                return Err(Error::OutputAliasesInput);
            }
            bindings.bind(role, h, bytes)?;
            Ok(h)
        };
        let mixed = carved(
            Role::MixedH,
            None,
            Some((OriginalPromptSpan::MixedHalf, 5120)),
        )?;
        let high = carved(
            Role::MixedBf,
            None,
            Some((OriginalPromptSpan::MixedHigh, 5120)),
        )?;
        let lower = if self.profile == crate::GrNativeProfile::HighAndLow {
            Some(carved(
                Role::MixedBfLo,
                None,
                Some((OriginalPromptSpan::MixedLow, 5120)),
            )?)
        } else {
            None
        };
        let qkv = carved(Role::Qkv, Some(("qkv", C * 4)), None)?;
        let z = carved(Role::Z, Some(("z", ZV * 4)), None)?;
        let ab = carved(Role::Ab, Some(("ab", HV * 8)), None)?;
        let gate = carved(Role::Gate, Some(("gate", HV * 4)), None)?;
        let beta = carved(Role::Beta, Some(("beta", HV * 4)), None)?;
        let h = carved(Role::H, Some(("hbuf", C * 4)), None)?;
        let y = carved(Role::Y, Some(("y", ZV * 4)), None)?;
        let yh = carved(Role::Y16, Some(("y_h", ZV * 2)), None)?;
        let bo = carved(Role::Bo, None, Some((OriginalPromptSpan::Block, N * 4)))?;
        drop(carved);
        // Every owner/alias/shape admission above precedes the first write.
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(48)
            .map_err(|_| Error::HostAllocation)?;
        let funcs = batch.functions.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut push = |kernel: Kernel,
                        geometry: ([u32; 3], [u32; 3]),
                        args: &[ffi::KernelArg]|
         -> Result<()> {
            commands.push(DeviceCommand::Kernel {
                function: funcs.get(kernel),
                grid: geometry.0,
                block: geometry.1,
                args: ffi::GdnPrefillArguments::new(args)?,
            });
            Ok(())
        };
        push(
            Kernel::Zero,
            linear(SLOTS)?,
            &[
                ffi::KernelArg::Pointer(status),
                ffi::KernelArg::U32(SLOTS as u32),
            ],
        )?;
        drop(push);
        let add_kernel = |commands: &mut Vec<DeviceCommand>,
                          kernel: Kernel,
                          geometry: ([u32; 3], [u32; 3]),
                          args: &[ffi::KernelArg]|
         -> Result<()> {
            commands.push(DeviceCommand::Kernel {
                function: funcs.get(kernel),
                grid: geometry.0,
                block: geometry.1,
                args: ffi::GdnPrefillArguments::new(args)?,
            });
            Ok(())
        };
        let scan = |commands: &mut Vec<DeviceCommand>,
                    stage: GdnBatchStage,
                    data: ffi::BufferHandle|
         -> Result<()> {
            let word = status.checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
            add_kernel(
                commands,
                if stage.is_half() {
                    Kernel::FiniteF16
                } else {
                    Kernel::FiniteF32
                },
                linear(stage.elements(t))?,
                &[
                    ffi::KernelArg::Pointer(data),
                    ffi::KernelArg::Pointer(word),
                    ffi::KernelArg::U32(stage.elements(t) as u32),
                ],
            )
        };
        let fast_dequant = crate::prefill_stage::fast_dequant();
        let native = |commands: &mut Vec<DeviceCommand>,
                      format: GdnNativeFormat,
                      input,
                      weight,
                      output,
                      n: usize,
                      k: usize|
         -> Result<()> {
            if fast_dequant {
                let total = n * k;
                commands.push(DeviceCommand::Stage {
                    index: crate::prefill_stage::DEQUANT_FIRST
                        + match format {
                            GdnNativeFormat::Q8_0 => 0,
                            GdnNativeFormat::Q4K => 1,
                            GdnNativeFormat::Q5K => 2,
                            GdnNativeFormat::Q6K => 3,
                            GdnNativeFormat::Iq4Nl => 4,
                            GdnNativeFormat::Iq4Xs => 5,
                        },
                    grid: u32::try_from(total.div_ceil(256)).map_err(|_| Error::InvalidQwenShape)?,
                    block: 256,
                    args: KernelArguments::new(vec![
                        A::Address(weight),
                        A::I64((k / format.block().0 * format.block().1) as i64),
                        A::I64(total as i64),
                        A::I64((k / 32) as i64),
                        A::Address(scratch),
                    ]),
                });
            } else {
                add_kernel(
                    commands,
                    format.kernel(),
                    linear(n * (k / 32))?,
                    &[
                        ffi::KernelArg::Pointer(weight),
                        ffi::KernelArg::I64((k / format.block().0 * format.block().1) as i64),
                        ffi::KernelArg::I64(0),
                        ffi::KernelArg::I64(n as i64),
                        ffi::KernelArg::I64((k / 32) as i64),
                        ffi::KernelArg::Pointer(scratch),
                    ],
                )?;
            }
            commands.push(DeviceCommand::Gemm {
                bf16: false,
                x: input,
                w: scratch,
                y: output,
                n: n as i32,
                k: k as i32,
                ldy: n as i32,
                offset: 0,
                beta: 0.,
            });
            Ok(())
        };
        scan(&mut commands, GdnBatchStage::MixedH, mixed)?;
        // t > 64 with fused guards: the guards of qkv, the convolution output, the normalised q/k, z, the readout, y and its
        // FP16 image ride on the kernels that read or write those tensors (same status words)
        let fused = crate::prefill_stage::fused_scans() && t > 64;
        let word = |stage: GdnBatchStage| status.checked_subspan(STATUS_BYTES, stage.slot() * 4, 4);
        native(&mut commands, weights.formats[0], mixed, w[0], qkv, C, N)?;
        if !fused {
            scan(&mut commands, GdnBatchStage::Qkv, qkv)?;
        }
        native(&mut commands, weights.formats[1], mixed, w[1], z, ZV, N)?;
        if !fused {
            scan(&mut commands, GdnBatchStage::Z, z)?;
        }
        for (i, offset) in [(3, 0), (4, HV)] {
            commands.push(DeviceCommand::Gemm {
                bf16: true,
                x: high,
                w: w[i],
                y: ab,
                n: HV as i32,
                k: N as i32,
                ldy: 96,
                offset,
                beta: 0.,
            });
            if let Some(lo) = lower {
                commands.push(DeviceCommand::Gemm {
                    bf16: true,
                    x: lo,
                    w: w[i],
                    y: ab,
                    n: HV as i32,
                    k: N as i32,
                    ldy: 96,
                    offset,
                    beta: 1.,
                })
            }
        }
        scan(&mut commands, GdnBatchStage::Ab, ab)?;
        add_kernel(
            &mut commands,
            Kernel::Gates,
            linear(t * HV)?,
            &[
                ffi::KernelArg::Pointer(ab),
                ffi::KernelArg::Pointer(a[1]),
                ffi::KernelArg::Pointer(a[2]),
                ffi::KernelArg::Pointer(gate),
                ffi::KernelArg::Pointer(beta),
                ffi::KernelArg::I64(t as i64),
            ],
        )?;
        scan(&mut commands, GdnBatchStage::Gate, gate)?;
        scan(&mut commands, GdnBatchStage::Beta, beta)?;
        if t <= 64 {
            add_kernel(
                &mut commands,
                Kernel::Conv,
                ([80, 1, 1], [128, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(hin),
                    ffi::KernelArg::Pointer(hout),
                    ffi::KernelArg::Pointer(qkv),
                    ffi::KernelArg::Pointer(a[0]),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?
        } else {
            if fused {
                commands.push(DeviceCommand::Stage {
                    index: crate::prefill_stage::GDN_CONV_TILED,
                    grid: 40 * t.div_ceil(64) as u32,
                    block: 256,
                    args: KernelArguments::new(vec![
                        A::Address(hin),
                        A::Address(qkv),
                        A::Address(a[0]),
                        A::Address(h),
                        A::I64(t as i64),
                        A::Address(word(GdnBatchStage::Qkv)?),
                        A::Address(word(GdnBatchStage::ConvH)?),
                    ]),
                });
            } else {
                add_kernel(
                    &mut commands,
                    Kernel::ConvTiled,
                    ([80, t.div_ceil(64) as u32, 1], [128, 1, 1]),
                    &[
                        ffi::KernelArg::Pointer(hin),
                        ffi::KernelArg::Pointer(qkv),
                        ffi::KernelArg::Pointer(a[0]),
                        ffi::KernelArg::Pointer(h),
                        ffi::KernelArg::I64(t as i64),
                    ],
                )?;
            }
            add_kernel(
                &mut commands,
                Kernel::ConvHist,
                ([80, 1, 1], [128, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(hout),
                    ffi::KernelArg::Pointer(hin),
                    ffi::KernelArg::Pointer(qkv),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
        }
        if !fused {
            scan(&mut commands, GdnBatchStage::ConvH, h)?;
        }
        scan(&mut commands, GdnBatchStage::NextHistory, hout)?;
        if fused {
            commands.push(DeviceCommand::Stage {
                index: crate::prefill_stage::GDN_L2,
                grid: (32 * t).div_ceil(2) as u32,
                block: 256,
                args: KernelArguments::new(vec![
                    A::Address(h),
                    A::F32(GDN_BATCH_EPSILON),
                    A::I64(t as i64),
                    A::Address(word(GdnBatchStage::Qk)?),
                ]),
            });
        } else {
            add_kernel(
                &mut commands,
                Kernel::L2,
                ([32, t as u32, 1], [128, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::F32(GDN_BATCH_EPSILON),
                ],
            )?;
            scan(&mut commands, GdnBatchStage::Qk, h)?;
        }
        let witness =
            status.checked_subspan(STATUS_BYTES, GdnBatchStage::StateSteps.slot() * 4, 4)?;
        if crate::prefill_stage::fast_rec() || crate::prefill_stage::gdn_kh_usable(self.context) {
            let kh = !crate::prefill_stage::fast_rec();
            commands.push(DeviceCommand::Stage {
                index: if kh { crate::prefill_stage::GDN_REC_KH } else { crate::prefill_stage::GDN_REC },
                grid: if kh { 64 } else { 192 },
                block: 128,
                args: KernelArguments::new(vec![
                    A::Address(sin),
                    A::Address(sout),
                    A::Address(h),
                    A::Address(gate),
                    A::Address(beta),
                    A::Address(y),
                    A::I64(t as i64),
                    A::Address(witness),
                ]),
            });
        } else {
            add_kernel(
                &mut commands,
                Kernel::RecColsPipe,
                ([192, 1, 1], [32, 4, 1]),
                &[
                    ffi::KernelArg::Pointer(sin),
                    ffi::KernelArg::Pointer(sout),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(gate),
                    ffi::KernelArg::Pointer(beta),
                    ffi::KernelArg::Pointer(y),
                    ffi::KernelArg::I64(t as i64),
                    ffi::KernelArg::Pointer(witness),
                ],
            )?;
        }
        scan(&mut commands, GdnBatchStage::NextState, sout)?;
        if fused {
            commands.push(DeviceCommand::Stage {
                index: if crate::prefill_stage::gdn_nostore() { crate::prefill_stage::GDN_OUT_NORM_Y16 } else { crate::prefill_stage::GDN_OUT_NORM },
                grid: (48 * t).div_ceil(2) as u32,
                block: 256,
                args: KernelArguments::new(vec![
                    A::Address(z),
                    A::Address(a[3]),
                    A::F32(GDN_BATCH_EPSILON),
                    A::Address(y),
                    A::Address(yh),
                    A::I64(t as i64),
                    A::Address(word(GdnBatchStage::Z)?),
                    A::Address(word(GdnBatchStage::Readout)?),
                    A::Address(word(GdnBatchStage::Y)?),
                    A::Address(word(GdnBatchStage::Y16)?),
                ]),
            });
        } else {
            scan(&mut commands, GdnBatchStage::Readout, y)?;
            add_kernel(
                &mut commands,
                Kernel::OutNorm,
                ([t as u32, 48, 1], [128, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(z),
                    ffi::KernelArg::Pointer(a[3]),
                    ffi::KernelArg::F32(GDN_BATCH_EPSILON),
                    ffi::KernelArg::Pointer(y),
                    ffi::KernelArg::Pointer(yh),
                ],
            )?;
            scan(&mut commands, GdnBatchStage::Y, y)?;
            scan(&mut commands, GdnBatchStage::Y16, yh)?;
        }
        native(&mut commands, weights.formats[2], yh, w[2], bo, N, ZV)?;
        scan(&mut commands, GdnBatchStage::Bo, bo)?;
        let mut history_bytes = staging(HISTORY)?;
        for (x, b) in history.iter().zip(history_bytes.as_chunks_mut::<4>().0) {
            b.copy_from_slice(&x.to_le_bytes())
        }
        let mut flags = staging(STATUS_BYTES)?;
        let mut final_history = staging(HISTORY)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(HISTORY_WORDS)
            .map_err(|_| Error::HostAllocation)?;
        let context = self.context;
        let blas = workspace.blas()?;
        let guard = match context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.failed = true;
                context.poison();
                context.retain_driver();
                return Err(e);
            }
        };
        if self.stage.is_none() {
            match KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES) {
                Ok(m) => self.stage = Some(m),
                Err(e) => {
                    let pop = guard.finish();
                    self.failed = true;
                    return combine(Err(e), pop).map(|()| unreachable!("stage module"));
                }
            }
        }
        let timed = crate::command_profile::enabled();
        let started = std::time::Instant::now();
        let mut operation = context
            .driver
            .api
            .copy_from(hin, &history_bytes)
            .and_then(|()| context.driver.api.synchronize());
        if timed {
            crate::command_profile::add("gdn", 0, "history upload", started.elapsed());
        }
        for (index, cmd) in commands.iter_mut().enumerate() {
            if operation.is_err() {
                break;
            }
            let started = std::time::Instant::now();
            let label = match cmd { DeviceCommand::Kernel { .. } => "kernel", DeviceCommand::Gemm { .. } => "gemm", DeviceCommand::Stage { .. } => "stage" };
            operation = match cmd {
                DeviceCommand::Kernel {
                    function,
                    grid,
                    block,
                    args,
                } => context.driver.api.launch_gdn_native(
                    *function,
                    GdnStream::from_raw(blas.stream()),
                    *grid,
                    *block,
                    args,
                ),
                DeviceCommand::Gemm {
                    bf16,
                    x,
                    w,
                    y,
                    n,
                    k,
                    ldy,
                    offset,
                    beta,
                } => blas.gemm_gdn(*bf16, *x, *w, *y, t as i32, *n, *k, *ldy, *offset, beta),
                DeviceCommand::Stage {
                    index,
                    grid,
                    block,
                    args,
                } => match self.stage.as_ref() {
                    Some(module) => module.launch(*index, *grid, *block, blas.stream(), args),
                    None => Err(Error::ContextPoisoned),
                },
            };
            if timed && operation.is_ok() {
                operation = blas.synchronize();
                crate::command_profile::add("gdn", index + 1, label, started.elapsed());
            }
        }
        let started = std::time::Instant::now();
        let sync = blas.synchronize();
        if operation.is_ok() && sync.is_ok() {
            operation = context
                .driver
                .api
                .copy_to(status, &mut flags)
                .and_then(|()| context.driver.api.copy_to(hout, &mut final_history))
        }
        let all = context.driver.api.synchronize();
        if timed {
            crate::command_profile::add("gdn", 999, "drain+readback", started.elapsed());
        }
        let pop = guard.finish();
        let result = combine(combine(combine(operation, sync), all), pop);
        if result.is_err() {
            // A failed drain has no trustworthy completion boundary. Retain the
            // command and host buffers before returning, so none can be freed
            // while driver work may still reference them.
            self.failed = true;
            context.poison();
            context.retain_driver();
            std::mem::forget((commands, history_bytes, flags, final_history));
            workspace.mark_failed();
            return result.map(|()| unreachable!("failed GDN drain"));
        }
        let refusal = match decode_statuses(&flags, SLOTS) {
            Ok(r) => r,
            Err(e) => {
                self.failed = true;
                context.poison();
                context.retain_driver();
                return Err(e);
            }
        };
        if let Some(stage) = refusal {
            return Err(Error::NonFiniteMmqOutput(match stage {
                GdnBatchStage::Bo => "GDN block",
                _ => "GDN prompt stage",
            }));
        }
        values.extend(
            final_history
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x)),
        );
        if values.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("GDN final history"));
        }
        Ok((read.from_completed_block(), values.into_boxed_slice()))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for b in self
            .history
            .iter_mut()
            .filter_map(Option::take)
            .chain(self.scratch.take())
        {
            let r = if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            };
            result = combine(result, r);
        }
        if let Some(m) = self.stage.take() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(m.close(), g.finish()),
                    Err(e) => {
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            result = combine(result, r);
        }
        if let Some(b) = self.batch.take() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.close()
            };
            result = combine(result, r);
        }
        if result.is_err() {
            self.context.poison();
            self.context.retain_driver()
        }
        result
    }
}
impl Drop for OriginalGdnPromptDevice<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[cfg(test)]
#[path = "prefill_stage_gdn_gpu.rs"]
mod stage_gpu_tests;
