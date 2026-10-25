//! Closed single-token (T1) fused GDN program of the Original Strata engine (STRA-169).
//!
//! Original default (`no_fused_gdn = false`, program/generate.cpp, core/layer.cpp 250/291/313/325) replaces the
//! decomposed conv / L2 / alpha-beta / gate / step / out-norm launches by
//!   `fused_gdn_conv_l2` (4-tap causal conv + SiLU + both L2 norms, history updated in place),
//!   `fused_gdn_ab`     (BF16 alpha/beta GEMV + softplus/sigmoid epilogues),
//!   `fused_gdn_step_norm` (state update, readout, per-head RMS norm, ssm_norm weight, sigmoid(z) gate; state in place).
//! The kernels are the verbatim text of `engine/strata/src/kernels/cuda/fused_gdn.cu` (see
//! `offline_gdn_fused_t1_kernel.cu`). The pinned decode/T1 asset of `offline_gdn_kernel.cu` (decomposed
//! `native_gdn = true / fused_gdn = false`) is NOT touched and keeps serving the decomposed path and MTP
//! verification.
//!
//! The Original updates `history` and `state` in place; here the prior stays immutable (the caller seeds a separate
//! candidate owner with the prior bytes: an upload of the canonical host prior, or the bit-exact device copy of the
//! resident mirror performed inside this program) and the candidate is updated in place.
//!
//! Safety shape (same as `moe_prefill_batch.rs` / `gdn_native_batch.rs`): caller-owned exact buffers with
//! pairwise-disjoint roles, one complete finite scan per stage into one status word (earliest stage wins), ONE drain on
//! the context's default stream with a context synchronization before the first launch and before any D2H,
//! completion uncertainty poisons the context and leaks the owners. The candidate state/history reach the host only
//! after a clean complete drain.
use super::gdn_native_batch::GdnStream;
use super::*;

const C: usize = 10_240;
const HV: usize = 48;
const S: usize = 128;
const VALUES: usize = HV * S; // 6144
const HISTORY_WORDS: usize = C * 3;
const STATE_WORDS: usize = S * HV * S; // 786_432
const N_EMBD: usize = 2560;
const SLOTS: usize = 10;
const RESERVE: usize = 128 * 1024 * 1024;
const STATUS_BYTES: usize = SLOTS * 4;
const F32: usize = 4;
const F16: usize = 2;

/// Bytes of the candidate / resident recurrent state.
pub const GDN_FUSED_T1_STATE_BYTES: usize = STATE_WORDS * F32;
/// Persistent device bytes of the owner (its status words).
pub const GDN_FUSED_T1_PERSISTENT_BYTES: usize = STATUS_BYTES;

// ------------------------------------------------------------------ asset
// A privately pinned, candidate-only PTX image produced offline by the toolchain owner from
// `offline_gdn_fused_t1_kernel.cu`:  nvcc -ptx -O3 -arch=sm_120 offline_gdn_fused_t1_kernel.cu -o offline_gdn_fused_t1.ptx
// It does not join the production `Operation` table. Until the pins below are filled in, `fused_asset()` refuses
// (fail closed); no digest is invented here.

// TODO-ROOT: exact byte length (without the trailing NUL) of offline_gdn_fused_t1.ptx.
const FUSED_PTX_LEN: usize = 51663;
// TODO-ROOT: sha256 of offline_gdn_fused_t1.ptx (without the trailing NUL).
const FUSED_PTX_SHA256: [u8; 32] = [
    123, 208, 9, 9, 39, 60, 65, 6, 85, 195, 225, 120, 30, 88, 210, 26, 225, 84, 24, 31, 189, 116,
    198, 178, 17, 85, 116, 140, 151, 3, 93, 211,
];

fn pinned(ptx: &'static [u8], len: usize, digest: [u8; 32]) -> Result<&'static [u8]> {
    if ptx.last() != Some(&0)
        || !ptx[..ptx.len() - 1].is_ascii()
        || ptx[..ptx.len() - 1].contains(&0)
    {
        return Err(Error::InvalidDriverValue("GDN fused T1 artifact encoding"));
    }
    let body = &ptx[..ptx.len() - 1];
    if len == 0 || digest == [0; 32] {
        return Err(Error::InvalidDriverValue(
            "GDN fused T1 artifact pin is unset (TODO-ROOT)",
        ));
    }
    if body.len() != len || crate::qwen_ffi::sha256(body) != digest {
        return Err(Error::InvalidDriverValue("GDN fused T1 artifact digest"));
    }
    Ok(ptx)
}
pub(crate) fn fused_asset() -> Result<&'static [u8]> {
    pinned(
        concat!(include_str!("offline_gdn_fused_t1.ptx"), "\0").as_bytes(),
        FUSED_PTX_LEN,
        FUSED_PTX_SHA256,
    )
}

// ------------------------------------------------------------------ kernel table
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FusedKernel {
    Zero,
    FiniteF32,
    CopyF32,
    ConvL2,
    Ab,
    StepNorm,
    ReplayState,
}
const FUSED_KERNELS: [FusedKernel; 7] = [
    FusedKernel::Zero,
    FusedKernel::FiniteF32,
    FusedKernel::CopyF32,
    FusedKernel::ConvL2,
    FusedKernel::Ab,
    FusedKernel::StepNorm,
    FusedKernel::ReplayState,
];
impl FusedKernel {
    pub(crate) fn entry(self) -> &'static std::ffi::CStr {
        match self {
            Self::Zero => c"leleka_gdn_fused_zero",
            Self::FiniteF32 => c"leleka_gdn_fused_finite_f32",
            Self::CopyF32 => c"leleka_gdn_fused_copy_f32",
            Self::ConvL2 => c"leleka_gdn_fused_conv_l2",
            Self::Ab => c"leleka_gdn_fused_ab",
            Self::StepNorm => c"leleka_gdn_fused_step_norm",
            Self::ReplayState => c"leleka_gdn_fused_verify_replay_state",
        }
    }
    const fn index(self) -> usize {
        self as usize
    }
}
fn linear(n: usize) -> Result<([u32; 3], [u32; 3])> {
    let blocks = u32::try_from(n.div_ceil(256)).map_err(|_| Error::InvalidQwenShape)?;
    Ok(([blocks.max(1), 1, 1], [256, 1, 1]))
}

// ------------------------------------------------------------------ stages
/// Full-buffer finite stages, in the fixed program order. A status slot is the position of the stage, so the
/// earliest set slot is the earliest refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnFusedStage {
    /// The projected QKV `[10240]` (input of the program).
    Qkv,
    /// The projected Z `[6144]` (input of the program).
    Z,
    /// The updated history `[10240][3]`.
    NextHistory,
    /// The conv / SiLU / L2 output `[10240]` (q | k | v).
    H,
    /// Original completed raw alpha accumulators, classified before their epilogue.
    RawAlpha,
    /// Original completed raw beta accumulators, classified before sigmoid can mask infinity.
    RawBeta,
    /// `softplus(alpha + dt) * ssm_a`, `[48]`.
    Gate,
    /// `sigmoid(beta)`, `[48]`.
    Beta,
    /// The normalized, gated readout `[6144]`.
    Y,
    /// The updated recurrent state `[128][48][128]`.
    State,
}
const STAGES: [GdnFusedStage; SLOTS] = [
    GdnFusedStage::Qkv,
    GdnFusedStage::Z,
    GdnFusedStage::NextHistory,
    GdnFusedStage::H,
    GdnFusedStage::RawAlpha,
    GdnFusedStage::RawBeta,
    GdnFusedStage::Gate,
    GdnFusedStage::Beta,
    GdnFusedStage::Y,
    GdnFusedStage::State,
];
impl GdnFusedStage {
    const fn slot(self) -> usize {
        self as usize
    }
    /// Number of scanned f32 words of the whole buffer.
    pub const fn elements(self) -> usize {
        match self {
            Self::Qkv | Self::H => C,
            Self::Z | Self::Y => VALUES,
            Self::NextHistory => HISTORY_WORDS,
            Self::RawAlpha | Self::RawBeta | Self::Gate | Self::Beta => HV,
            Self::State => STATE_WORDS,
        }
    }
    const fn bytes(self) -> usize {
        self.elements() * F32
    }
}

/// Used slots are exactly 0 (finite) or 1 (non-finite); unused slots must be zero. Anything else is a driver
/// witness error, never a numerical refusal.
fn decode_statuses(bytes: &[u8], checks: usize) -> Result<Option<GdnFusedStage>> {
    if bytes.len() != STATUS_BYTES || checks > SLOTS {
        return Err(Error::InvalidQwenShape);
    }
    for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = u32::from_le_bytes(*word);
        if value & !1 != 0 || (i >= checks && value != 0) {
            return Err(Error::InvalidDriverValue("GDN fused T1 numeric witness"));
        }
    }
    // Z may be projected early, but numeric arbitration follows the actual Original source-stage order.
    let priority = [
        GdnFusedStage::Qkv,
        GdnFusedStage::NextHistory,
        GdnFusedStage::H,
        GdnFusedStage::RawAlpha,
        GdnFusedStage::RawBeta,
        GdnFusedStage::Gate,
        GdnFusedStage::Beta,
        GdnFusedStage::Z,
        GdnFusedStage::Y,
        GdnFusedStage::State,
    ];
    Ok(priority.into_iter().find(|stage| {
        u32::from_le_bytes(
            bytes[stage.slot() * 4..stage.slot() * 4 + 4]
                .try_into()
                .expect("admitted status extent"),
        ) != 0
    }))
}

/// The fixed program order. `ready` admits exactly the next step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Inputs,
    Seed,
    Conv,
    Ab,
    Norm,
    Fetch,
    Done,
}
impl Step {
    const fn next(self) -> Self {
        match self {
            Self::Inputs => Self::Seed,
            Self::Seed => Self::Conv,
            Self::Conv => Self::Ab,
            Self::Ab => Self::Norm,
            Self::Norm => Self::Fetch,
            Self::Fetch | Self::Done => Self::Done,
        }
    }
}

// ------------------------------------------------------------------ bindings
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Qkv,
    Z,
    Resident,
    NextState,
    NextHistory,
    ConvW,
    H,
    Mixed,
    WAlpha,
    WBeta,
    Dt,
    A,
    Gate,
    Beta,
    Gamma,
    Y,
}
const ROLES: usize = Role::Y as usize + 1;
#[derive(Clone, Copy)]
struct Bindings {
    slots: [Option<(ffi::BufferHandle, usize)>; ROLES],
}
impl Bindings {
    fn new() -> Self {
        Self {
            slots: [None; ROLES],
        }
    }
    fn bind(&mut self, role: Role, handle: ffi::BufferHandle, bytes: usize) -> Result<()> {
        if let Some((bound, size)) = self.slots[role as usize] {
            return if bound == handle && size == bytes {
                Ok(())
            } else {
                Err(Error::InvalidQwenShape)
            };
        }
        for (other, size) in self.slots.iter().flatten() {
            if handle.overlaps(bytes, *other, *size) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.slots[role as usize] = Some((handle, bytes));
        Ok(())
    }
    fn get(&self, role: Role) -> Result<(ffi::BufferHandle, usize)> {
        self.slots[role as usize].ok_or(Error::InvalidQwenShape)
    }
}

// ------------------------------------------------------------------ owner
/// Persistent owner of the status allocation, the pinned module and every kernel handle. Create and charge it
/// with the other batched owners, before lazy cache growth.
pub struct GdnFusedT1<'ctx> {
    context: &'ctx Context<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; FUSED_KERNELS.len()]>,
    failed: bool,
}

impl Context<'_> {
    pub fn gdn_fused_t1(&self) -> Result<GdnFusedT1<'_>> {
        GdnFusedT1::new(self)
    }
}

impl<'ctx> GdnFusedT1<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let required = STATUS_BYTES + RESERVE;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            status: None,
            module: None,
            functions: None,
            failed: false,
        };
        let result = (|| {
            owner.status = Some(context.allocate(STATUS_BYTES)?);
            let guard = context.enter().inspect_err(|_| {
                owner.failed = true;
                context.poisoned.set(true);
            })?;
            let load = (|| {
                let api = &context.driver.api;
                let module = api.load_gdn_fused_t1_module()?;
                owner.module = Some(module);
                let mut all = [None; FUSED_KERNELS.len()];
                for kernel in FUSED_KERNELS {
                    all[kernel.index()] = Some(api.gdn_fused_t1_function(module, kernel)?);
                }
                Ok(all.map(|f| f.expect("every fused GDN T1 kernel resolved")))
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            owner.functions = Some(combine(load, pop)?);
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(error) = result {
            return combine(Err(error), owner.close_inner());
        }
        Ok(owner)
    }
    fn status_handle(&self) -> Result<ffi::BufferHandle> {
        if self.is_failed() || self.functions.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let buffer = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != STATUS_BYTES {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(STATUS_BYTES, 4)?;
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handle)
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::ContextMismatch);
        }
        self.status_handle().map(|_| ())
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    /// Actual private status allocation only; every window buffer is caller owned.
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, |status| status.bytes)
    }
    /// Owned staging only. The whole program runs on the context's default stream; the borrow lasts through the
    /// final drain.
    pub fn begin<'lease>(&'lease mut self) -> Result<GdnFusedPrefix<'lease, 'ctx>> {
        let status = self.status_handle()?;
        let mut held = Vec::new();
        held.try_reserve_exact(24)
            .map_err(|_| Error::HostAllocation)?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(24)
            .map_err(|_| Error::HostAllocation)?;
        let (grid, block) = linear(SLOTS)?;
        commands.push(Command {
            function: self.functions.as_ref().ok_or(Error::ContextPoisoned)?
                [FusedKernel::Zero.index()],
            grid,
            block,
            args: ffi::GdnPrefillArguments::new(&[
                ffi::KernelArg::Pointer(status),
                ffi::KernelArg::U32(SLOTS as u32),
            ])?,
        });
        Ok(GdnFusedPrefix {
            batch: self,
            held,
            commands,
            step: Step::Inputs,
            checks: 0,
            refusal: None,
            bindings: Bindings::new(),
            fetch: None,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}

// ------------------------------------------------------------------ commands
struct Command {
    function: ffi::FunctionHandle,
    grid: [u32; 3],
    block: [u32; 3],
    args: ffi::GdnPrefillArguments,
}

// ------------------------------------------------------------------ prefix
/// Fixed ordered prefix. No command is launched by construction or appending; the whole prefix runs at `finish`.
pub struct GdnFusedPrefix<'lease, 'ctx> {
    batch: &'lease mut GdnFusedT1<'ctx>,
    held: Vec<&'lease DeviceBuffer<'lease>>,
    commands: Vec<Command>,
    step: Step,
    checks: usize,
    refusal: Option<Error>,
    bindings: Bindings,
    fetch: Option<(ffi::BufferHandle, ffi::BufferHandle)>,
}

/// Completed drain. A numerical refusal withholds the candidate state and history.
pub struct GdnFusedCompletion {
    refusal: Option<GdnFusedStage>,
    fetched: Option<(Box<[f32]>, Box<[f32]>)>,
}
impl GdnFusedCompletion {
    /// Earliest non-finite stage, in program order, if any.
    pub fn numerical_refusal(&self) -> Option<GdnFusedStage> {
        self.refusal
    }
    /// The candidate `(state [128][48][128], history [10240][3])`, both fully scanned on device.
    pub fn into_fetched(self) -> std::result::Result<(Box<[f32]>, Box<[f32]>), GdnFusedStage> {
        match (self.refusal, self.fetched) {
            (Some(stage), _) => Err(stage),
            (None, Some(values)) => Ok(values),
            (None, None) => Err(GdnFusedStage::State),
        }
    }
}

impl<'lease, 'ctx> GdnFusedPrefix<'lease, 'ctx> {
    fn ready(&self, step: Step) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.step != step {
            return Err(Error::InvalidQwenShape);
        }
        self.batch.status_handle()?;
        Ok(())
    }
    fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    /// Admit one caller buffer under `role` with an exact size.
    fn bind(
        &mut self,
        role: Role,
        buffer: &'lease DeviceBuffer<'lease>,
        bytes: usize,
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.batch.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if bytes == 0 || buffer.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(buffer.bytes, 4)?;
        let status = self.batch.status_handle()?;
        if handle.overlaps(buffer.bytes, status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        self.bindings.bind(role, handle, buffer.bytes)?;
        if !self.held.iter().any(|held| std::ptr::eq(*held, buffer)) {
            self.held.push(buffer);
        }
        Ok(handle)
    }
    fn push(
        &mut self,
        kernel: FusedKernel,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        let function = self
            .batch
            .functions
            .as_ref()
            .ok_or(Error::ContextPoisoned)?[kernel.index()];
        self.commands.push(Command {
            function,
            grid: geometry.0,
            block: geometry.1,
            args: ffi::GdnPrefillArguments::new(args)?,
        });
        Ok(())
    }
    fn status_word(&self, stage: GdnFusedStage) -> Result<ffi::BufferHandle> {
        self.batch
            .status_handle()?
            .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)
    }
    /// Complete finite scan of the whole buffer bound to `role`, into the stage's own status word. Stages are
    /// scanned strictly in program order.
    fn scan(&mut self, stage: GdnFusedStage, role: Role) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let (handle, bytes) = self.bindings.get(role)?;
        if bytes != stage.bytes() {
            return Err(Error::InvalidQwenShape);
        }
        let elements = stage.elements();
        let status = self.status_word(stage)?;
        self.push(
            FusedKernel::FiniteF32,
            linear(elements)?,
            &[
                ffi::KernelArg::Pointer(handle),
                ffi::KernelArg::Pointer(status),
                ffi::KernelArg::U32(u32::try_from(elements).map_err(|_| Error::InvalidQwenShape)?),
            ],
        )?;
        self.checks = stage.slot() + 1;
        Ok(())
    }
    fn handle(&self, role: Role) -> Result<ffi::BufferHandle> {
        Ok(self.bindings.get(role)?.0)
    }

    /// Admit the program inputs and scan them first: the projected QKV `[10240]` and Z `[6144]` (device-resident,
    /// not yet finite-checked by their producer).
    pub fn scan_inputs(
        &mut self,
        qkv: &'lease DeviceBuffer<'lease>,
        z: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Inputs)?;
            self.bind(Role::Qkv, qkv, GdnFusedStage::Qkv.bytes())?;
            self.bind(Role::Z, z, GdnFusedStage::Z.bytes())?;
            self.scan(GdnFusedStage::Qkv, Role::Qkv)?;
            self.scan(GdnFusedStage::Z, Role::Z)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Seed the in-place candidate state. `Some(resident)`: the bit-exact device copy of the resident mirror (a
    /// key hit). `None`: the caller has already uploaded the canonical host prior into `next_state` (a miss).
    pub fn seed_state(
        &mut self,
        resident: Option<&'lease DeviceBuffer<'lease>>,
        next_state: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Seed)?;
            let next = self.bind(Role::NextState, next_state, GDN_FUSED_T1_STATE_BYTES)?;
            if let Some(resident) = resident {
                let source = self.bind(Role::Resident, resident, GDN_FUSED_T1_STATE_BYTES)?;
                self.push(
                    FusedKernel::CopyF32,
                    linear(STATE_WORDS)?,
                    &[
                        ffi::KernelArg::Pointer(source),
                        ffi::KernelArg::Pointer(next),
                        ffi::KernelArg::U32(
                            u32::try_from(STATE_WORDS).map_err(|_| Error::InvalidQwenShape)?,
                        ),
                    ],
                )?;
            }
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `fused_gdn_conv_l2`: `next_history` holds the canonical prior history (uploaded by the caller) and is updated in
    /// place; `h` receives conv + SiLU + the L2 norms of the first 32 heads. Scans `next_history` then `h`.
    pub fn conv_l2(
        &mut self,
        next_history: &'lease DeviceBuffer<'lease>,
        conv_weights: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
        epsilon: f32,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Conv)?;
            let qkv = self.handle(Role::Qkv)?;
            let hist = self.bind(
                Role::NextHistory,
                next_history,
                GdnFusedStage::NextHistory.bytes(),
            )?;
            let w = self.bind(Role::ConvW, conv_weights, 4 * C * F32)?;
            let h_handle = self.bind(Role::H, h, GdnFusedStage::H.bytes())?;
            self.push(
                FusedKernel::ConvL2,
                ([(C / S) as u32, 1, 1], [S as u32, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(hist),
                    ffi::KernelArg::Pointer(qkv),
                    ffi::KernelArg::Pointer(w),
                    ffi::KernelArg::Pointer(h_handle),
                    ffi::KernelArg::F32(epsilon),
                ],
            )?;
            self.scan(GdnFusedStage::NextHistory, Role::NextHistory)?;
            self.scan(GdnFusedStage::H, Role::H)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `fused_gdn_ab`: gate = softplus(alpha . x + dt) * ssm_a, beta = sigmoid(beta . x). `w_alpha` / `w_beta` are
    /// the exact BF16 `[48][2560]` matrices, `mixed` the exact f32 `[2560]` activation.
    #[allow(clippy::too_many_arguments)] // The Original call has the same operand list.
    pub fn ab(
        &mut self,
        mixed: &'lease DeviceBuffer<'lease>,
        w_alpha: &'lease DeviceBuffer<'lease>,
        w_beta: &'lease DeviceBuffer<'lease>,
        dt: &'lease DeviceBuffer<'lease>,
        ssm_a: &'lease DeviceBuffer<'lease>,
        gate: &'lease DeviceBuffer<'lease>,
        beta: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Ab)?;
            let x = self.bind(Role::Mixed, mixed, N_EMBD * F32)?;
            let wa = self.bind(Role::WAlpha, w_alpha, HV * N_EMBD * F16)?;
            let wb = self.bind(Role::WBeta, w_beta, HV * N_EMBD * F16)?;
            let dt_h = self.bind(Role::Dt, dt, HV * F32)?;
            let a_h = self.bind(Role::A, ssm_a, HV * F32)?;
            let gate_h = self.bind(Role::Gate, gate, GdnFusedStage::Gate.bytes())?;
            let beta_h = self.bind(Role::Beta, beta, GdnFusedStage::Beta.bytes())?;
            if self.checks != GdnFusedStage::RawAlpha.slot() {
                return Err(Error::InvalidQwenShape);
            }
            // Two adjacent private words receive only integer classifications of the original raw accumulators.
            let raw_status = self.batch.status_handle()?.checked_subspan(
                STATUS_BYTES,
                GdnFusedStage::RawAlpha.slot() * F32,
                2 * F32,
            )?;
            self.push(
                FusedKernel::Ab,
                ([((2 * HV + 7) / 8) as u32, 1, 1], [256, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(x),
                    ffi::KernelArg::Pointer(wa),
                    ffi::KernelArg::Pointer(wb),
                    ffi::KernelArg::Pointer(dt_h),
                    ffi::KernelArg::Pointer(a_h),
                    ffi::KernelArg::Pointer(gate_h),
                    ffi::KernelArg::Pointer(beta_h),
                    ffi::KernelArg::Pointer(raw_status),
                ],
            )?;
            self.checks = GdnFusedStage::RawBeta.slot() + 1;
            self.scan(GdnFusedStage::Gate, Role::Gate)?;
            self.scan(GdnFusedStage::Beta, Role::Beta)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `fused_gdn_step_norm`: the in-place state update, readout and per-head norm / ssm_norm / sigmoid(z) gate.
    /// `gamma` is the f32 `[128]` ssm_norm weight; `y` receives the f32 `[6144]` normalized readout. Scans `y` then
    /// the whole updated state.
    pub fn step_norm(
        &mut self,
        gamma: &'lease DeviceBuffer<'lease>,
        y: &'lease DeviceBuffer<'lease>,
        epsilon: f32,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Norm)?;
            let state = self.handle(Role::NextState)?;
            let h = self.handle(Role::H)?;
            let gate = self.handle(Role::Gate)?;
            let beta = self.handle(Role::Beta)?;
            let z = self.handle(Role::Z)?;
            let gamma_h = self.bind(Role::Gamma, gamma, S * F32)?;
            let y_h = self.bind(Role::Y, y, GdnFusedStage::Y.bytes())?;
            self.push(
                FusedKernel::StepNorm,
                ([HV as u32, 1, 1], [S as u32, 4, 1]),
                &[
                    ffi::KernelArg::Pointer(state),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(gate),
                    ffi::KernelArg::Pointer(beta),
                    ffi::KernelArg::Pointer(z),
                    ffi::KernelArg::Pointer(gamma_h),
                    ffi::KernelArg::F32(epsilon),
                    ffi::KernelArg::Pointer(y_h),
                ],
            )?;
            self.scan(GdnFusedStage::Y, Role::Y)?;
            self.scan(GdnFusedStage::State, Role::NextState)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Ask for the candidate state and history on the host after a clean complete drain.
    pub fn fetch_candidate(&mut self) -> Result<()> {
        let result = (|| {
            self.ready(Step::Fetch)?;
            let state = self.handle(Role::NextState)?;
            let history = self.handle(Role::NextHistory)?;
            self.fetch = Some((state, history));
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats a later admission error; an
    /// admission error with a clean prefix is the returned error. No candidate is returned on numerical refusal.
    pub fn finish(mut self) -> Result<GdnFusedCompletion> {
        let complete = self.step == Step::Done && self.fetch.is_some();
        if !complete && self.refusal.is_none() {
            self.refusal = Some(Error::InvalidQwenShape);
        }
        let drained = self.drain(complete)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(GdnFusedCompletion {
            refusal: drained.refusal,
            fetched: if drained.refusal.is_none() {
                drained.fetched
            } else {
                None
            },
        })
    }

    fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.batch.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let mut fetched_state = staging(if write_fetch {
            GDN_FUSED_T1_STATE_BYTES
        } else {
            0
        })?;
        let mut fetched_history = staging(if write_fetch { HISTORY_WORDS * F32 } else { 0 })?;
        if self.commands.len() > 1 {
            let context = self.batch.context;
            let guard = context.enter().inspect_err(|_| {
                self.batch.failed = true;
                context.poisoned.set(true);
            })?;
            // The caller's inputs may have arrived by synchronous pageable H2D (candidate history/state seeds), which
            // can return after host staging only: one real context synchronization precedes the first launch.
            let stream = GdnStream::default_stream();
            let mut operation = context.driver.api.synchronize();
            if operation.is_ok() {
                for command in &mut self.commands {
                    operation = context.driver.api.launch_gdn_native(
                        command.function,
                        stream,
                        command.grid,
                        command.block,
                        &mut command.args,
                    );
                    if operation.is_err() {
                        break;
                    }
                }
            }
            // Every kernel ran on the default stream; the D2H below is ordered after them by this completion fence.
            let sync = context.driver.api.synchronize();
            if operation.is_ok() && sync.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && sync.is_ok() && write_fetch {
                let (state, history) = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(state, &mut fetched_state);
                if operation.is_ok() {
                    operation = context.driver.api.copy_to(history, &mut fetched_history);
                }
            }
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.batch.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging owner. The borrowed buffers are kept alive
                // by the poisoned context (it refuses to enter, so their frees leak instead of racing the device).
                std::mem::forget((
                    self.commands,
                    self.held,
                    statuses,
                    fetched_state,
                    fetched_history,
                ));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain fused GDN T1 drain"));
            }
            combine(combine(operation, sync), pop)?;
        }
        let refusal = match decode_statuses(&statuses, self.checks) {
            Ok(refusal) => refusal,
            Err(error) => {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                return Err(error);
            }
        };
        let fetched = if write_fetch && refusal.is_none() {
            Some((
                words::<f32>(&fetched_state, f32::from_le_bytes)?,
                words::<f32>(&fetched_history, f32::from_le_bytes)?,
            ))
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            fetched,
        })
    }
}
struct Drained {
    refusal: Option<GdnFusedStage>,
    deferred: Option<Error>,
    fetched: Option<(Box<[f32]>, Box<[f32]>)>,
}
fn words<T>(bytes: &[u8], decode: fn([u8; 4]) -> T) -> Result<Box<[T]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|_| Error::HostAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|word| decode(*word)));
    Ok(values.into_boxed_slice())
}
fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}

impl GdnFusedT1<'_> {
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut result = Ok(());
        if let Some(buffer) = self.status.take() {
            let release = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if release.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, release);
        }
        if let Some(module) = self.module.take() {
            let release = if self.context.is_poisoned() {
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => {
                        let unload = self.context.driver.api.unload(module);
                        let pop = guard.finish();
                        combine(unload, pop)
                    }
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poisoned.set(true);
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
impl Drop for GdnFusedT1<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn stage_slots_follow_program_order_and_sizes_match_roles() {
        for (index, stage) in STAGES.into_iter().enumerate() {
            assert_eq!(stage.slot(), index);
        }
        assert_eq!(GdnFusedStage::Qkv.bytes(), 10_240 * 4);
        assert_eq!(GdnFusedStage::Z.bytes(), 6_144 * 4);
        assert_eq!(GdnFusedStage::NextHistory.bytes(), 30_720 * 4);
        assert_eq!(GdnFusedStage::H.bytes(), 10_240 * 4);
        assert_eq!(GdnFusedStage::Gate.bytes(), 48 * 4);
        assert_eq!(GdnFusedStage::Beta.bytes(), 48 * 4);
        assert_eq!(GdnFusedStage::Y.bytes(), 6_144 * 4);
        assert_eq!(GdnFusedStage::State.bytes(), 128 * 48 * 128 * 4);
        assert_eq!(GDN_FUSED_T1_STATE_BYTES, 3_145_728);
        assert_eq!(GDN_FUSED_T1_PERSISTENT_BYTES, 40);
    }

    #[test]
    fn program_has_one_fixed_order() {
        let mut step = Step::Inputs;
        let mut seen = Vec::new();
        while step != Step::Done {
            seen.push(step);
            step = step.next();
        }
        assert_eq!(
            seen,
            [
                Step::Inputs,
                Step::Seed,
                Step::Conv,
                Step::Ab,
                Step::Norm,
                Step::Fetch
            ]
        );
        assert_eq!(Step::Done.next(), Step::Done);
    }

    #[test]
    fn earliest_status_in_program_order_is_the_refusal() {
        let mut statuses = [0u32; SLOTS];
        assert_eq!(decode_statuses(&bytes(&statuses), SLOTS).unwrap(), None);
        statuses[GdnFusedStage::Gate.slot()] = 1;
        statuses[GdnFusedStage::State.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&statuses), SLOTS).unwrap(),
            Some(GdnFusedStage::Gate)
        );
        statuses[GdnFusedStage::Qkv.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&statuses), SLOTS).unwrap(),
            Some(GdnFusedStage::Qkv)
        );
    }

    #[test]
    fn unused_slots_and_non_boolean_words_are_driver_witness_errors() {
        let mut statuses = [0u32; SLOTS];
        statuses[GdnFusedStage::Y.slot()] = 1;
        // only the first six stages were admitted: a set unused slot is a driver fault, not a refusal.
        assert!(decode_statuses(&bytes(&statuses), 6).is_err());
        statuses = [0; SLOTS];
        statuses[0] = 2;
        assert!(decode_statuses(&bytes(&statuses), SLOTS).is_err());
        assert!(decode_statuses(&bytes(&statuses)[..STATUS_BYTES - 4], SLOTS).is_err());
    }

    #[test]
    fn kernel_table_is_closed_and_geometry_matches_the_original_launches() {
        for (index, kernel) in FUSED_KERNELS.into_iter().enumerate() {
            assert_eq!(kernel.index(), index);
            assert!(
                kernel
                    .entry()
                    .to_str()
                    .unwrap()
                    .starts_with("leleka_gdn_fused_")
            );
        }
        // fused_gdn_conv_l2: channels / S blocks of S; fused_gdn_ab: (2 h_v + 7) / 8 blocks of 256;
        // fused_gdn_step_norm: h_v blocks of (S, RG).
        assert_eq!(C / S, 80);
        assert_eq!((2 * HV + 7) / 8, 12);
        assert_eq!(HV, 48);
        // The closed ABI carries at most eight scalar parameters per launch (gdn_native_batch_abi::MAX_ARGS = 8):
        // step_norm 8, ab 8 (two private raw-status words), conv_l2 5, finite 3, copy 3, zero 2.
    }

    #[test]
    fn unpinned_artifact_fails_closed_and_pins_check_length_and_digest() {
        static GOOD: &[u8] = b".version 8.0\n\0";
        assert!(matches!(
            pinned(GOOD, 0, [0; 32]),
            Err(Error::InvalidDriverValue(_))
        ));
        let digest = crate::qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]);
        assert!(pinned(GOOD, GOOD.len() - 1, digest).is_ok());
        assert!(pinned(GOOD, GOOD.len() - 2, digest).is_err());
        let mut wrong = digest;
        wrong[0] ^= 1;
        assert!(pinned(GOOD, GOOD.len() - 1, wrong).is_err());
        assert!(pinned(b"// ptx", 6, [1; 32]).is_err());
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gdn_fused_t1_gpu.rs"]
mod gpu;

// Only completed real journal operands may be passed by the runtime. This method
// produces state/readout numerics; it does not mint session or row authority.
impl GdnFusedT1<'_> {
    #[allow(clippy::too_many_arguments)]
    pub fn replay_state_from_products(
        &mut self,
        state: &DeviceBuffer<'_>,
        qk: &DeviceBuffer<'_>,
        h: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        beta: &DeviceBuffer<'_>,
        next: &DeviceBuffer<'_>,
        readout: &DeviceBuffer<'_>,
    ) -> Result<bool> {
        let mut prefix = self.begin()?;
        let input = prefix.bind(Role::Resident, state, STATE_WORDS * F32)?;
        let qk_h = prefix.bind(Role::Qkv, qk, C * F32)?;
        let h_h = prefix.bind(Role::H, h, C * F32)?;
        let gate_h = prefix.bind(Role::Gate, gate, HV * F32)?;
        let beta_h = prefix.bind(Role::Beta, beta, HV * F32)?;
        let output = prefix.bind(Role::NextState, next, STATE_WORDS * F32)?;
        let y = prefix.bind(Role::Y, readout, VALUES * F32)?;
        prefix.push(
            FusedKernel::ReplayState,
            ([HV as u32, 1, 1], [S as u32, 4, 1]),
            &[
                ffi::KernelArg::Pointer(input),
                ffi::KernelArg::Pointer(qk_h),
                ffi::KernelArg::Pointer(h_h),
                ffi::KernelArg::Pointer(gate_h),
                ffi::KernelArg::Pointer(beta_h),
                ffi::KernelArg::Pointer(output),
                ffi::KernelArg::Pointer(y),
            ],
        )?;
        // Earlier words remain the actual zero-reset unused slots; only this
        // fixed operation's two full output scans contribute numeric witnesses.
        prefix.checks = GdnFusedStage::Y.slot();
        prefix.scan(GdnFusedStage::Y, Role::Y)?;
        prefix.scan(GdnFusedStage::State, Role::NextState)?;
        let drained = prefix.drain(false)?;
        Ok(drained.refusal.is_none())
    }
}
impl GdnFusedPrefix<'_, '_> {
    /// Completed native row; state stays in its actual exclusive journal owner.
    /// No full host state allocation/readback and no new session certificate.
    pub fn finish_device(self) -> Result<Option<GdnFusedStage>> {
        let complete = self.step == Step::Fetch && self.refusal.is_none();
        let mut prefix = self;
        if !complete && prefix.refusal.is_none() {
            prefix.refusal = Some(Error::InvalidQwenShape);
        }
        let drained = prefix.drain(false)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(drained.refusal)
    }
}
