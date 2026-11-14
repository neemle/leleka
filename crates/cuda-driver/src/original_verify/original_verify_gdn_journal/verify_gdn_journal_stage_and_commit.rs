//! Methods of `OriginalVerifyGdnJournal`: `capture_layer_stage`, `stage_operands`, `stage_commands`, `stage_conv_com...
//! Methods of `FusedSpans`: `launch`. Functions: `single_command`. Defines `StageOperands`, `FusedSpans`.

use super::{
    Arg, Command, EPS, Error, LAYER_BYTES, OriginalCapture, OriginalGraphResources, OriginalVerifyGdnJournal,
    OriginalVerifyGdnStage, Result, STATE_WORDS, admit, chain, command, draft, kernels,
};

impl<'ctx> OriginalVerifyGdnJournal<'ctx> {
    /// Exact batch convolution, BF16 MMVF alpha/beta, and recurrence. Canonical
    /// state/history are READ ONLY; retained qkv/h/gate/beta banks span all36 layers.
    pub fn capture_layer_stage(
        &self,
        stage: OriginalVerifyGdnStage,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let op = self.stage_operands(layer, rows.start, rows.end)?;
        let mut commands = self.stage_commands(&op)?;
        if chain::flags().ab && matches!(stage, OriginalVerifyGdnStage::AlphaBeta) {
            return self.submit_launches(capture, vec![self.stage_ab_launch(&op)?]);
        }
        self.submit(capture, single_command(commands.swap_remove(stage as usize))?)
    }
    /// The range check and the arena spans one layer stage works on.
    pub(super) fn stage_operands(&self, layer: usize, begin: usize, end: usize) -> Result<StageOperands> {
        let g = self.physical.layout.geometry;
        if layer >= 36 || begin >= end || end > g.max_t {
            return Err(Error::InvalidQwenShape);
        }
        let qkv = self.physical.span("qkv_L", layer * g.max_t * g.channels * 4, g.max_t * g.channels * 4)?;
        let h = self.physical.span("h_L", layer * g.max_t * g.channels * 4, g.max_t * g.channels * 4)?;
        let gate = self.physical.span("gate_L", layer * g.max_t * g.value_heads * 4, g.max_t * g.value_heads * 4)?;
        let beta = self.physical.span("beta_L", layer * g.max_t * g.value_heads * 4, g.max_t * g.value_heads * 4)?;
        Ok(StageOperands { layer, begin, end, qkv, h, gate, beta })
    }
    fn stage_commands(&self, op: &StageOperands) -> Result<Vec<Command>> {
        let mut commands = Vec::new();
        commands.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        commands.push(self.stage_conv_command(op)?);
        commands.push(self.stage_ab_command(op)?);
        commands.push(self.stage_step_norm_command(op)?);
        Ok(commands)
    }
    fn stage_conv_command(&self, op: &StageOperands) -> Result<Command> {
        let w = &self.weights[op.layer];
        command(
            "verify_gdn_conv_l2_multi_kernel",
            [80, (op.end - op.begin) as u32, 1],
            [128, 1, 1],
            vec![
                Arg::Address(self.canonical.span(op.layer, true)?),
                Arg::Address(op.qkv),
                Arg::Address(admit(self.physical.context, &w.conv, 10240 * 4 * 4)?),
                Arg::Address(op.h),
                Arg::I32(10240),
                Arg::I32(32),
                Arg::F32(EPS),
                Arg::I32(op.begin as i32),
            ],
        )
    }
    fn stage_ab_command(&self, op: &StageOperands) -> Result<Command> {
        let (g, c, w) = (self.physical.layout.geometry, self.physical.context, &self.weights[op.layer]);
        let n = op.end - op.begin;
        command(
            "verify_gdn_ab_multi_kernel",
            [12, 1, 1],
            [256, 1, 1],
            vec![
                Arg::Address(self.physical.span("mixed", op.begin * g.n * 4, n * g.n * 4)?),
                Arg::Address(admit(c, &w.alpha, 48 * 2560 * 2)?),
                Arg::Address(admit(c, &w.beta, 48 * 2560 * 2)?),
                Arg::Address(admit(c, &w.dt, 48 * 4)?),
                Arg::Address(admit(c, &w.a, 48 * 4)?),
                Arg::Address(op.gate + (op.begin * 48 * 4) as u64),
                Arg::Address(op.beta + (op.begin * 48 * 4) as u64),
                Arg::I32(2560),
                Arg::I32(48),
                Arg::I32(n as i32),
            ],
        )
    }
    fn stage_step_norm_command(&self, op: &StageOperands) -> Result<Command> {
        let (g, w) = (self.physical.layout.geometry, &self.weights[op.layer]);
        command(
            "verify_gdn_step_norm_multi_kernel",
            [48, 1, 1],
            [128, 4, 1],
            vec![
                Arg::Address(self.canonical.span(op.layer, false)?),
                Arg::Address(op.h),
                Arg::I32(10240),
                Arg::Address(op.gate),
                Arg::Address(op.beta),
                Arg::Address(self.physical.span("z", 0, g.max_t * 6144 * 4)?),
                Arg::Address(admit(self.physical.context, &w.norm, 128 * 4)?),
                Arg::F32(EPS),
                Arg::Address(self.physical.span("y", 0, g.max_t * 6144 * 4)?),
                Arg::I32(16),
                Arg::I32(48),
                Arg::I32(op.end as i32),
                Arg::Address(0),
                Arg::I32(op.begin as i32),
            ],
        )
    }
    /// The fused chain-kernel form of the alpha/beta stage.
    fn stage_ab_launch(&self, op: &StageOperands) -> Result<kernels::Launch> {
        let (g, c, w) = (self.physical.layout.geometry, self.physical.context, &self.weights[op.layer]);
        let n = op.end - op.begin;
        let x = self.physical.span("mixed", op.begin * g.n * 4, n * g.n * 4)?;
        kernels::Launch::new(
            &chain::CHAIN,
            chain::E_GDN_AB,
            kernels::LaunchExtent::new([96, 1, 1], [32, 1, 1], 0),
            vec![
                kernels::A::P(x),
                kernels::A::P(admit(c, &w.alpha, 48 * 2560 * 2)?),
                kernels::A::P(admit(c, &w.beta, 48 * 2560 * 2)?),
                kernels::A::P(admit(c, &w.dt, 48 * 4)?),
                kernels::A::P(admit(c, &w.a, 48 * 4)?),
                kernels::A::P(op.gate + (op.begin * 48 * 4) as u64),
                kernels::A::P(op.beta + (op.begin * 48 * 4) as u64),
                kernels::A::I32(2560),
                kernels::A::I32(48),
                kernels::A::I32(n as i32),
            ],
        )
    }
    /// First node of the literal commit graph: accepted count/row/positions.
    pub fn capture_commit_begin(&self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let g = self.physical.layout.geometry;
        self.submit(
            capture,
            vec![command(
                "verify_copy_i32_from_mapped_kernel",
                [1, 1, 1],
                [128, 1, 1],
                vec![
                    Arg::Address(self.physical.span("commit", 0, (g.max_t + 2) * 4)?),
                    Arg::Address(self.physical.mapped_address(3, 0, (g.max_t + 2) * 4)?),
                    Arg::I32((g.max_t + 2) as i32),
                ],
            )?],
        )
    }
    /// Exactly one actual GDN layer at its original place among all48 layers.
    /// QSA layers are committed by the retained QSA journal between these calls.
    pub fn capture_commit_layer(&self, capture: &mut OriginalCapture<'_, 'ctx>, i: usize) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let g = self.physical.layout.geometry;
        if i >= 36 {
            return Err(Error::InvalidQwenShape);
        }
        let commit = self.physical.span("commit", 0, (g.max_t + 2) * 4)?;
        let qkv = self.physical.span("qkv_L", i * g.max_t * 10240 * 4, g.max_t * 10240 * 4)?;
        let h = self.physical.span("h_L", i * g.max_t * 10240 * 4, g.max_t * 10240 * 4)?;
        let gate = self.physical.span("gate_L", i * g.max_t * 48 * 4, g.max_t * 48 * 4)?;
        let beta = self.physical.span("beta_L", i * g.max_t * 48 * 4, g.max_t * 48 * 4)?;
        let op = StageOperands { layer: i, begin: 0, end: g.max_t, qkv, h, gate, beta };
        self.submit(capture, vec![self.commit_conv_command(&op, commit)?, self.commit_step_command(&op, commit)?])
    }
    fn commit_conv_command(&self, op: &StageOperands, commit: u64) -> Result<Command> {
        command(
            "verify_gdn_conv_commit_kernel",
            [40, 1, 1],
            [256, 1, 1],
            vec![
                Arg::Address(self.canonical.span(op.layer, true)?),
                Arg::Address(op.qkv),
                Arg::I32(10240),
                Arg::Address(commit),
            ],
        )
    }
    fn commit_step_command(&self, op: &StageOperands, commit: u64) -> Result<Command> {
        let g = self.physical.layout.geometry;
        command(
            "verify_gdn_step_norm_multi_kernel",
            [48, 1, 1],
            [128, 4, 1],
            vec![
                Arg::Address(self.canonical.span(op.layer, false)?),
                Arg::Address(op.h),
                Arg::I32(10240),
                Arg::Address(op.gate),
                Arg::Address(op.beta),
                Arg::Address(self.physical.span("z", 0, g.max_t * 6144 * 4)?),
                Arg::Address(admit(self.physical.context, &self.weights[op.layer].norm, 128 * 4)?),
                Arg::F32(EPS),
                Arg::Address(self.physical.span("y_dummy", 0, g.max_t * 6144 * 4)?),
                Arg::I32(16),
                Arg::I32(48),
                Arg::I32(g.max_t as i32),
                Arg::Address(commit),
                Arg::I32(0),
            ],
        )
    }
    /// Load the sealed `draft_commit.ptx` module before the commit graph is captured (module loading is not
    /// capturable).
    pub(crate) fn load_draft_commit_asset(&self) -> Result<()> {
        self.physical.ensure_window_assets(&[&draft::DRAFT_COMMIT, &draft::DRAFT_COMMIT_QSA])
    }
    /// draft-round (`LELEKA_DRAFT_FUSED_COMMIT=on`): the 36 GDN layers' conv history commit and recurrence replay of
    /// `capture_commit_layer` in ONE launch (`draft_commit_gdn_layers`: grid (48 heads + 20 conv blocks, 36 layers)).
    /// The per-layer operands are affine in the layer (checked against the per-layer spans below).
    pub(crate) fn capture_commit_gdn_fused(&self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let spans = self.fused_spans(self.physical.layout.geometry.max_t)?;
        self.check_fused_affine(&spans)?;
        self.submit_launches(capture, vec![spans.launch()?])
    }
    fn fused_spans(&self, t: usize) -> Result<FusedSpans> {
        let commit = self.physical.span("commit", 0, (t + 2) * 4)?;
        let state0 = self.canonical.span(0, false)?;
        let hist0 = self.canonical.span(0, true)?;
        let rows = t * 10240 * 4;
        let small = t * 48 * 4;
        let qkv = self.physical.span("qkv_L", 0, rows)?;
        let h = self.physical.span("h_L", 0, rows)?;
        let gate = self.physical.span("gate_L", 0, small)?;
        let beta = self.physical.span("beta_L", 0, small)?;
        Ok(FusedSpans { t, commit, state0, hist0, qkv, h, gate, beta, rows, small })
    }
    /// Layer i of every operand is base + i * stride (the per-layer spans `capture_commit_layer` binds).
    fn check_fused_affine(&self, spans: &FusedSpans) -> Result<()> {
        for i in [1usize, 17, 35] {
            if !self.layer_is_affine(i, spans)? {
                return Err(Error::InvalidQwenShape);
            }
        }
        if spans.hist0 < spans.state0 || (spans.hist0 - spans.state0) as usize != STATE_WORDS * 4 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}

impl FusedSpans {
    fn launch(&self) -> Result<kernels::Launch> {
        kernels::Launch::new(
            &draft::DRAFT_COMMIT,
            draft::E_GDN,
            kernels::LaunchExtent::new([48 + 20, 36, 1], [128, 4, 1], 0),
            vec![kernels::A::Words(vec![
                self.state0,
                LAYER_BYTES as u64,
                (STATE_WORDS * 4) as u64,
                self.qkv,
                self.h,
                self.gate,
                self.beta,
                self.commit,
                self.t as u64,
            ])],
        )
    }
}

/// The arena spans and range of one GDN layer stage.
pub(super) struct StageOperands {
    pub(super) layer: usize,
    pub(super) begin: usize,
    pub(super) end: usize,
    pub(super) qkv: u64,
    pub(super) h: u64,
    pub(super) gate: u64,
    pub(super) beta: u64,
}

/// The base spans of the fused commit: layer `i` of every operand is `base + i * stride`.
struct FusedSpans {
    t: usize,
    commit: u64,
    state0: u64,
    hist0: u64,
    qkv: u64,
    h: u64,
    gate: u64,
    beta: u64,
    rows: usize,
    small: usize,
}

impl<'ctx> OriginalVerifyGdnJournal<'ctx> {
    /// Whether layer `i`'s per-layer spans are affine in the layer, as the fused commit assumes.
    fn layer_is_affine(&self, i: usize, sp: &FusedSpans) -> Result<bool> {
        Ok(self.canonical_affine(i, sp)? && self.window_affine(i, sp)?)
    }
    fn canonical_affine(&self, i: usize, sp: &FusedSpans) -> Result<bool> {
        let stride = (i * LAYER_BYTES) as u64;
        Ok(self.canonical.span(i, false)? == sp.state0 + stride && self.canonical.span(i, true)? == sp.hist0 + stride)
    }
    fn window_affine(&self, i: usize, sp: &FusedSpans) -> Result<bool> {
        Ok(self.physical.span("qkv_L", i * sp.rows, sp.rows)? == sp.qkv + (i * sp.rows) as u64
            && self.physical.span("h_L", i * sp.rows, sp.rows)? == sp.h + (i * sp.rows) as u64
            && self.physical.span("gate_L", i * sp.small, sp.small)? == sp.gate + (i * sp.small) as u64
            && self.physical.span("beta_L", i * sp.small, sp.small)? == sp.beta + (i * sp.small) as u64)
    }
}

/// One command in a fresh vector (allocation failure is an error, not an abort).
fn single_command(command: Command) -> Result<Vec<Command>> {
    let mut selected = Vec::new();
    selected.try_reserve_exact(1).map_err(|_| Error::HostAllocation)?;
    selected.push(command);
    Ok(selected)
}
