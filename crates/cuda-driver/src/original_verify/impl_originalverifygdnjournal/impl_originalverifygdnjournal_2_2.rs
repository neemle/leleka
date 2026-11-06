//! Moved out of the parent module by STRA-338: impl OriginalVerifyGdnJournal (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalVerifyGdnJournal<'_, 'ctx> {
    /// Exact batch convolution, BF16 MMVF alpha/beta, and recurrence. Canonical
    /// state/history are READ ONLY; retained qkv/h/gate/beta banks span all36 layers.
    pub fn capture_layer_stage(
        &self,
        stage: OriginalVerifyGdnStage,
        capture: &mut OriginalCapture<'_, 'ctx>,
        layer: usize,
        begin: usize,
        end: usize,
    ) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let g = self.physical.layout.geometry;
        if layer >= 36 || begin >= end || end > g.max_t {
            return Err(Error::InvalidQwenShape);
        }
        let n = end - begin;
        let w = &self.weights[layer];
        let c = self.physical.context;
        let qkv = self.physical.span("qkv_L", layer * g.max_t * g.channels * 4, g.max_t * g.channels * 4)?;
        let h = self.physical.span("h_L", layer * g.max_t * g.channels * 4, g.max_t * g.channels * 4)?;
        let gate = self.physical.span("gate_L", layer * g.max_t * g.value_heads * 4, g.max_t * g.value_heads * 4)?;
        let beta = self.physical.span("beta_L", layer * g.max_t * g.value_heads * 4, g.max_t * g.value_heads * 4)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        commands.push(command(
            "verify_gdn_conv_l2_multi_kernel",
            [80, n as u32, 1],
            [128, 1, 1],
            vec![
                Arg::Address(self.canonical.span(layer, true)?),
                Arg::Address(qkv),
                Arg::Address(admit(c, w.conv, 10240 * 4 * 4)?),
                Arg::Address(h),
                Arg::I32(10240),
                Arg::I32(32),
                Arg::F32(EPS),
                Arg::I32(begin as i32),
            ],
        )?);
        commands.push(command(
            "verify_gdn_ab_multi_kernel",
            [12, 1, 1],
            [256, 1, 1],
            vec![
                Arg::Address(self.physical.span("mixed", begin * g.n * 4, n * g.n * 4)?),
                Arg::Address(admit(c, w.alpha, 48 * 2560 * 2)?),
                Arg::Address(admit(c, w.beta, 48 * 2560 * 2)?),
                Arg::Address(admit(c, w.dt, 48 * 4)?),
                Arg::Address(admit(c, w.a, 48 * 4)?),
                Arg::Address(gate + (begin * 48 * 4) as u64),
                Arg::Address(beta + (begin * 48 * 4) as u64),
                Arg::I32(2560),
                Arg::I32(48),
                Arg::I32(n as i32),
            ],
        )?);
        commands.push(command(
            "verify_gdn_step_norm_multi_kernel",
            [48, 1, 1],
            [128, 4, 1],
            vec![
                Arg::Address(self.canonical.span(layer, false)?),
                Arg::Address(h),
                Arg::I32(10240),
                Arg::Address(gate),
                Arg::Address(beta),
                Arg::Address(self.physical.span("z", 0, g.max_t * 6144 * 4)?),
                Arg::Address(admit(c, w.norm, 128 * 4)?),
                Arg::F32(EPS),
                Arg::Address(self.physical.span("y", 0, g.max_t * 6144 * 4)?),
                Arg::I32(16),
                Arg::I32(48),
                Arg::I32(end as i32),
                Arg::Address(0),
                Arg::I32(begin as i32),
            ],
        )?);
        if chain::flags().ab && matches!(stage, OriginalVerifyGdnStage::AlphaBeta) {
            let x = self.physical.span("mixed", begin * g.n * 4, n * g.n * 4)?;
            return self.submit_launches(
                capture,
                vec![kernels::Launch::new(
                    &chain::CHAIN,
                    chain::E_GDN_AB,
                    [96, 1, 1],
                    [32, 1, 1],
                    0,
                    vec![
                        kernels::A::P(x),
                        kernels::A::P(admit(c, w.alpha, 48 * 2560 * 2)?),
                        kernels::A::P(admit(c, w.beta, 48 * 2560 * 2)?),
                        kernels::A::P(admit(c, w.dt, 48 * 4)?),
                        kernels::A::P(admit(c, w.a, 48 * 4)?),
                        kernels::A::P(gate + (begin * 48 * 4) as u64),
                        kernels::A::P(beta + (begin * 48 * 4) as u64),
                        kernels::A::I32(2560),
                        kernels::A::I32(48),
                        kernels::A::I32(n as i32),
                    ],
                )?],
            );
        }
        let mut selected = Vec::new();
        selected.try_reserve_exact(1).map_err(|_| Error::HostAllocation)?;
        selected.push(commands.swap_remove(stage as usize));
        self.submit(capture, selected)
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
        self.submit(
            capture,
            vec![
                command(
                    "verify_gdn_conv_commit_kernel",
                    [40, 1, 1],
                    [256, 1, 1],
                    vec![
                        Arg::Address(self.canonical.span(i, true)?),
                        Arg::Address(qkv),
                        Arg::I32(10240),
                        Arg::Address(commit),
                    ],
                )?,
                command(
                    "verify_gdn_step_norm_multi_kernel",
                    [48, 1, 1],
                    [128, 4, 1],
                    vec![
                        Arg::Address(self.canonical.span(i, false)?),
                        Arg::Address(h),
                        Arg::I32(10240),
                        Arg::Address(gate),
                        Arg::Address(beta),
                        Arg::Address(self.physical.span("z", 0, g.max_t * 6144 * 4)?),
                        Arg::Address(admit(self.physical.context, self.weights[i].norm, 128 * 4)?),
                        Arg::F32(EPS),
                        Arg::Address(self.physical.span("y_dummy", 0, g.max_t * 6144 * 4)?),
                        Arg::I32(16),
                        Arg::I32(48),
                        Arg::I32(g.max_t as i32),
                        Arg::Address(commit),
                        Arg::I32(0),
                    ],
                )?,
            ],
        )
    }
    /// Load the sealed `draft_commit.ptx` module before the commit graph is captured (module loading is not capturable).
    pub(crate) fn load_draft_commit_asset(&self) -> Result<()> {
        self.physical.ensure_window_assets(&[&draft::DRAFT_COMMIT, &draft::DRAFT_COMMIT_QSA])
    }
    /// draft-round (`LELEKA_DRAFT_FUSED_COMMIT=on`): the 36 GDN layers' conv history commit and recurrence replay of `capture_commit_layer` in ONE launch
    /// (`draft_commit_gdn_layers`: grid (48 heads + 20 conv blocks, 36 layers)). The per-layer operands are affine in the layer (checked against the per-layer spans below).
    pub(crate) fn capture_commit_gdn_fused(&self, capture: &mut OriginalCapture<'_, 'ctx>) -> Result<()> {
        self.validate_context(self.physical.context)?;
        let g = self.physical.layout.geometry;
        let t = g.max_t;
        let commit = self.physical.span("commit", 0, (t + 2) * 4)?;
        let state0 = self.canonical.span(0, false)?;
        let hist0 = self.canonical.span(0, true)?;
        let rows = t * 10240 * 4;
        let small = t * 48 * 4;
        let qkv = self.physical.span("qkv_L", 0, rows)?;
        let h = self.physical.span("h_L", 0, rows)?;
        let gate = self.physical.span("gate_L", 0, small)?;
        let beta = self.physical.span("beta_L", 0, small)?;
        // affine layout: layer i of every operand is base + i * stride (the per-layer spans `capture_commit_layer` binds)
        for i in [1usize, 17, 35] {
            if self.canonical.span(i, false)? != state0 + (i * LAYER_BYTES) as u64
                || self.canonical.span(i, true)? != hist0 + (i * LAYER_BYTES) as u64
                || self.physical.span("qkv_L", i * rows, rows)? != qkv + (i * rows) as u64
                || self.physical.span("h_L", i * rows, rows)? != h + (i * rows) as u64
                || self.physical.span("gate_L", i * small, small)? != gate + (i * small) as u64
                || self.physical.span("beta_L", i * small, small)? != beta + (i * small) as u64
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        if hist0 < state0 || (hist0 - state0) as usize != STATE_WORDS * 4 {
            return Err(Error::InvalidQwenShape);
        }
        self.submit_launches(
            capture,
            vec![kernels::Launch::new(
                &draft::DRAFT_COMMIT,
                draft::E_GDN,
                [48 + 20, 36, 1],
                [128, 4, 1],
                0,
                vec![kernels::A::Words(vec![
                    state0,
                    LAYER_BYTES as u64,
                    (STATE_WORDS * 4) as u64,
                    qkv,
                    h,
                    gate,
                    beta,
                    commit,
                    t as u64,
                ])],
            )?],
        )
    }
}
