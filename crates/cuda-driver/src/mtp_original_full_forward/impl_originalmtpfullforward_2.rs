//! Moved out of the parent module by STRA-338: impl OriginalMtpFullForward.

#[allow(unused_imports)]
use super::*;

impl OriginalMtpFullForward<'_> {
    pub(super) fn plan(
        &self,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<Vec<FullCommand>> {
        self.inner.validate(p.scalar.context)?;
        validate_scalar_prefix(p.scalar)?;
        p.ring.validate_context(p.scalar.context)?;
        if policy.legacy_router_mode > 2 {
            return Err(Error::InvalidProjectionShape);
        }
        let o = &self.inner;
        let w = &o.weights;
        let wa = |i: usize| -> Result<u64> {
            Ok(w.roles[i]
                .handle
                .ok_or(Error::ContextPoisoned)?
                .qwen_address())
        };
        let a = |i| o.address(i);
        let mut v = Vec::new();
        v.try_reserve_exact(110)
            .map_err(|_| Error::HostAllocation)?;
        // Prefix quantized mixed remains live: Q uses same Q8 image as K and V.
        // Original Q split is 24 distinct width256 rows, equivalent to its 2D D2D.
        let qfull = a(0)?;
        let qcur = a(1)?;
        let attn = a(2)?;
        let gated = a(3)?;
        let bo = a(4)?;
        // Native Q8_0 body is shared with prefix's literal MMVQ module; its command
        // is retained in ForwardProgram, not submitted through an old default API.
        // Slot0 below is a full native MMVQ asset; explicit input/output geometry.
        let qweight = wa(0)?;
        let qentry = fixed_entry(13, "head_n8_s0")?;
        push(
            &mut v,
            13,
            qentry,
            [12288, 1, 1],
            [32, 4, 1],
            0,
            vec![
                F::U64(qweight),
                F::U64(p.q),
                F::U64(qfull),
                F::I32(2560),
                F::I32(12288),
            ],
        )?;
        self.finite_tail(&mut v, qfull, 12288, 0)?;
        // Copy commands remain distinct byte transports (24 literal rows); their
        // execution is interleaved in ForwardProgram immediately before Q norm.
        let norm_entry = 0;
        push(
            &mut v,
            16,
            norm_entry,
            [24, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(qcur),
                F::U64(wa(1)?),
                F::U64(qcur),
                F::I32(256),
                F::F32(1e-6),
            ],
        )?;
        self.finite_tail(&mut v, qcur, 6144, 1)?;
        let kv = &policy.kv;
        if kv.disabled
            || kv.hybrid
            || kv.rotated
            || kv.q4
            || kv.alternate_f16
            || kv.mode != 0
            || kv.rope_table_enabled
            || kv.multimodal_positions
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        push(
            &mut v,
            16,
            1,
            [4, 24, 1],
            [32, 1, 1],
            0,
            vec![
                F::U64(qcur),
                F::U64(qcur),
                F::I32(24),
                F::I32(256),
                F::I32(64),
                F::F32(kv.theta_scale),
                F::F32(kv.freq_scale),
                F::F32(kv.corr_low),
                F::F32(kv.corr_high),
                F::F32(kv.ext_factor),
                F::F32(kv.mscale),
                F::U64(p.pos),
                F::U64(0),
                F::Words3([0; 3]),
            ],
        )?;
        self.finite_tail(&mut v, qcur, 6144, 2)?;
        // Original window_ids on actual private step, followed by same INT8 decode
        // chunk and merge entries. Ring owns pools/table/ident/scratch throughout.
        // window command uses ring's actual KV module in the captured program.
        let (pa, pm, pl, ident) = o.attention(p.ring)?;
        let chain_mtp = crate::original_verify::chain::flags().mtp;
        // the Original's chunk kernel in both modes (the load-hoisted variant measured no faster); only the merge changes
        let daily = daily_mtp();
        push(
            &mut v,
            if daily { symbols::DAILY_ASSET } else { 19 },
            if daily { symbols::DAILY_CHUNK } else { 0 },
            [CHUNKS as u32, 2, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(qcur),
                F::U64(p.ring.address(0)?),
                F::U64(p.ring.address(1)?),
                F::U64(p.ring.address(2)?),
                F::U64(p.ring.address(3)?),
                F::U64(p.ring.address(4)?),
                F::U64(ident),
                F::U64(p.step),
                F::I32(2),
                F::I32(4),
                F::F32(1.0 / 16.0),
                F::U64(pa),
                F::U64(pm),
                F::U64(pl),
                F::I32(CHUNKS as i32),
                F::I32(32768),
                F::I64(SCRATCH_FLOATS as i64),
            ],
        )?;
        let mut merge_args = vec![
            F::U64(pa),
            F::U64(pm),
            F::U64(pl),
            F::I32(CHUNKS as i32),
            F::U64(attn),
            F::I64(SCRATCH_FLOATS as i64),
        ];
        if daily {
            // merge_v2 takes the step words after n_chunks: (acc, m, l, n_chunks, steps, attn, stride)
            merge_args = vec![
                F::U64(pa),
                F::U64(pm),
                F::U64(pl),
                F::I32(CHUNKS as i32),
                F::U64(p.step),
                F::U64(attn),
                F::I64(SCRATCH_FLOATS as i64),
            ];
        } else if chain_mtp {
            merge_args.push(F::U64(p.step)); // the row's step words: n_ids bounds the merge to the chunks that hold cells
        }
        push(
            &mut v,
            if daily { symbols::DAILY_ASSET } else if chain_mtp { symbols::CHAIN_ASSET } else { 19 },
            if daily { symbols::DAILY_MERGE_V2 } else if chain_mtp { symbols::CHAIN_QSA_MERGE_N } else { 1 },
            [24, 1, 1],
            [256, 1, 1],
            0,
            merge_args,
        )?;
        self.finite_tail(&mut v, attn, 6144, 3)?;
        push(
            &mut v,
            11,
            0,
            [24, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(attn),
                F::U64(qfull),
                F::U64(gated),
                F::I32(24),
                F::I32(256),
            ],
        )?;
        self.finite_tail(&mut v, gated, 6144, 4)?;
        self.quant(&mut v, gated, p.q, 6144)?;
        self.q8_tail(&mut v, p.q, 6144, 5)?;
        self.mmvq(&mut v, wa(2)?, p.q, bo, 6144, 2560)?;
        self.finite_tail(&mut v, bo, 2560, 6)?;
        self.mlp_gr(&mut v, p, bo, policy)?;
        self.finite_tail(&mut v, p.r, 10240, 7)?;
        self.finite_tail(
            &mut v,
            p.scalar.address(7, p.scalar.max_t * 40960)?,
            10240,
            8,
        )?;
        self.finite_tail(&mut v, p.scalar.address(8, p.scalar.max_t * 1280)?, 320, 9)?;
        self.finite_tail(&mut v, a(20)?, 4, 10)?;
        self.finite_tail(&mut v, p.mixed, 2560, 11)?;
        let router = a(5)?;
        self.mmvf(&mut v, p.mixed, wa(7)?, router, 2560, 512)?;
        self.finite_tail(&mut v, router, 512, 12)?;
        if policy.native_router {
            push(
                &mut v,
                3,
                0,
                [1, 1, 1],
                [32, 8, 1],
                0,
                vec![F::U64(router), F::U64(a(7)?), F::U64(a(6)?)],
            )?;
        } else {
            push(
                &mut v,
                4,
                policy.legacy_router_mode as usize,
                [1, 1, 1],
                [512, 1, 1],
                (512 + 512 * 8 + 512 * 4) as u32,
                vec![
                    F::U64(router),
                    F::I32(1),
                    F::I32(512),
                    F::I32(10),
                    F::U64(a(7)?),
                    F::U64(a(6)?),
                ],
            )?;
        }
        self.finite_tail(&mut v, a(6)?, 10, 13)?;
        let expert = w
            .experts
            .handle
            .ok_or(Error::ContextPoisoned)?
            .qwen_address();
        push(
            &mut v,
            0,
            0,
            [1, 1, 1],
            [128, 1, 1],
            0,
            vec![
                F::U64(a(7)?),
                F::I32(10),
                F::I32(10),
                F::U64(expert),
                F::I64(1382400),
                F::U64(a(12)?),
                F::U64(a(13)?),
                F::U64(a(14)?),
                F::U64(a(8)?),
                F::U64(a(10)?),
            ],
        )?;
        push(
            &mut v,
            1,
            0,
            [1, 1, 1],
            [128, 1, 1],
            0,
            vec![F::U64(p.mixed), F::U64(a(15)?), F::U64(a(16)?), F::I64(80)],
        )?;
        let s2 = a(17)?;
        let hiddenq = s2 + 51200;
        let hscale = hiddenq + 6816;
        push(
            &mut v,
            0,
            if policy.old_grouped_s2 { 1 } else { 2 },
            [40, 10, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(a(12)?),
                F::U64(a(13)?),
                F::U64(a(14)?),
                F::U64(a(10)?),
                F::U64(a(15)?),
                F::U64(a(16)?),
                F::U64(s2),
                F::I32(10),
            ],
        )?;
        self.finite_tail(&mut v, s2, 12800, 14)?;
        push(
            &mut v,
            0,
            3,
            [6400usize.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![F::U64(s2), F::I64(6400)],
        )?;
        self.finite_tail(&mut v, s2, 6400, 15)?;
        push(
            &mut v,
            1,
            0,
            [200usize.div_ceil(128) as u32, 1, 1],
            [128, 1, 1],
            0,
            vec![F::U64(s2), F::U64(hiddenq), F::U64(hscale), F::I64(200)],
        )?;
        push(
            &mut v,
            0,
            if policy.old_grouped_s2 { 4 } else { 5 },
            [40, 10, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(a(12)?),
                F::U64(a(13)?),
                F::U64(a(14)?),
                F::U64(a(8)?),
                F::U64(hiddenq),
                F::U64(hscale),
                F::U64(a(9)?),
            ],
        )?;
        self.finite_tail(&mut v, a(9)?, 25600, 16)?;
        // Shared projection consumes original mixed, not its unconditional BF16 image.
        push(
            &mut v,
            10,
            0,
            [10, 1, 1],
            [256, 1, 1],
            0,
            vec![F::U64(p.mixed), F::U64(a(23)?), F::I64(2560)],
        )?;
        self.quant(&mut v, p.mixed, p.q, 2560)?;
        self.q8_tail(&mut v, p.q, 2560, 17)?;
        self.mmvq(&mut v, wa(8)?, p.q, a(18)?, 2560, 640)?;
        self.mmvq(&mut v, wa(9)?, p.q, a(19)?, 2560, 640)?;
        self.finite_tail(&mut v, a(18)?, 640, 18)?;
        self.finite_tail(&mut v, a(19)?, 640, 19)?;
        push(
            &mut v,
            2,
            0,
            [5, 1, 1],
            [128, 1, 1],
            0,
            vec![F::U64(a(18)?), F::U64(a(19)?), F::U64(a(18)?), F::I32(640)],
        )?;
        self.finite_tail(&mut v, a(18)?, 640, 20)?;
        self.quant(&mut v, a(18)?, p.q, 640)?;
        self.q8_tail(&mut v, p.q, 640, 21)?;
        self.mmvq(&mut v, wa(10)?, p.q, a(11)?, 640, 2560)?;
        self.finite_tail(&mut v, a(11)?, 2560, 22)?;
        if policy.native_shared_scalar {
            self.mmvf(&mut v, p.mixed, wa(11)?, a(22)?, 2560, 1)?;
            push(&mut v, 2, 2, [1, 1, 1], [1, 1, 1], 0, vec![F::U64(a(22)?)])?;
        } else {
            push(
                &mut v,
                2,
                1,
                [1, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(a(23)?),
                    F::U64(wa(11)?),
                    F::U64(a(22)?),
                    F::I32(2560),
                ],
            )?;
        }
        self.finite_tail(&mut v, a(22)?, 1, 23)?;
        push(
            &mut v,
            2,
            3,
            [20, 1, 1],
            [128, 1, 1],
            0,
            vec![F::U64(a(11)?), F::U64(a(22)?), F::I32(2560)],
        )?;
        self.finite_tail(&mut v, a(11)?, 2560, 24)?;
        let mut combine_args = vec![
            F::U64(a(9)?),
            F::U64(a(6)?),
            F::U64(a(11)?),
            F::U64(o.combined()?),
        ];
        if policy.native_combine {
            combine_args.extend([F::I64(2560), F::I32(10)]);
        } else {
            combine_args.extend([F::I32(2560), F::I32(10), F::I32(1)]);
        }
        push(
            &mut v,
            if policy.native_combine { 5 } else { 2 },
            if policy.native_combine { 0 } else { 4 },
            [if policy.native_combine { 10 } else { 20 }, 1, 1],
            [if policy.native_combine { 256 } else { 128 }, 1, 1],
            0,
            combine_args,
        )?;
        self.finite_tail(&mut v, o.combined()?, 2560, 25)?;
        if policy.native_final_gr {
            push(
                &mut v,
                8,
                2,
                [40, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(p.r),
                    F::U64(o.combined()?),
                    F::U64(a(20)?),
                    F::U64(p.r),
                    F::I32(2560),
                    F::I32(4),
                    F::F32(0.25),
                ],
            )?;
        } else {
            push(
                &mut v,
                9,
                0,
                [40, 1, 1],
                [256, 1, 1],
                16,
                vec![
                    F::U64(p.r),
                    F::U64(o.combined()?),
                    F::U64(a(20)?),
                    F::I32(2560),
                    F::I32(4),
                    F::U64(p.r),
                ],
            )?;
        }
        self.finite_tail(&mut v, p.r, 10240, 26)?;
        self.final_gr(&mut v, p, policy)?;
        self.finite_tail(&mut v, a(24)?, 2560, 27)?;
        self.quant(&mut v, a(24)?, p.q, 2560)?;
        self.q8_tail(&mut v, p.q, 2560, 28)?;
        let (name, grid, block, iq) =
            head_dispatch::head_dispatch(w.head_kind, 2560, w.vocab, 1, w.dispatch)?;
        let asset = if iq { 14 } else { 13 };
        let index = fixed_entry(asset, name)?;
        let mut args = vec![F::U64(
            w.head.handle.ok_or(Error::ContextPoisoned)?.qwen_address(),
        )];
        if iq {
            args.push(F::U64(
                crate::native_head_row_bytes(w.head_kind, 2560)? as u64
            ));
        }
        args.extend([
            F::U64(p.q),
            F::U64(o.logits()?),
            F::I32(2560),
            F::I32(w.vocab as i32),
        ]);
        if iq {
            args.push(F::I32(1));
        }
        push(&mut v, asset, index, grid, block, 0, args)?;
        self.finite_tail(&mut v, o.logits()?, w.vocab, 29)?;
        if let Some(j) = policy.coupled_j {
            if !o.coupled || j >= 8 {
                return Err(Error::InvalidQwenShape);
            }
            let blocks = w.vocab.div_ceil(4096);
            let kpart = w.vocab.min(64);
            let sub = w
                .subset
                .as_ref()
                .map(|(f, _)| {
                    f.handle
                        .ok_or(Error::ContextPoisoned)
                        .map(|h| h.qwen_address())
                })
                .transpose()?
                .unwrap_or(0);
            let inv = w
                .subset
                .as_ref()
                .map(|(_, i)| {
                    i.handle
                        .ok_or(Error::ContextPoisoned)
                        .map(|h| h.qwen_address())
                })
                .transpose()?
                .unwrap_or(0);
            push(
                &mut v,
                20,
                2,
                [1, 1, 1],
                [1024, 1, 1],
                (w.vocab.div_ceil(32) * 4) as u32,
                vec![
                    F::U64(o.logits()?),
                    F::I32(w.vocab as i32),
                    F::U64(inv),
                    F::I32(w.id_vocab as i32),
                    F::U64(a(28)?),
                    F::U64(a(29)?),
                    F::I32(4096),
                    F::I32(j as i32),
                ],
            )?;
            push(
                &mut v,
                20,
                0,
                [blocks as u32, 1, 1],
                [128, 1, 1],
                0,
                vec![
                    F::U64(o.logits()?),
                    F::I32(w.vocab as i32),
                    F::U64(0),
                    F::I32(0),
                    F::Params(SamplerParams::default()),
                    F::I32(kpart as i32),
                    F::I32(blocks as i32),
                    F::U64(a(30)?),
                ],
            )?;
            push(
                &mut v,
                20,
                3,
                [1, 1, 1],
                [32, 1, 1],
                0,
                vec![
                    F::U64(a(30)?),
                    F::I32(blocks as i32),
                    F::I32(w.vocab as i32),
                    F::I32(kpart as i32),
                    F::U64(a(28)?),
                    F::U64(p.step),
                    F::U64(sub),
                    F::U64(a(29)?),
                    F::I32(4096),
                    F::I32(j as i32),
                    F::U64(o.address(34)?),
                    F::U64(o.address(35)?),
                ],
            )?;
        } else {
            let mut greedy = SamplerParams::default();
            greedy.greedy = true;
            greedy.temperature = 0.0;
            let chain_head = crate::original_verify::chain::flags().head;
            push(
                &mut v,
                if chain_head { symbols::CHAIN_ASSET } else { 15 },
                if chain_head { symbols::CHAIN_SAMPLER_GREEDY } else { 0 },
                [1, 1, 1],
                [1024, 1, 1],
                0,
                vec![
                    F::U64(o.logits()?),
                    F::I32(w.vocab as i32),
                    F::U64(0),
                    F::I32(0),
                    F::Params(greedy),
                    F::I32(0),
                    F::I32(0),
                    F::U64(o.address(34)?),
                ],
            )?;
            push(
                &mut v,
                if chain_head { symbols::CHAIN_ASSET } else { 12 },
                if chain_head { symbols::CHAIN_ROW_TOP_PROB } else { 0 },
                [1, 1, 1],
                [1024, 1, 1],
                0,
                vec![
                    F::U64(o.logits()?),
                    F::I32(w.vocab as i32),
                    F::U64(o.address(34)?),
                    F::U64(o.address(35)?),
                ],
            )?;
            if let Some((forward, _)) = &w.subset {
                push(
                    &mut v,
                    12,
                    1,
                    [1, 1, 1],
                    [64, 1, 1],
                    0,
                    vec![
                        F::U64(o.address(34)?),
                        F::U64(forward.handle.ok_or(Error::ContextPoisoned)?.qwen_address()),
                        F::I32(1),
                    ],
                )?;
            }
        }
        Ok(v)
    }
    pub(super) fn finite_tail(&self, v: &mut Vec<FullCommand>, x: u64, n: usize, slot: usize) -> Result<()> {
        if slot >= TAIL_FLAGS || n == 0 || n > i32::MAX as usize {
            return Err(Error::InvalidSize);
        }
        push(
            v,
            18,
            0,
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(x),
                F::I32(n as i32),
                F::U64(self.inner.address(27)? + (slot * 4) as u64),
            ],
        )
    }
    pub(super) fn q8_tail(&self, v: &mut Vec<FullCommand>, x: u64, n: usize, slot: usize) -> Result<()> {
        if slot >= TAIL_FLAGS || n == 0 || n % 32 != 0 {
            return Err(Error::InvalidSize);
        }
        push(
            v,
            18,
            1,
            [(n / 32).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(x),
                F::I32((n / 32) as i32),
                F::U64(self.inner.address(27)? + (slot * 4) as u64),
            ],
        )
    }
    pub(super) fn quant(&self, v: &mut Vec<FullCommand>, x: u64, q: u64, n: usize) -> Result<()> {
        push(
            v,
            13,
            fixed_entry(13, "head_quant")?,
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![F::U64(x), F::U64(q), F::I32(n as i32)],
        )
    }
    pub(super) fn mmvq(
        &self,
        v: &mut Vec<FullCommand>,
        w: u64,
        q: u64,
        y: u64,
        n: usize,
        out: usize,
    ) -> Result<()> {
        let (name, grid, block, _) =
            head_dispatch::head_dispatch(8, n, out, 1, NativeHeadDispatch::default())?;
        push(
            v,
            13,
            fixed_entry(13, name)?,
            grid,
            block,
            0,
            vec![
                F::U64(w),
                F::U64(q),
                F::U64(y),
                F::I32(n as i32),
                F::I32(out as i32),
            ],
        )
    }
    pub(super) fn mmvf(
        &self,
        v: &mut Vec<FullCommand>,
        x: u64,
        w: u64,
        y: u64,
        n: usize,
        out: usize,
    ) -> Result<()> {
        let b = mmvf_block(n);
        push(
            v,
            6,
            (b / 32 - 1) as usize,
            [out as u32, 1, 1],
            [b, 1, 1],
            0,
            vec![F::U64(x), F::U64(w), F::U64(y), F::I32(n as i32)],
        )
    }
    pub(super) fn mlp_gr(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        bo: u64,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let w = &self.inner.weights.roles;
        let wa = |i: usize| {
            w[i].handle
                .ok_or(Error::ContextPoisoned)
                .map(|h| h.qwen_address())
        };
        let s = p.scalar;
        let xn = s.address(7, s.max_t * 40960)?;
        let mut words = Box::new([0u64; 114]);
        let a = &mut words[..14];
        a[0] = p.r;
        a[1] = p.r;
        a[2] = 1;
        a[3] = bo;
        a[4] = p.inj;
        a[5] = wa(3)?;
        a[6] = wa(4)?;
        a[7] = wa(5)?;
        a[8] = wa(6)?;
        a[9] = u64::from(1e-6f32.to_bits());
        a[10] = s.address(8, s.max_t * 1280)?;
        a[11] = s.address(9, s.max_t * 16)?;
        a[12] = self.inner.address(20)?;
        a[13] = p.mixed;
        words[112] = xn;
        words[113] = 1;
        let args = words;
        // Actual same GR module as prefix, stable by-value arguments. ForwardProgram
        // carries this separate scalar-module command (no reloaded module/math).

        let make = || F::GrMulti(args.clone());
        push(
            v,
            17,
            if policy.gr == OriginalMtpGrVariant::Plain {
                0
            } else {
                1
            },
            [
                1,
                if policy.gr == OriginalMtpGrVariant::Plain {
                    1
                } else {
                    4
                },
                1,
            ],
            [256, 1, 1],
            0,
            vec![make()],
        )?;
        let bytes = if policy.gr == OriginalMtpGrVariant::Staged {
            10240
        } else {
            s.plain_tile * 4
        };
        if s.shared_limit < bytes {
            return Err(Error::InvalidProjectionShape);
        }
        push(
            v,
            17,
            if policy.gr == OriginalMtpGrVariant::Staged {
                2
            } else if s.plain_tile == 1280 {
                4
            } else {
                5
            },
            [41, 1, 1],
            [256, 1, 1],
            bytes as u32,
            vec![make()],
        )?;
        push(v, 17, 3, [160, 1, 1], [256, 1, 1], 0, vec![make()])
    }
    pub(super) fn final_gr(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let a = |i| self.inner.address(i);
        let w = &self.inner.weights.roles;
        let wa = |i: usize| {
            w[i].handle
                .ok_or(Error::ContextPoisoned)
                .map(|h| h.qwen_address())
        };
        let xn = p.scalar.address(7, p.scalar.max_t * 40960)?;
        let lo = p.scalar.address(8, p.scalar.max_t * 1280)?;
        if policy.native_final_gr {
            push(
                v,
                7,
                0,
                [4, 1, 1],
                [1024, 1, 1],
                0,
                vec![
                    F::U64(p.r),
                    F::U64(wa(12)?),
                    F::U64(xn),
                    F::I32(2560),
                    F::F32(1e-6),
                ],
            )?;
            self.mmvf(v, xn, wa(13)?, lo, 10240, 320)?;
            push(
                v,
                8,
                0,
                [2, 1, 1],
                [256, 1, 1],
                0,
                vec![F::U64(lo), F::I32(320), F::F32(0.25)],
            )?;
            self.mmvf(v, lo, wa(14)?, a(25)?, 320, 10240)?;
            push(
                v,
                8,
                1,
                [10, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(xn),
                    F::U64(a(25)?),
                    F::U64(a(24)?),
                    F::I32(2560),
                    F::I32(4),
                    F::F32(0.25),
                ],
            )?;
        } else {
            let fp = policy.fp32_final_gr;
            push(
                v,
                9,
                if fp { 1 } else { 2 },
                [4, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(p.r),
                    F::U64(wa(12)?),
                    F::F32(1e-6),
                    F::I32(2560),
                    F::U64(xn),
                    F::U64(a(25)?),
                ],
            )?;
            push(
                v,
                9,
                if fp { 3 } else { 4 },
                [320, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(if fp { xn } else { a(25)? }),
                    F::U64(wa(13)?),
                    F::I32(10240),
                    F::I32(320),
                    F::I32(4),
                    F::U64(if fp { lo } else { a(26)? }),
                ],
            )?;
            push(
                v,
                9,
                if fp { 5 } else { 6 },
                [1280, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(if fp { lo } else { a(26)? }),
                    F::U64(wa(14)?),
                    F::U64(xn),
                    F::I32(10240),
                    F::I32(320),
                    F::U64(a(25)?),
                ],
            )?;
            push(
                v,
                9,
                7,
                [10, 1, 1],
                [256, 1, 1],
                0,
                vec![F::U64(a(25)?), F::I32(2560), F::I32(4), F::U64(a(24)?)],
            )?;
        }
        Ok(())
    }
}
