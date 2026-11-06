//! The window aggregates of the synthetic verifier: one per window width plus the commit graph.
use super::*;

impl<'a, 'ctx> Rig<'a, 'ctx> {
    /// One aggregate per window width plus the commit graph (the last one).
    pub(super) fn windows<'w>(
        &'w self,
        verifier: &Verifier<'w, 'ctx>,
        canonical: &mut OriginalVerifyCanonicalGdn<'ctx>,
        qsa_journal: &Rc<OriginalVerifyQsaJournal<'w, 'ctx>>,
    ) -> Option<Vec<Option<OriginalVerifyWindowResources<'w, 'ctx>>>> {
        let mut windows = Vec::new();
        for t in 1..=self.max_t + 1 {
            let window_t = if t <= self.max_t { t } else { self.max_t };
            let w = self.base_window(window_t, verifier, canonical, qsa_journal)?;
            let w = self.with_projections(w)?;
            let w = self.with_gr(w)?;
            let w = self.with_qsa(w)?;
            windows.push(Some(self.with_moe(w)?));
        }
        Some(windows)
    }
    fn gdn_weights(&self) -> [OriginalVerifyGdnWeights<'_, 'ctx>; 36] {
        let gdn = &self.w.gdn;
        std::array::from_fn(|_| OriginalVerifyGdnWeights {
            conv: &gdn.conv,
            alpha: &gdn.alpha,
            beta: &gdn.beta,
            dt: &gdn.dt,
            a: &gdn.a,
            norm: &gdn.norm,
        })
    }
    /// The GDN journal, the head and embedding rows and the layout.
    fn base_window<'w>(
        &'w self,
        window_t: usize,
        verifier: &Verifier<'w, 'ctx>,
        canonical: &mut OriginalVerifyCanonicalGdn<'ctx>,
        qsa_journal: &Rc<OriginalVerifyQsaJournal<'w, 'ctx>>,
    ) -> Option<OriginalVerifyWindowResources<'w, 'ctx>> {
        let context = self.context;
        let gdn_weights = self.gdn_weights();
        let bank = step!("verifier.bank()", verifier.bank())?;
        let journal = step!(
            format!("gdn_journal(t={window_t})"),
            bank.gdn_journal(canonical, gdn_weights, Some(&self.w.ple.history))
        )?;
        let head_rows = step!(format!("head.rows({window_t})"), self.parts.head.rows(window_t))?;
        let resources = step!(
            format!("OriginalVerifyResources::new(t={window_t})"),
            OriginalVerifyResources::new(context, journal, Rc::clone(qsa_journal), head_rows)
        )?;
        let embed_rows = step!(format!("embed.rows({window_t})"), self.parts.embed.rows(window_t))?;
        step!(
            format!("OriginalVerifyWindowResources::new(t={window_t})"),
            OriginalVerifyWindowResources::new(context, resources, embed_rows, self.parts.layout.clone(), window_t)
        )
    }
    fn gdn_proj(&self) -> Vec<OriginalVerifyGdnProjections<'_, 'ctx>> {
        let (proj, bufs) = (self.proj, &self.w.proj);
        (0..36)
            .map(|_| OriginalVerifyGdnProjections {
                qkv: OriginalVerifyNativeMatrix { kind: proj[0], buffer: &bufs[0] },
                gate: OriginalVerifyNativeMatrix { kind: proj[1], buffer: &bufs[1] },
                out: OriginalVerifyNativeMatrix { kind: proj[2], buffer: &bufs[2] },
            })
            .collect::<Vec<_>>()
    }
    fn qsa_proj(&self) -> Vec<OriginalVerifyQsaProjections<'_, 'ctx>> {
        let (proj, bufs) = (self.proj, &self.w.proj);
        (0..12)
            .map(|_| OriginalVerifyQsaProjections {
                k: OriginalVerifyNativeMatrix { kind: proj[3], buffer: &bufs[3] },
                v: OriginalVerifyNativeMatrix { kind: proj[4], buffer: &bufs[4] },
                q: OriginalVerifyNativeMatrix { kind: proj[5], buffer: &bufs[5] },
                out: OriginalVerifyNativeMatrix { kind: proj[6], buffer: &bufs[6] },
            })
            .collect::<Vec<_>>()
    }
    fn with_projections<'w>(
        &'w self,
        w: OriginalVerifyWindowResources<'w, 'ctx>,
    ) -> Option<OriginalVerifyWindowResources<'w, 'ctx>> {
        step!(
            "with_projections",
            OriginalVerifyProjBinding::new(self.context, &self.parts.g, self.gdn_proj(), self.qsa_proj())
                .and_then(|p| w.with_projections(p))
        )
    }
    fn half(&self) -> HcHalfBuffers<'_, 'ctx> {
        let hc = &self.w.hc;
        HcHalfBuffers { norm: &hc.norm, down: &hc.down, up: &hc.up, inject: &hc.inject }
    }
    fn with_gr<'w>(
        &'w self,
        w: OriginalVerifyWindowResources<'w, 'ctx>,
    ) -> Option<OriginalVerifyWindowResources<'w, 'ctx>> {
        let (hc, ple) = (&self.w.hc, &self.w.ple);
        let layers: Vec<_> = (0..48).map(|_| HcLayerBuffers { attention: self.half(), ffn: self.half() }).collect();
        let output = HcOutputBuffers { norm: &hc.norm, down: &hc.down, up: &hc.up };
        let ple = PleBuffers {
            key: PleKeyBuffer::Bf16(&ple.key),
            value: &ple.value,
            norm_key: &ple.norm_key,
            norm_query: &ple.norm_query,
            norm_conv: &ple.norm_conv,
            conv1d: &ple.conv1d,
            scratch: &ple.scratch,
            history: &ple.history,
        };
        step!(
            "with_gr",
            OriginalVerifyGrBinding::new(self.context, layers, output, Some(ple)).and_then(|b| w.with_gr(b))
        )
    }
    fn with_qsa<'w>(
        &'w self,
        w: OriginalVerifyWindowResources<'w, 'ctx>,
    ) -> Option<OriginalVerifyWindowResources<'w, 'ctx>> {
        let qsa = &self.w.qsa;
        let qsa_layers: [OriginalVerifyQsaLayerWeights<'_, 'ctx>; 12] =
            std::array::from_fn(|i| OriginalVerifyQsaLayerWeights {
                attn_q_norm: &qsa[i][0],
                attn_k_norm: &qsa[i][1],
                index_q_norm: &qsa[i][2],
                index_k_proj: &qsa[i][3],
                index_q_proj: &qsa[i][4],
            });
        step!(
            "with_qsa",
            OriginalVerifyQsaBinding::new(self.context, self.parts.g, qsa_layers).and_then(|b| w.with_qsa(b))
        )
    }
    fn with_moe<'w>(
        &'w self,
        w: OriginalVerifyWindowResources<'w, 'ctx>,
    ) -> Option<OriginalVerifyWindowResources<'w, 'ctx>> {
        let (moe, shared) = (&self.w.moe, self.shared);
        let moe_layers: Vec<_> = (0..48)
            .map(|_| OriginalVerifyMoeLayerWeights {
                router: &moe.router,
                gate_inp_shexp: &moe.gate_inp,
                gate_shexp: &moe.gate,
                gate_shexp_type: shared[0],
                up_shexp: &moe.up,
                up_shexp_type: shared[1],
                down_shexp: &moe.down,
                down_shexp_type: shared[2],
            })
            .collect();
        step!(
            "with_moe",
            OriginalVerifyMoeBinding::new(self.context, &self.parts.g, moe_layers, self.parts.formats.clone())
                .and_then(|b| w.with_moe(b))
        )
    }
}
