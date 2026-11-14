//! The mixture-of-experts half of a layer: routing, tokens grouped by expert so each expert is read once, the
//! gate+up region, the activation and the down region.

use super::forward_pass::Pass;
use super::{Act, Arc, Bias, Layer, MatvecJob, Model, ModelError, SWIGLU_ALPHA, SWIGLU_LIMIT, State, ops};

/// The quantized activation of every token and the experts (with weights) its router picked.
type Routed = (Vec<Arc<Act>>, Vec<Vec<(usize, f32)>>);

/// How the (token, slot) picks of a batch fall on the experts.
struct Routing {
    /// (token, slot) pairs routed to each expert.
    per_expert: Vec<Vec<(usize, usize)>>,
    /// Each pair's index within its expert, `[token][slot]`.
    index_in_expert: Vec<Vec<usize>>,
    /// The experts with at least one token, ascending.
    active: Vec<usize>,
}

impl Routing {
    fn group(chosen: &[Vec<(usize, f32)>], n_expert: usize, n_expert_used: usize) -> Self {
        let mut per_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_expert];
        let mut index_in_expert = vec![vec![0usize; n_expert_used]; chosen.len()];
        for (t, picks) in chosen.iter().enumerate() {
            for (slot, (ex, _)) in picks.iter().enumerate() {
                index_in_expert[t][slot] = per_expert[*ex].len();
                per_expert[*ex].push((t, slot));
            }
        }
        let active: Vec<usize> = (0..n_expert).filter(|ex| !per_expert[*ex].is_empty()).collect();
        Self {
            per_expert,
            index_in_expert,
            active,
        }
    }
}

impl Model {
    /// Mixture of experts of layer `l` for the whole batch, added into `xs`.
    pub(super) fn moe_block(
        &self,
        state: &mut State,
        l: usize,
        xs: &mut [Vec<f32>],
        pass: &mut Pass,
    ) -> Result<(), ModelError> {
        let layer = &self.layers[l];
        // --- mixture of experts: tokens are grouped by expert so each expert is read once ---
        let (hqs, chosen) = self.route_tokens(layer, xs, pass)?;
        let routing = Routing::group(&chosen, self.config.n_expert, self.config.n_expert_used);
        state.profile.experts_read += routing.active.len() as u64;
        // region 3: gate and up of every active expert, for the tokens routed to it
        let jobs = self.gate_up_jobs(layer, &routing, &hqs);
        state.profile.router += pass.lap();
        let gu = self.run_region(jobs)?;
        state.profile.gateup_region += pass.lap();
        // activation per (expert, token), then region 4: all down projections
        let down_jobs = self.down_jobs(layer, &routing, &gu)?;
        state.profile.activation += pass.lap();
        let downs = self.run_region(down_jobs)?;
        self.combine_experts(xs, &chosen, &routing, &downs);
        state.profile.down_region += pass.lap();
        Ok(())
    }

    /// The quantized normalised activation of every token and the experts its router picked (with weights).
    fn route_tokens(
        &self,
        layer: &Layer,
        xs: &[Vec<f32>],
        pass: &mut Pass,
    ) -> Result<Routed, ModelError> {
        let c = &self.config;
        let mut hqs = Vec::with_capacity(pass.n);
        let mut chosen: Vec<Vec<(usize, f32)>> = Vec::with_capacity(pass.n);
        let router_rows = leleka_cpu_kernels::RowsShape { stride: c.n_embd, n: c.n_expert };
        for x in xs {
            ops::rms_norm(x, &layer.post_norm, c.rms_eps, &mut pass.h);
            let mut logits = vec![0.0f32; c.n_expert];
            self.dispatch
                .rows_dot(&pass.h, &layer.router_w, router_rows, &mut logits)
                .map_err(|err| ModelError::Invalid(format!("router kernel: {err}")))?;
            for (slot, bias) in logits.iter_mut().zip(&layer.router_b) {
                *slot += bias;
            }
            chosen.push(ops::route_top_k(&logits, c.n_expert_used));
            hqs.push(self.quantize(&pass.h)?);
        }
        Ok((hqs, chosen))
    }

    /// Gate and up products of every active expert, for the tokens routed to it.
    fn gate_up_jobs(&self, layer: &Layer, routing: &Routing, hqs: &[Arc<Act>]) -> Vec<MatvecJob> {
        let n_ff = self.config.n_ff;
        let mut jobs = Vec::new();
        for ex in &routing.active {
            let acts: Vec<Arc<Act>> = routing.per_expert[*ex].iter().map(|(t, _)| hqs[*t].clone()).collect();
            for (m, b) in [(&layer.gate, &layer.gate_b), (&layer.up, &layer.up_b)] {
                jobs.push(MatvecJob {
                    matrix: m.clone(),
                    first_row: ex * n_ff,
                    rows: n_ff,
                    acts: acts.clone(),
                    bias: Some(Bias {
                        data: b.clone(),
                        offset: ex * n_ff,
                    }),
                });
            }
        }
        jobs
    }

    /// The down projection of every active expert, fed by the activation of its gate and up products.
    fn down_jobs(&self, layer: &Layer, routing: &Routing, gu: &[Vec<f32>]) -> Result<Vec<MatvecJob>, ModelError> {
        let e = self.config.n_embd;
        let mut down_jobs = Vec::new();
        for (i, ex) in routing.active.iter().enumerate() {
            let na = routing.per_expert[*ex].len();
            let acts = self.expert_activations(&gu[2 * i], &gu[2 * i + 1], na)?;
            down_jobs.push(MatvecJob {
                matrix: layer.down.clone(),
                first_row: ex * e,
                rows: e,
                acts,
                bias: Some(Bias {
                    data: layer.down_b.clone(),
                    offset: ex * e,
                }),
            });
        }
        Ok(down_jobs)
    }

    /// The quantized activation of each of the `na` tokens of one expert, from its `[row][token]` products.
    fn expert_activations(&self, gate: &[f32], up: &[f32], na: usize) -> Result<Vec<Arc<Act>>, ModelError> {
        let n_ff = self.config.n_ff;
        let mut acts = Vec::with_capacity(na);
        let mut act = vec![0.0f32; n_ff];
        for a in 0..na {
            // the products come out as [row][token]: with one token the columns are contiguous
            let kernel = |g: &[f32], u: &[f32], out: &mut [f32]| {
                self.dispatch
                    .swiglu_oai(
                        g,
                        u,
                        leleka_cpu_kernels::SwigluOaiParams {
                            alpha: SWIGLU_ALPHA,
                            limit: SWIGLU_LIMIT,
                        },
                        out,
                    )
                    .map_err(|err| ModelError::Invalid(format!("activation kernel: {err}")))
            };
            if na == 1 {
                kernel(gate, up, &mut act)?;
            } else {
                let g: Vec<f32> = (0..n_ff).map(|r| gate[r * na + a]).collect();
                let u: Vec<f32> = (0..n_ff).map(|r| up[r * na + a]).collect();
                kernel(&g, &u, &mut act)?;
            }
            acts.push(self.quantize(&act)?);
        }
        Ok(acts)
    }

    /// Add each token's weighted expert outputs into the residual stream.
    fn combine_experts(
        &self,
        xs: &mut [Vec<f32>],
        chosen: &[Vec<(usize, f32)>],
        routing: &Routing,
        downs: &[Vec<f32>],
    ) {
        let e = self.config.n_embd;
        let mut active_slot = vec![usize::MAX; self.config.n_expert];
        for (i, ex) in routing.active.iter().enumerate() {
            active_slot[*ex] = i;
        }
        for (t, x) in xs.iter_mut().enumerate() {
            let mut moe = vec![0.0f32; e];
            for (slot, (ex, weight)) in chosen[t].iter().enumerate() {
                let down = &downs[active_slot[*ex]];
                let na = routing.per_expert[*ex].len();
                let a = routing.index_in_expert[t][slot];
                for (r, m) in moe.iter_mut().enumerate() {
                    *m += weight * down[r * na + a];
                }
            }
            for (xi, m) in x.iter_mut().zip(&moe) {
                *xi += m;
            }
        }
    }
}
