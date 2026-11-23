//! Planner of the layer-1 PLE (per-layer embedding) block, one launch list per window row, and the GR binding that
//! validates and hands out the device addresses of the hyper-connection halves, the head and the PLE buffers.

use super::{
    A, ArenaMap, Bf16GemvExtents, Context, D, DeviceBuffer, Error, GrWindow, HC, HC_DOWN_BYTES, HC_INJECT_BYTES,
    HC_NORM_BYTES, HC_UP_BYTES, HcAddrs, HcHalf, HcHalfBuffers, HcLayerBuffers, HcOutputBuffers, HeadAddrs, LAYERS,
    Launch, LaunchExtent, MmvqExtents, N, NativeWeight, OriginalVerifyGeometry, OriginalVerifyGrBinding, PLE_BATCH,
    PLE_CONV_BYTES, PLE_HISTORY_BYTES, PLE_KEY_BF16_BYTES, PLE_NORM_BYTES, PLE_SCRATCH_BYTES, PLE_VALUE_BYTES,
    PleAddrs, PleBuffers, PleConfig, PleKey, PleKeyBuffer, Result, Rows, SCRATCH_CONV, SCRATCH_GATE, SCRATCH_GATED,
    SCRATCH_KEY, SCRATCH_NORM, SCRATCH_QUERY, SCRATCH_VALUE, StridedRows, THREADS, admit, check_geometry, check_rows,
    handle, native_head_row_bytes, plan_bf16_gemv, plan_mmvq, plan_quantize_q8_1, q8_1_row_bytes, refuse, row_span,
    write_row,
};

// ------------------------------------------------------------------------------------------------
// ple_layer1
// ------------------------------------------------------------------------------------------------

/// One window row of the layer-1 PLE block (`for t in [tb, te)` of `pre(1, group)`), WITHOUT the
/// trailing `copy_from_mapped(hist_snap_ + t*HS, ss.ple.hist, HS)`: the caller records that with
/// `OriginalVerifyGdnJournal::capture_ple_snapshot(t)` after submitting this row, so each row's
/// snapshot sees that row's history.
///
/// Order: `gr_write(Rt, bo, inj2 -> Rt)` (the pending layer-0 write), then `ple_block(ple_+t*N, Rt,
/// hist, w, po{normalized, result=Rt})`: key projection (BF16 MMVF, or q8_1 + MMVQ for a native
/// Q2_0 / IQ3_XXS / IQ4_XS / Q8_0 key), value projection (BF16 MMVF), `native_ple_postops`
/// (rms of the key, rms of the hidden, gate, broadcast, rms of the gated, conv + residual into
/// `Rt`), then `ple_history_advance(hist, normalized)`.
///
/// The Original copies `normalized` out of the workspace (a device-to-device memcpy node) and then
/// shifts the history with `history_advance_kernel`; here `ple_history(T = 1)` reads `normalized`
/// from the workspace and performs the identical shift-and-append (pure data movement, same
/// 40x256 launch), so the memcpy node is not recorded. `native_ple_postops_batch`'s kernels at
/// `T = 1` have the single-token kernels' launch geometry and per-element arithmetic.
pub(crate) fn plan_ple_row(window: GrWindow<'_>, ple: &PleConfig, a: &PleAddrs, row: usize) -> Result<Vec<Launch>> {
    let GrWindow { arena, geo, cfg } = window;
    check_ple_row(geo, ple, row)?;
    let mut out = Vec::with_capacity(14);
    out.push(write_row(arena, cfg, row, "ple_layer1")?);

    let r = row_span(arena, "R", row, D * 4)?;
    let emb = row_span(arena, "ple", row, N * 4)?;
    let scratch = PleScratch::at(a.scratch);

    plan_ple_key(arena, ple, a, emb, &mut out)?;
    // value = ple_value @ emb
    out.push(plan_bf16_gemv(
        StridedRows::new(emb, N),
        a.value,
        StridedRows::new(scratch.value, N),
        Bf16GemvExtents::new(N, N, 1),
    )?);
    out.extend(plan_ple_postops(a, r, &scratch)?);
    Ok(out)
}

fn check_ple_row(geo: &OriginalVerifyGeometry, ple: &PleConfig, row: usize) -> Result<()> {
    check_geometry(geo)?;
    if row >= geo.max_t {
        return Err(Error::InvalidQwenShape);
    }
    if !(ple.native_value_bf16 && ple.native_postops) {
        return Err(refuse("ple_layer1"));
    }
    Ok(())
}

/// The `ple_block` workspace addresses carved from the scratch base.
struct PleScratch {
    key: u64,
    query: u64,
    norm: u64,
    gated: u64,
    conv: u64,
    value: u64,
    gate: u64,
}

impl PleScratch {
    fn at(base: u64) -> Self {
        Self {
            key: base + SCRATCH_KEY,
            query: base + SCRATCH_QUERY,
            norm: base + SCRATCH_NORM,
            gated: base + SCRATCH_GATED,
            conv: base + SCRATCH_CONV,
            value: base + SCRATCH_VALUE,
            gate: base + SCRATCH_GATE,
        }
    }
}

/// key = ple_key @ emb (BF16 MMVF, or q8_1 quantize + MMVQ for a native key).
fn plan_ple_key(
    arena: &(impl ArenaMap + ?Sized),
    ple: &PleConfig,
    a: &PleAddrs,
    emb: u64,
    out: &mut Vec<Launch>,
) -> Result<()> {
    let key = PleScratch::at(a.scratch).key;
    match a.key {
        PleKey::Bf16(w) => out.push(plan_bf16_gemv(
            StridedRows::new(emb, N),
            w,
            StridedRows::new(key, D),
            Bf16GemvExtents::new(N, D, 1),
        )?),
        PleKey::Native { ty, data } => {
            if !matches!(ty, 42 | 18 | 23 | 8) {
                return Err(Error::UnsupportedQwenOperation);
            }
            let q8 = arena.span("xq", 0, q8_1_row_bytes(N))?;
            out.push(plan_quantize_q8_1(emb, q8, N, 1)?);
            out.push(plan_mmvq(&NativeWeight { ty, data }, q8, key, MmvqExtents::new(N, D, 1), ple.dispatch)?);
        }
    }
    Ok(())
}

fn ple_rms(input: u64, gamma: u64, output: u64) -> Result<Launch> {
    let args = vec![A::P(input), A::P(gamma), A::P(output)];
    Launch::new(&PLE_BATCH, "ple_rms", LaunchExtent::new([HC as u32, 1, 1], [1024, 1, 1], 0), args)
}

/// native_ple_postops(d_key, hidden, d_value, hist, w, {key=d_query, query=d_norm, gate=d_gate,
///                    gated=d_gated, normalized=d_norm, conv=d_conv, result=hidden}), then `ple_history_advance`.
fn plan_ple_postops(a: &PleAddrs, r: u64, s: &PleScratch) -> Result<[Launch; 7]> {
    let rms_key = ple_rms(s.key, a.norm_key, s.query)?;
    let rms_hidden = ple_rms(r, a.norm_query, s.norm)?;
    let gate_args = vec![A::P(s.query), A::P(s.norm), A::P(s.gate), A::F32(1.0f32 / (N as f32).sqrt())];
    let gate = Launch::new(&PLE_BATCH, "ple_gate", LaunchExtent::new([HC as u32, 1, 1], [512, 1, 1], 0), gate_args)?;
    let blocks = (D as u32) / THREADS;
    let broadcast_args = vec![A::P(s.value), A::P(s.gate), A::P(s.gated), A::I32(1)];
    let broadcast = Launch::new(
        &PLE_BATCH,
        "ple_broadcast",
        LaunchExtent::new([blocks, 1, 1], [THREADS, 1, 1], 0),
        broadcast_args,
    )?;
    let rms_gated = ple_rms(s.gated, a.norm_conv, s.norm)?;
    let conv_args =
        vec![A::P(a.history), A::P(s.norm), A::P(a.conv1d), A::P(r), A::P(s.gated), A::P(s.conv), A::I32(1)];
    let conv = Launch::new(&PLE_BATCH, "ple_conv", LaunchExtent::new([blocks, 1, 1], [THREADS, 1, 1], 0), conv_args)?;
    // ple_history_advance(hist, normalized)
    let history_args = vec![A::P(a.history), A::P(s.norm), A::I32(1)];
    let history =
        Launch::new(&PLE_BATCH, "ple_history", LaunchExtent::new([blocks, 1, 1], [THREADS, 1, 1], 0), history_args)?;
    Ok([rms_key, rms_hidden, gate, broadcast, rms_gated, conv, history])
}

/// `pre(1, group)`'s PLE loop for the rows `[tb, te)`: one `(row, launches)` entry per row, to be
/// submitted in order, each followed by `capture_ple_snapshot(row)`.
pub(crate) fn plan_ple_layer1(
    window: GrWindow<'_>,
    ple: &PleConfig,
    a: &PleAddrs,
    rows: Rows,
) -> Result<Vec<(usize, Vec<Launch>)>> {
    check_rows(window.geo, rows)?;
    (rows.begin..rows.end).map(|t| Ok((t, plan_ple_row(window, ple, a, t)?))).collect()
}
impl<'ctx> OriginalVerifyGrBinding<'ctx> {
    pub fn new(
        context: &'ctx Context<'ctx>,
        layers: Vec<HcLayerBuffers<'ctx>>,
        output: HcOutputBuffers<'ctx>,
        ple: Option<PleBuffers<'ctx>>,
    ) -> Result<Self> {
        if layers.len() != LAYERS {
            return Err(Error::InvalidQwenShape);
        }
        let binding = Self { context, layers, output, ple };
        // fail early: every address is validated once here and again when it is used
        for layer in 0..LAYERS {
            binding.half_addrs(layer, HcHalf::Attention)?;
            binding.half_addrs(layer, HcHalf::Ffn)?;
        }
        binding.head_addrs()?;
        if binding.ple.is_some() {
            binding.ple_addrs()?;
        }
        Ok(binding)
    }
    pub(super) fn half(&self, layer: usize, half: HcHalf) -> Result<&HcHalfBuffers<'ctx>> {
        let l = self.layers.get(layer).ok_or(Error::InvalidQwenShape)?;
        Ok(match half {
            HcHalf::Attention => &l.attention,
            HcHalf::Ffn => &l.ffn,
        })
    }
    /// `hc_attn_*` / `hc_ffn_*` of `layer`.
    pub(crate) fn half_addrs(&self, layer: usize, half: HcHalf) -> Result<HcAddrs> {
        let h = self.half(layer, half)?;
        let c = self.context;
        Ok(HcAddrs {
            norm: admit(c, &h.norm, HC_NORM_BYTES)?,
            down: admit(c, &h.down, HC_DOWN_BYTES)?,
            up: admit(c, &h.up, HC_UP_BYTES)?,
            inject: admit(c, &h.inject, HC_INJECT_BYTES)?,
        })
    }
    pub(crate) fn head_addrs(&self) -> Result<HeadAddrs> {
        let c = self.context;
        Ok(HeadAddrs {
            norm: admit(c, &self.output.norm, HC_NORM_BYTES)?,
            down: admit(c, &self.output.down, HC_DOWN_BYTES)?,
            up: admit(c, &self.output.up, HC_UP_BYTES)?,
        })
    }
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }
    fn ple_key_addr(&self, key: &PleKeyBuffer<'ctx>) -> Result<PleKey> {
        let c = self.context;
        Ok(match key {
            PleKeyBuffer::Bf16(b) => PleKey::Bf16(admit(c, b, PLE_KEY_BF16_BYTES)?),
            PleKeyBuffer::Native { ty, data } => {
                if !matches!(ty, 42 | 18 | 23 | 8) {
                    return Err(Error::UnsupportedQwenOperation);
                }
                let bytes = native_head_row_bytes(*ty, N)?.checked_mul(D).ok_or(Error::InvalidSize)?;
                PleKey::Native { ty: *ty, data: admit(c, data, bytes)? }
            }
        })
    }
    fn ple_scratch_addr(&self, scratch: &DeviceBuffer<'ctx>) -> Result<u64> {
        if !std::ptr::eq(self.context, scratch.context) {
            return Err(Error::ContextMismatch);
        }
        if scratch.len() < PLE_SCRATCH_BYTES {
            return Err(Error::ShapeMismatch { expected: PLE_SCRATCH_BYTES, actual: scratch.len() });
        }
        let scratch_handle = handle(scratch)?;
        scratch_handle.validate_projection_extent(PLE_SCRATCH_BYTES, 4)?;
        Ok(scratch_handle.qwen_address())
    }
    pub(crate) fn ple_addrs(&self) -> Result<PleAddrs> {
        let p = self.ple.as_ref().ok_or(Error::InvalidQwenShape)?;
        let c = self.context;
        let key = self.ple_key_addr(&p.key)?;
        let scratch = self.ple_scratch_addr(&p.scratch)?;
        Ok(PleAddrs {
            key,
            value: admit(c, &p.value, PLE_VALUE_BYTES)?,
            norm_key: admit(c, &p.norm_key, PLE_NORM_BYTES)?,
            norm_query: admit(c, &p.norm_query, PLE_NORM_BYTES)?,
            norm_conv: admit(c, &p.norm_conv, PLE_NORM_BYTES)?,
            conv1d: admit(c, &p.conv1d, PLE_CONV_BYTES)?,
            scratch,
            history: admit(c, &p.history, PLE_HISTORY_BYTES)?,
        })
    }
}
