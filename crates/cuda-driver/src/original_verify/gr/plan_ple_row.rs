//! Planner of the layer-1 PLE (per-layer embedding) block, one launch list per window row, and the GR binding that
//! validates and hands out the device addresses of the hyper-connection halves, the head and the PLE buffers.

use super::{
    A, ArenaMap, Bf16GemvExtents, Context, DeviceBuffer, Error, GrWindow, HC, HcAddrs, HcHalf, HcHalfBuffers,
    HcLayerBuffers, HcOutputBuffers, HeadAddrs, Launch, LaunchExtent, MmvqExtents, NativeWeight, OriginalHcShape,
    OriginalVerifyGeometry, OriginalVerifyGrBinding, PLE_BATCH, PleAddrs, PleBuffers, PleConfig, PleKey, PleKeyBuffer,
    Result, Rows, StridedRows, THREADS, admit, check_geometry, check_rows, handle, native_head_row_bytes,
    plan_bf16_gemv, plan_mmvq, plan_quantize_q8_1, q8_1_row_bytes, refuse, row_span, write_row,
};
use super::hc_shape::PleScratch;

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
/// `hc * n_embd / 256` blocks of 256), so the memcpy node is not recorded. `native_ple_postops_batch`'s kernels at
/// `T = 1` have the single-token kernels' launch geometry and per-element arithmetic.
pub(crate) fn plan_ple_row(window: GrWindow<'_>, ple: &PleConfig, a: &PleAddrs, row: usize) -> Result<Vec<Launch>> {
    let GrWindow { arena, geo, cfg } = window;
    check_ple_row(geo, ple, row)?;
    let mut out = Vec::with_capacity(14);
    out.push(write_row(arena, cfg, row, "ple_layer1")?);

    let shape = cfg.shape;
    let (n, d) = (shape.n(), shape.d());
    let r = row_span(arena, "R", row, d * 4)?;
    let emb = row_span(arena, "ple", row, n * 4)?;
    let scratch = shape.ple_scratch(a.scratch);

    plan_ple_key(arena, ple, a, KeyRow { shape, emb }, &mut out)?;
    // value = ple_value @ emb
    out.push(plan_bf16_gemv(
        StridedRows::new(emb, n),
        a.value,
        StridedRows::new(scratch.value, n),
        Bf16GemvExtents::new(n, n, 1),
    )?);
    out.extend(plan_ple_postops(shape, a, r, &scratch)?);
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

/// The embedding row the key projection reads.
#[derive(Clone, Copy)]
struct KeyRow {
    shape: OriginalHcShape,
    emb: u64,
}

/// key = ple_key @ emb (BF16 MMVF, or q8_1 quantize + MMVQ for a native key).
fn plan_ple_key(
    arena: &(impl ArenaMap + ?Sized),
    ple: &PleConfig,
    a: &PleAddrs,
    row: KeyRow,
    out: &mut Vec<Launch>,
) -> Result<()> {
    let (n, d, emb) = (row.shape.n(), row.shape.d(), row.emb);
    let key = row.shape.ple_scratch(a.scratch).key;
    match a.key {
        PleKey::Bf16(w) => out.push(plan_bf16_gemv(
            StridedRows::new(emb, n),
            w,
            StridedRows::new(key, d),
            Bf16GemvExtents::new(n, d, 1),
        )?),
        PleKey::Native { ty, data } => {
            if !matches!(ty, 42 | 18 | 23 | 8) {
                return Err(Error::UnsupportedQwenOperation);
            }
            let q8 = arena.span("xq", 0, q8_1_row_bytes(n))?;
            out.push(plan_quantize_q8_1(emb, q8, n, 1)?);
            out.push(plan_mmvq(&NativeWeight { ty, data }, q8, key, MmvqExtents::new(n, d, 1), ple.dispatch)?);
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
fn plan_ple_postops(shape: OriginalHcShape, a: &PleAddrs, r: u64, s: &PleScratch) -> Result<[Launch; 7]> {
    let rms_key = ple_rms(s.key, a.norm_key, s.query)?;
    let rms_hidden = ple_rms(r, a.norm_query, s.norm)?;
    let gate_args = vec![A::P(s.query), A::P(s.norm), A::P(s.gate), A::F32(1.0f32 / (shape.n() as f32).sqrt())];
    let gate = Launch::new(&PLE_BATCH, "ple_gate", LaunchExtent::new([HC as u32, 1, 1], [512, 1, 1], 0), gate_args)?;
    let blocks = (shape.d() as u32) / THREADS;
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
        let dims = context.dims();
        if layers.len() != dims.layers {
            return Err(Error::InvalidQwenShape);
        }
        let shape = OriginalHcShape::of(dims)?;
        let binding = Self { context, shape, layers, output, ple };
        // fail early: every address is validated once here and again when it is used
        for layer in 0..dims.layers {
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
            norm: admit(c, &h.norm, self.shape.norm_bytes())?,
            down: admit(c, &h.down, self.shape.down_bytes())?,
            up: admit(c, &h.up, self.shape.up_bytes())?,
            inject: admit(c, &h.inject, self.shape.inject_bytes())?,
        })
    }
    pub(crate) fn head_addrs(&self) -> Result<HeadAddrs> {
        let c = self.context;
        Ok(HeadAddrs {
            norm: admit(c, &self.output.norm, self.shape.norm_bytes())?,
            down: admit(c, &self.output.down, self.shape.down_bytes())?,
            up: admit(c, &self.output.up, self.shape.up_bytes())?,
        })
    }
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }
    fn ple_key_addr(&self, key: &PleKeyBuffer<'ctx>) -> Result<PleKey> {
        let c = self.context;
        Ok(match key {
            PleKeyBuffer::Bf16(b) => PleKey::Bf16(admit(c, b, self.shape.ple_key_bf16_bytes())?),
            PleKeyBuffer::Native { ty, data } => {
                if !matches!(ty, 42 | 18 | 23 | 8) {
                    return Err(Error::UnsupportedQwenOperation);
                }
                let row_bytes = native_head_row_bytes(*ty, self.shape.n())?;
                let bytes = row_bytes.checked_mul(self.shape.d()).ok_or(Error::InvalidSize)?;
                PleKey::Native { ty: *ty, data: admit(c, data, bytes)? }
            }
        })
    }
    fn ple_scratch_addr(&self, scratch: &DeviceBuffer<'ctx>) -> Result<u64> {
        if !std::ptr::eq(self.context, scratch.context) {
            return Err(Error::ContextMismatch);
        }
        let bytes = self.shape.ple_scratch_bytes();
        if scratch.len() < bytes {
            return Err(Error::ShapeMismatch { expected: bytes, actual: scratch.len() });
        }
        let scratch_handle = handle(scratch)?;
        scratch_handle.validate_projection_extent(bytes, 4)?;
        Ok(scratch_handle.qwen_address())
    }
    pub(crate) fn ple_addrs(&self) -> Result<PleAddrs> {
        let p = self.ple.as_ref().ok_or(Error::InvalidQwenShape)?;
        let c = self.context;
        let key = self.ple_key_addr(&p.key)?;
        let scratch = self.ple_scratch_addr(&p.scratch)?;
        Ok(PleAddrs {
            key,
            value: admit(c, &p.value, self.shape.ple_value_bytes())?,
            norm_key: admit(c, &p.norm_key, self.shape.ple_norm_bytes())?,
            norm_query: admit(c, &p.norm_query, self.shape.ple_norm_bytes())?,
            norm_conv: admit(c, &p.norm_conv, self.shape.ple_norm_bytes())?,
            conv1d: admit(c, &p.conv1d, self.shape.ple_conv_bytes())?,
            scratch,
            history: admit(c, &p.history, self.shape.ple_history_bytes())?,
        })
    }
}
