//! MoE family setup: assets, knobs and PCIe staging copy kernel choice, the expert blob formats a window supports,
//! the MoE buffer binding with its address checks, and the small arena helpers shared by the MoE planners.

use super::{
    ArenaMap, AssetSpec, COMBINE, Context, DeviceBuffer, ELEMENT, EXPERTS, Error, ExpertBlob, HEAD_IQ_EXPERT, MoeKnobs,
    MoeLayerAddrs, NativeWeight, OriginalVerifyExpertFormats, OriginalVerifyGeometry, OriginalVerifyMoeBinding,
    OriginalVerifyMoeLayerWeights, PCIE, PCIE_FAST, PlanLayout, ROUTER, ROUTER_LEGACY, Result, Rows, S2_HITS, SHARED,
    WINDOW_LAYERS, admit, handle, native_head_row_bytes, proj,
};
use leleka_model_format::qwen4exp::TRELLIS_EXPERT_KIND;

/// `LELEKA_PCIE_KERNEL` = `k1u4|k1u8|k1u16|k2u4|k2u8|k2u16` selects an alternative staging copy kernel of the
/// copy-kernel PCIe mode (default: the sealed `verify_fetch_spans_kernel`); `LELEKA_PCIE_GRID=BLOCKSxTHREADS` its
/// launch shape (default 384x256, the Original's `48 * 8` blocks of 256).
pub(crate) fn pcie_fast_kernel() -> Option<PcieFastKernel> {
    crate::settings::PCIE_FAST_KERNEL.get()
}

/// The kernel name, grid and block of the alternative staging copy kernel.
pub(crate) type PcieFastKernel = (&'static str, [u32; 3], [u32; 3]);

/// The choice as the process environment makes it (what `settings::PCIE_FAST_KERNEL` caches).
pub(crate) fn pcie_fast_kernel_from_environment() -> Option<PcieFastKernel> {
    let name = pcie_kernel_name(crate::settings::var("LELEKA_PCIE_KERNEL").ok()?.as_str())?;
    let (blocks, threads) = pcie_grid(crate::settings::var("LELEKA_PCIE_GRID").ok());
    Some((name, [blocks, 1, 1], [threads, 1, 1]))
}

fn pcie_kernel_name(choice: &str) -> Option<&'static str> {
    Some(match choice {
        "k1u4" => "verify_fetch_spans_k1u4_kernel",
        "k1u8" => "verify_fetch_spans_k1u8_kernel",
        "k1u16" => "verify_fetch_spans_k1u16_kernel",
        "k2u4" => "verify_fetch_spans_k2u4_kernel",
        "k2u8" => "verify_fetch_spans_k2u8_kernel",
        "k2u16" => "verify_fetch_spans_k2u16_kernel",
        _ => return None,
    })
}

fn pcie_grid(value: Option<String>) -> (u32, u32) {
    value
        .and_then(|v| {
            let (b, t) = v.split_once('x')?;
            Some((b.parse::<u32>().ok()?, t.parse::<u32>().ok()?))
        })
        .filter(|&(b, t)| (1..=4096).contains(&b) && (32..=1024).contains(&t) && t % 32 == 0)
        .unwrap_or((48 * 8, 256))
}

/// Every module the MoE producers may launch from (the lead loads them all before capture).
pub(crate) fn assets() -> Vec<&'static AssetSpec> {
    vec![
        &proj::HEAD_NATIVE,
        &proj::HEAD_IQ,
        &proj::BF16,
        &ELEMENT,
        &ROUTER,
        &ROUTER_LEGACY,
        &SHARED,
        &HEAD_IQ_EXPERT,
        &S2_HITS,
        &COMBINE,
        &EXPERTS,
        &PCIE,
    ]
    .into_iter()
    .chain(pcie_fast_kernel().map(|_| &PCIE_FAST))
    .chain(super::lowbit_down::lowbit_down_assets(crate::arch_ptx::active_kernel_set()))
    .collect()
}

/// Kernels of the MoE family that need `MAX_DYNAMIC_SHARED_SIZE` raised before capture: none (the generic
/// router uses 6656 bytes, every other kernel static shared memory only).
pub(crate) fn shared_attributes(_knobs: &MoeKnobs) -> Vec<(&'static AssetSpec, &'static str, usize)> {
    Vec::new()
}
impl MoeKnobs {
    #[cfg(any(test, feature = "expert-tier-probe"))]
    pub(crate) fn mode17() -> Self {
        Self {
            native_router: true,
            native_combine: true,
            native_experts: true,
            native_bf16: true,
            native_bf16_extra: true,
            dispatch: super::NativeHeadDispatch::default(),
            gu_swiglu: false,
        }
    }
}

/// Values per block of the gate/up types `native_expert_grouped` takes (`gu_qk`), 0 for any other.
pub(super) const fn gu_qk(ty: u32) -> usize {
    match ty {
        16 | 17 | 18 | 21 | 22 | 23 | 29 | 12 | 13 | TRELLIS_EXPERT_KIND => 256,
        42 => 64,
        8 => 32,
        _ => 0,
    }
}
/// Values per block of the down types (`d_qk`), 0 for any other.
pub(super) const fn d_qk(ty: u32) -> usize {
    match ty {
        23 | 16 | 17 | 18 | 21 | 22 | TRELLIS_EXPERT_KIND => 256,
        42 => 64,
        20 | 7 | 8 => 32,
        _ => 0,
    }
}
impl ExpertBlob {
    /// The by-value 64-byte struct kernel parameter, as its eight little-endian words
    /// (`int gu_type, d_type; int64 n_embd, n_ff; size_t gu_row, d_row, up_off, down_off, bytes`).
    pub(super) fn words(&self) -> Vec<u64> {
        vec![
            u64::from(self.gu_type) | (u64::from(self.d_type) << 32),
            self.n_embd as u64,
            self.n_ff as u64,
            self.gu_row as u64,
            self.d_row as u64,
            self.up_off as u64,
            self.down_off as u64,
            self.bytes as u64,
        ]
    }
}

/// `native_expert_supported` + `native_expert_layout`.
pub(super) fn expert_blob(gu_type: u32, d_type: u32, n_embd: usize, n_ff: usize) -> Result<ExpertBlob> {
    if !expert_dims_supported((gu_qk(gu_type), d_qk(d_type)), n_embd, n_ff) {
        return Err(Error::UnsupportedQwenOperation);
    }
    let gu_row = native_head_row_bytes(gu_type, n_embd)?;
    let d_row = native_head_row_bytes(d_type, n_ff)?;
    let up_off = n_ff.checked_mul(gu_row).ok_or(Error::InvalidSize)?;
    let down_off = up_off.checked_mul(2).ok_or(Error::InvalidSize)?;
    let bytes = n_embd.checked_mul(d_row).and_then(|d| d.checked_add(down_off)).ok_or(Error::InvalidSize)?;
    Ok(ExpertBlob { gu_type, d_type, n_embd, n_ff, gu_row, d_row, up_off, down_off, bytes })
}
fn expert_dims_supported((qg, qd): (usize, usize), n_embd: usize, n_ff: usize) -> bool {
    qg != 0
        && qd != 0
        && n_embd.is_multiple_of(qg)
        && n_ff.is_multiple_of(qd)
        && n_embd.is_multiple_of(256)
        && (n_ff * n_embd).is_multiple_of(256)
}
impl OriginalVerifyExpertFormats {
    /// Every pair must be one `native_expert_grouped` has kernels for at these dimensions; anything else
    /// is refused here, before a window is recorded.
    pub fn new(formats: impl Into<Vec<(u32, u32)>>, n_embd: usize, n_ff: usize) -> Result<Self> {
        let formats = formats.into();
        if !(1..=WINDOW_LAYERS).contains(&formats.len()) {
            return Err(Error::InvalidQwenShape);
        }
        for &(gu, d) in &formats {
            expert_blob(gu, d, n_embd, n_ff)?;
        }
        Ok(Self { formats, n_embd, n_ff })
    }
    pub(crate) fn blob(&self, layer: usize) -> Result<ExpertBlob> {
        let &(gu, d) = self.formats.get(layer).ok_or(Error::InvalidQwenShape)?;
        expert_blob(gu, d, self.n_embd, self.n_ff)
    }
    /// `expert_layout().blob_bytes(l)`; the lead compares it with `OriginalVerifyExpertLayout`.
    pub fn blob_bytes(&self, layer: usize) -> Result<usize> {
        Ok(self.blob(layer)?.bytes)
    }
}
impl<'ctx> OriginalVerifyMoeBinding<'ctx> {
    pub fn new(
        context: &Context<'_>,
        geometry: &OriginalVerifyGeometry,
        layers: Vec<OriginalVerifyMoeLayerWeights<'ctx>>,
        formats: OriginalVerifyExpertFormats,
    ) -> Result<Self> {
        let (n_embd, n_ff, experts) = (geometry.n, geometry.ff, geometry.experts);
        let counted = layers.len() == geometry.layers && formats.formats.len() == geometry.layers;
        if !counted || formats.n_embd != n_embd || formats.n_ff != n_ff {
            return Err(Error::InvalidQwenShape);
        }
        let router_bytes = experts.checked_mul(n_embd).and_then(|x| x.checked_mul(2)).ok_or(Error::InvalidSize)?;
        for layer in &layers {
            admit_layer(context, layer, (n_embd, n_ff), router_bytes)?;
        }
        Ok(Self { layers, formats, n_embd, n_ff, experts })
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        for l in &self.layers {
            for b in [&l.router, &l.gate_inp_shexp, &l.gate_shexp, &l.up_shexp, &l.down_shexp] {
                if !std::ptr::eq(context, b.context) {
                    return Err(Error::ContextMismatch);
                }
            }
        }
        Ok(())
    }
    pub fn formats(&self) -> &OriginalVerifyExpertFormats {
        &self.formats
    }
    /// Re-validates the sizes (a closed or resized buffer fails) and returns the layer's addresses.
    pub(crate) fn addrs(&self, layer: usize) -> Result<MoeLayerAddrs> {
        let l = self.layers.get(layer).ok_or(Error::InvalidQwenShape)?;
        let (n, f) = (self.n_embd, self.n_ff);
        Ok(MoeLayerAddrs {
            router: exact_address(&l.router, self.experts * n * 2)?,
            gate_inp_shexp: exact_address(&l.gate_inp_shexp, n * 2)?,
            gate_shexp: shexp_address(&l.gate_shexp, l.gate_shexp_type, (f, n))?,
            up_shexp: shexp_address(&l.up_shexp, l.up_shexp_type, (f, n))?,
            down_shexp: shexp_address(&l.down_shexp, l.down_shexp_type, (n, f))?,
        })
    }
}

/// The device address of `b` when it holds exactly `bytes`.
fn exact_address(b: &DeviceBuffer<'_>, bytes: usize) -> Result<u64> {
    if b.len() != bytes {
        return Err(Error::ShapeMismatch { expected: bytes, actual: b.len() });
    }
    Ok(handle(b)?.qwen_address())
}

/// A shared-expert weight of `rows` rows of `k` values in ggml type `ty`.
fn shexp_address(b: &DeviceBuffer<'_>, ty: u32, (rows, k): (usize, usize)) -> Result<NativeWeight> {
    Ok(NativeWeight { ty, data: exact_address(b, rows * native_head_row_bytes(ty, k)?)? })
}

/// The `new` admission of one layer's router and shared-expert buffers.
fn admit_layer(
    context: &Context<'_>,
    layer: &OriginalVerifyMoeLayerWeights<'_>,
    (n_embd, n_ff): (usize, usize),
    router_bytes: usize,
) -> Result<()> {
    admit(context, &layer.router, router_bytes)?;
    admit(context, &layer.gate_inp_shexp, n_embd * 2)?;
    admit(context, &layer.gate_shexp, n_ff * native_head_row_bytes(layer.gate_shexp_type, n_embd)?)?;
    admit(context, &layer.up_shexp, n_ff * native_head_row_bytes(layer.up_shexp_type, n_embd)?)?;
    admit(context, &layer.down_shexp, n_embd * native_head_row_bytes(layer.down_shexp_type, n_ff)?)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Planner helpers
// ---------------------------------------------------------------------------------------------

/// Rows `[begin, end)` of a group must lie in the window (`n <= max_t`) and the group must be A or B.
pub(super) fn check_rows(g: &OriginalVerifyGeometry, rows: Rows) -> Result<usize> {
    if rows.begin >= rows.end || rows.end > g.max_t || rows.group > 1 {
        return Err(Error::InvalidQwenShape);
    }
    Ok(rows.len())
}
/// `n_elems` consecutive `elem`-byte items of a span starting at item `first`.
pub(super) fn items(
    arena: &(impl ArenaMap + ?Sized),
    name: &str,
    first: usize,
    count: usize,
    elem: usize,
) -> Result<u64> {
    arena.span(name, first * elem, count * elem)
}
pub(super) fn f32s(arena: &(impl ArenaMap + ?Sized), name: &str, first: usize, count: usize) -> Result<u64> {
    items(arena, name, first, count, 4)
}
/// Word `word` of group `group`'s device plan copy (`plan_ + group * (plan_i32_ + 16)`).
pub(super) fn plan_word(
    arena: &(impl ArenaMap + ?Sized),
    g: &OriginalVerifyGeometry,
    group: usize,
    word: usize,
) -> Result<u64> {
    let layout = PlanLayout::new(g.max_t * g.k);
    if group > 1 || word >= layout.words {
        return Err(Error::InvalidQwenShape);
    }
    arena.span("plan", (group * layout.device_stride() + word) * 4, 4)
}
pub(super) fn align256(n: usize) -> usize {
    (n + 255) & !255
}
