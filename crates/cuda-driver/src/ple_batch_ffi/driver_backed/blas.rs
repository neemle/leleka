//! cuBLAS wrapper of the batch FFI: loads the library with a private stream and workspace, the single GemmEx call and
//! its BF16 and F16 entry points, and the admission of the closed Original GEMM and GDN shapes.

use super::{
    Blas, BufferHandle, Create, Destroy, Error, GdnGemmLayout, Gemm, GemmDims, GemmOperands, GemmScalars, InputType,
    Library, Result, SetMath, SetStream, SetWorkspace, StreamCreate, c_void, check, combine,
};

impl Blas {
    pub(crate) fn load(workspace: BufferHandle, bytes: usize) -> Result<Self> {
        if bytes != 32 * 1024 * 1024 {
            return Err(Error::InvalidSize);
        }
        workspace.validate_projection_extent(bytes, 256)?;
        let driver = Library::open(c"libcuda.so.1")?;
        let vendor = Library::open(c"libcublas.so.12")?;
        let create = symbol!(vendor, c"cublasCreate_v2", Create);
        let set_stream = symbol!(vendor, c"cublasSetStream_v2", SetStream);
        let set_workspace = symbol!(vendor, c"cublasSetWorkspace_v2", SetWorkspace);
        let set_math = symbol!(vendor, c"cublasSetMathMode", SetMath);
        let stream_create = symbol!(driver, c"cuStreamCreate", StreamCreate);
        let mut owner = Self {
            destroy: symbol!(vendor, c"cublasDestroy_v2", Destroy),
            stream_destroy: symbol!(driver, c"cuStreamDestroy_v2", Destroy),
            sync: symbol!(driver, c"cuStreamSynchronize", Destroy),
            gemm: symbol!(vendor, c"cublasGemmEx", Gemm),
            handle: None,
            stream: None,
            _driver: Some(driver),
            _vendor: Some(vendor),
        };
        let symbols = HandleSymbols { stream_create, create, set_stream, set_workspace, set_math };
        let result = owner.init_handle(symbols, (workspace, bytes));
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    /// Creates the private stream and the cuBLAS handle, binds them and the whole workspace; both stay recorded for
    /// `close` even when a later step fails.
    fn init_handle(&mut self, symbols: HandleSymbols, (workspace, bytes): (BufferHandle, usize)) -> Result<()> {
        let HandleSymbols { stream_create, create, set_stream, set_workspace, set_math } = symbols;
        let mut stream = std::ptr::null_mut();
        // SAFETY: current owner Context; actual private NON_BLOCKING stream.
        check("cuStreamCreate", unsafe { stream_create(&mut stream, 1) })?;
        if stream.is_null() {
            return Err(Error::InvalidDriverValue("cuStreamCreate"));
        }
        self.stream = Some(stream as usize);
        crate::compute_drain::register(stream as usize);
        let mut h = std::ptr::null_mut();
        // SAFETY: current owner Context, valid writable output.
        check("cublasCreate_v2", unsafe { create(&mut h) })?;
        if h.is_null() {
            return Err(Error::InvalidDriverValue("cublasCreate_v2"));
        }
        self.handle = Some(h as usize);
        // SAFETY: actual owned handle/stream and admitted whole workspace.
        check("cublasSetStream_v2", unsafe { set_stream(h, stream) })?;
        check("cublasSetWorkspace_v2", unsafe { set_workspace(h, workspace.qwen_address() as *mut c_void, bytes) })?;
        check("cublasSetMathMode", unsafe { set_math(h, 0) })?; // CUBLAS_DEFAULT_MATH
        Ok(())
    }
    pub(crate) fn stream(&self) -> usize {
        self.stream.expect("private live stream")
    }
    pub(super) fn gemm(
        &self,
        kind: InputType,
        operands: GemmOperands,
        dims: GemmDims,
        scalars: GemmScalars<'_>,
    ) -> Result<()> {
        let GemmOperands { x, w, y } = operands;
        let GemmDims { tokens: t, outputs: n, depth: k } = dims;
        let GemmScalars { alpha, beta } = scalars;
        if !gemm_shape_admitted((t, n, k), alpha, beta) {
            return Err(Error::InvalidQwenShape);
        }
        x.validate_projection_extent(t as usize * k as usize * 2, 2)?;
        w.validate_projection_extent(n as usize * k as usize * 2, 2)?;
        y.validate_projection_extent(t as usize * n as usize * 4, 4)?;
        let dtype = match kind {
            InputType::Bf16 => 14,
            InputType::F16 => 2,
        }; // CUDA_R_16BF/F
        // only closed producers call this private ABI after whole owner Context/shape/alias checks
        let call = GemmEx { x, w, y, dtype, dims: (t, n, k), ldy: n, alpha, beta };
        self.gemm_ex(call) // OP_T/OP_N/F32/COMPUTE32F/DEFAULT
    }
    pub(crate) fn gemm_bf16(&self, operands: GemmOperands, dims: GemmDims, scalars: GemmScalars<'_>) -> Result<()> {
        self.gemm(InputType::Bf16, operands, dims, scalars)
    }
    pub(crate) fn gemm_f16(&self, operands: GemmOperands, dims: GemmDims, scalars: GemmScalars<'_>) -> Result<()> {
        self.gemm(InputType::F16, operands, dims, scalars)
    }
    // Only the original interleaved Alpha/Beta whole bank: N = value heads, K = hidden width, ldy = 2 * value heads.
    // Caller authenticates the actual whole bank and derives no public span.
    pub(crate) fn gemm_bf16_interleaved_ab(
        &self,
        operands: GemmOperands,
        t: i32,
        beta_role: bool,
        scalars: GemmScalars<'_>,
    ) -> Result<()> {
        let GemmOperands { x, w, y: ab } = operands;
        let GemmScalars { alpha, beta } = scalars;
        if !(1..=8192).contains(&t) || *alpha != 1.0 || (*beta != 0.0 && *beta != 1.0) {
            return Err(Error::InvalidQwenShape);
        }
        let model = compiled_model();
        let (heads, n) = (model.value_heads, model.n);
        x.validate_projection_extent(t as usize * n * 2, 2)?;
        w.validate_projection_extent(heads * n * 2, 2)?;
        let whole = t as usize * 2 * heads * 4;
        ab.validate_projection_extent(whole, 4)?;
        let offset = if beta_role { heads * 4 } else { 0 };
        let bytes = ((t as usize - 1) * 2 * heads + heads) * 4;
        let y = ab.checked_subspan(whole, offset, bytes)?;
        // fixed exact originalABstride; actual owners retained by the GDN producer until same-stream drain
        let call = GemmEx { x, w, y, dtype: 14, dims: (t, heads as i32, n as i32), ldy: 2 * heads as i32, alpha, beta };
        self.gemm_ex(call)
    }
    /// Closed Original Option-B layouts. WHOLE owner checks are made by
    /// NativeGdnGemm before these private admitted addresses reach cuBLAS.
    /// F16 admits QKV/Z/Out and Original shared expert; BF16 admits
    /// interleaved Alpha/Beta and the Original router/shared scalar.
    pub(crate) fn gemm_gdn(
        &self,
        operands: GemmOperands,
        dims: GemmDims,
        layout: GdnGemmLayout,
        beta: &f32,
    ) -> Result<()> {
        let GemmOperands { x, w, y } = operands;
        let GemmDims { tokens: t, outputs: n, depth: k } = dims;
        let GdnGemmLayout { is_bf16: bf16, ldy, y_offset } = layout;
        gdn_shape_admitted(bf16, (t, n, k), (ldy, y_offset), beta)?;
        x.validate_projection_extent(t as usize * k as usize * 2, 2)?;
        w.validate_projection_extent(n as usize * k as usize * 2, 2)?;
        let whole = t as usize * ldy as usize * 4;
        y.validate_projection_extent(whole, 4)?;
        let consumed = ((t as usize - 1) * ldy as usize + n as usize) * 4;
        let output = y.checked_subspan(whole, y_offset * 4, consumed)?;
        let dtype = if bf16 { 14 } else { 2 };
        let alpha = 1.0f32;
        // fixed shapes/stride/offset from authentic WHOLE loans; the exclusive actual workspace and producer-owned
        // arguments, buffers and weights are retained through its same-stream drain
        self.gemm_ex(GemmEx { x, w, y: output, dtype, dims: (t, n, k), ldy, alpha: &alpha, beta })
    }
    /// The one `cublasGemmEx` call of this module: `y[t][n] = alpha * x[t][k] w[n][k]^T + beta * y`, 16-bit inputs,
    /// F32 output with leading dimension `ldy`, OP_T/OP_N and COMPUTE32F/DEFAULT.
    fn gemm_ex(&self, c: GemmEx<'_>) -> Result<()> {
        let (t, n, k) = c.dims;
        // SAFETY: the callers admitted the shapes/strides/offsets and the whole owners; the actual owners and the
        // alpha/beta command storage remain live through the same stream drain. Default cuBLAS HOST scalar mode
        // consumes alpha/beta in this call.
        check("cublasGemmEx", unsafe {
            (self.gemm)(
                self.handle.ok_or(Error::ContextPoisoned)? as *mut c_void,
                1,
                0,
                n,
                t,
                k,
                (c.alpha as *const f32).cast(),
                c.w.qwen_address() as *const c_void,
                c.dtype,
                k,
                c.x.qwen_address() as *const c_void,
                c.dtype,
                k,
                (c.beta as *const f32).cast(),
                c.y.qwen_address() as *mut c_void,
                0,
                c.ldy,
                68,
                -1,
            )
        })
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        // SAFETY: actual private stream remains owned through this call.
        crate::compute_drain::timed(7, || {
            check("cuStreamSynchronize", unsafe { (self.sync)(self.stream() as *mut c_void) })
        })
    }
    pub(crate) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}

/// The operands and shape of one `cublasGemmEx`: `dims` is `(t, n, k)`.
struct GemmEx<'a> {
    x: BufferHandle,
    w: BufferHandle,
    y: BufferHandle,
    dtype: i32,
    dims: (i32, i32, i32),
    ldy: i32,
    alpha: &'a f32,
    beta: &'a f32,
}

/// The widths and counts of the model the process's kernel set was compiled for.
fn compiled_model() -> crate::Dims {
    crate::arch_ptx::active_kernel_set().geometry.dims()
}

/// The `(n, k)` pairs of `Blas::gemm` (the Original shapes, shared expert and shared router included) of a model.
fn closed_gemm_pairs(m: crate::Dims) -> [(usize, usize); 14] {
    let (n, h, lr) = (m.n, m.hc_width(), m.hc_lr);
    [
        (m.conv_channels(), n),
        (n, n),
        (lr, h),
        (h, lr),
        (m.hc, h),
        (m.value_width(), n),
        (n, m.value_width()),
        (m.value_heads, n),
        (m.heads * m.head_dim * 2, n),
        (m.experts, n),
        (m.index_dim, n),
        (m.shared_ff, n),
        (n, m.shared_ff),
        (1, n),
    ]
}

/// The Original shapes of `Blas::gemm` for the compiled model (private typed producers authenticate owners).
fn gemm_shape_admitted((t, n, k): (i32, i32, i32), alpha: &f32, beta: &f32) -> bool {
    (1..=8192).contains(&t)
        && closed_gemm_pairs(compiled_model()).contains(&(n as usize, k as usize))
        && *alpha == 1.0
        && (*beta == 0.0 || *beta == 1.0)
}

/// The closed Option-B layouts of `Blas::gemm_gdn`: BF16 interleaved Alpha/Beta and router/shared scalar, F16
/// QKV/Z/Out and shared expert.
fn gdn_shape_admitted(bf16: bool, (t, n, k): (i32, i32, i32), (ldy, y_offset): (i32, usize), beta: &f32) -> Result<()> {
    if !(1..=8192).contains(&t) {
        return Err(Error::InvalidQwenShape);
    }
    let admitted = if bf16 {
        gdn_bf16_shape_admitted((n, k), (ldy, y_offset), beta)
    } else {
        gdn_f16_shape_admitted((n, k), (ldy, y_offset), beta)
    };
    if !admitted {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}

/// The BF16 layouts of `gdn_shape_admitted`: the interleaved Alpha/Beta and the router / shared scalar.
fn gdn_bf16_shape_admitted((n, k): (i32, i32), (ldy, y_offset): (i32, usize), beta: &f32) -> bool {
    let m = compiled_model();
    let (heads, width) = (m.value_heads, m.n);
    let interleaved =
        (n as usize, k as usize, ldy as usize) == (heads, width, 2 * heads) && [0, heads].contains(&y_offset);
    let moe = [(m.experts, width), (1, width)].contains(&(n as usize, k as usize)) && ldy == n && y_offset == 0;
    (interleaved || moe) && (*beta == 0.0 || *beta == 1.0)
}

/// The F16 layouts of `gdn_shape_admitted`: QKV, Z, Out and the shared expert.
fn gdn_f16_shape_admitted((n, k): (i32, i32), (ldy, y_offset): (i32, usize), beta: &f32) -> bool {
    let m = compiled_model();
    let (width, values, ff) = (m.n, m.value_width(), m.shared_ff);
    [(m.conv_channels(), width), (values, width), (width, values), (ff, width), (width, ff)]
        .contains(&(n as usize, k as usize))
        && ldy == n
        && y_offset == 0
        && *beta == 0.0
}

/// The driver and cuBLAS entry points `Blas::init_handle` binds.
struct HandleSymbols {
    stream_create: StreamCreate,
    create: Create,
    set_stream: SetStream,
    set_workspace: SetWorkspace,
    set_math: SetMath,
}

#[cfg(test)]
mod shape_tests {
    use super::*;
    use crate::{FLASH_NEXT, QWEN4_35B};

    #[test]
    fn the_flash_next_pairs_are_the_original_literals() {
        let flash = FLASH_NEXT.geometry.dims();
        assert_eq!(
            closed_gemm_pairs(flash),
            [
                (10240, 2560),
                (2560, 2560),
                (320, 10240),
                (10240, 320),
                (4, 10240),
                (6144, 2560),
                (2560, 6144),
                (48, 2560),
                (12288, 2560),
                (512, 2560),
                (128, 2560),
                (640, 2560),
                (2560, 640),
                (1, 2560),
            ]
        );
    }

    #[test]
    fn the_qwen4_pairs_follow_its_widths() {
        let q4 = QWEN4_35B.geometry.dims();
        let pairs = closed_gemm_pairs(q4);
        let flash_pairs =
            [(8192, 2048), (4096, 2048), (2048, 4096), (256, 8192), (8192, 256), (4, 8192), (32, 2048), (256, 2048)];
        for pair in flash_pairs {
            assert!(pairs.contains(&pair), "{pair:?}");
        }
        assert!(!pairs.contains(&(10240, 2560)));
    }
}
