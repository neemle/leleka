//! Moved out of the parent module by STRA-338: impl Blas.

#[allow(unused_imports)]
use super::*;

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
        let result = (|| {
            let mut stream = std::ptr::null_mut();
            // SAFETY: current owner Context; actual private NON_BLOCKING stream.
            check("cuStreamCreate", unsafe { stream_create(&mut stream, 1) })?;
            if stream.is_null() {
                return Err(Error::InvalidDriverValue("cuStreamCreate"));
            }
            owner.stream = Some(stream as usize);
            crate::compute_drain::register(stream as usize);
            let mut h = std::ptr::null_mut();
            // SAFETY: current owner Context, valid writable output.
            check("cublasCreate_v2", unsafe { create(&mut h) })?;
            if h.is_null() {
                return Err(Error::InvalidDriverValue("cublasCreate_v2"));
            }
            owner.handle = Some(h as usize);
            // SAFETY: actual owned handle/stream and admitted whole workspace.
            check("cublasSetStream_v2", unsafe { set_stream(h, stream) })?;
            check("cublasSetWorkspace_v2", unsafe {
                set_workspace(h, workspace.qwen_address() as *mut c_void, bytes)
            })?;
            check("cublasSetMathMode", unsafe { set_math(h, 0) })?; // CUBLAS_DEFAULT_MATH
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    pub(crate) fn stream(&self) -> usize {
        self.stream.expect("private live stream")
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm(
        &self,
        kind: InputType,
        x: BufferHandle,
        w: BufferHandle,
        y: BufferHandle,
        t: i32,
        n: i32,
        k: i32,
        alpha: &f32,
        beta: &f32,
    ) -> Result<()> {
        if !(1..=8192).contains(&t)
            || !matches!(
                (n, k),
                (10240, 2560)
                    | (2560, 2560)
                    | (320, 10240)
                    | (10240, 320)
                    | (4, 10240)
                    | (6144, 2560)
                    | (2560, 6144)
                    | (48, 2560)
                    | (12288, 2560)
                    | (512, 2560)
                    | (128, 2560)
                    // Literal Original shared expert and shared-router
                    // shapes; private typed producers authenticate owners.
                    | (640, 2560)
                    | (2560, 640)
                    | (1, 2560)
            )
            || *alpha != 1.0
            || (*beta != 0.0 && *beta != 1.0)
        {
            return Err(Error::InvalidQwenShape);
        }
        x.validate_projection_extent(t as usize * k as usize * 2, 2)?;
        w.validate_projection_extent(n as usize * k as usize * 2, 2)?;
        y.validate_projection_extent(t as usize * n as usize * 4, 4)?;
        let dtype = match kind {
            InputType::Bf16 => 14,
            InputType::F16 => 2,
        }; // CUDA_R_16BF/F
        // SAFETY: only closed producers call this private ABI after whole
        // owner Context/shape/alias checks. Actual owners and alpha/beta
        // command storage remain live through the same stream drain.
        check("cublasGemmEx", unsafe {
            (self.gemm)(
                self.handle.ok_or(Error::ContextPoisoned)? as *mut c_void,
                1,
                0,
                n,
                t,
                k,
                (alpha as *const f32).cast(),
                w.qwen_address() as *const c_void,
                dtype,
                k,
                x.qwen_address() as *const c_void,
                dtype,
                k,
                (beta as *const f32).cast(),
                y.qwen_address() as *mut c_void,
                0,
                n,
                68,
                -1,
            )
        }) // OP_T/OP_N/F32/COMPUTE32F/DEFAULT
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16(
        &self,
        x: BufferHandle,
        w: BufferHandle,
        y: BufferHandle,
        t: i32,
        n: i32,
        k: i32,
        alpha: &f32,
        beta: &f32,
    ) -> Result<()> {
        self.gemm(InputType::Bf16, x, w, y, t, n, k, alpha, beta)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_f16(
        &self,
        x: BufferHandle,
        w: BufferHandle,
        y: BufferHandle,
        t: i32,
        n: i32,
        k: i32,
        alpha: &f32,
        beta: &f32,
    ) -> Result<()> {
        self.gemm(InputType::F16, x, w, y, t, n, k, alpha, beta)
    }
    // Only the original interleaved Alpha/Beta whole bank, N48/K2560/ldy96.
    // Caller authenticates the actual whole bank and derives no public span.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf16_interleaved_ab(
        &self,
        x: BufferHandle,
        w: BufferHandle,
        ab: BufferHandle,
        t: i32,
        beta_role: bool,
        alpha: &f32,
        beta: &f32,
    ) -> Result<()> {
        if !(1..=8192).contains(&t) || *alpha != 1.0 || (*beta != 0.0 && *beta != 1.0) {
            return Err(Error::InvalidQwenShape);
        }
        x.validate_projection_extent(t as usize * 2560 * 2, 2)?;
        w.validate_projection_extent(48 * 2560 * 2, 2)?;
        let whole = t as usize * 96 * 4;
        ab.validate_projection_extent(whole, 4)?;
        let offset = if beta_role { 48 * 4 } else { 0 };
        let bytes = ((t as usize - 1) * 96 + 48) * 4;
        let y = ab.checked_subspan(whole, offset, bytes)?;
        // SAFETY: fixed exact originalABstride; actual owners retained by
        // the GDN producer until same-stream drain. No arbitrary ldy API.
        check("cublasGemmEx", unsafe {
            (self.gemm)(
                self.handle.ok_or(Error::ContextPoisoned)? as *mut c_void,
                1,
                0,
                48,
                t,
                2560,
                (alpha as *const f32).cast(),
                w.qwen_address() as *const c_void,
                14,
                2560,
                x.qwen_address() as *const c_void,
                14,
                2560,
                (beta as *const f32).cast(),
                y.qwen_address() as *mut c_void,
                0,
                96,
                68,
                -1,
            )
        })
    }
    /// Closed Original Option-B layouts. WHOLE owner checks are made by
    /// NativeGdnGemm before these private admitted addresses reach cuBLAS.
    /// F16 admits QKV/Z/Out and Original shared expert; BF16 admits
    /// interleaved Alpha/Beta and the Original router/shared scalar.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_gdn(
        &self,
        bf16: bool,
        x: BufferHandle,
        w: BufferHandle,
        y: BufferHandle,
        t: i32,
        n: i32,
        k: i32,
        ldy: i32,
        y_offset: usize,
        beta: &f32,
    ) -> Result<()> {
        if !(1..=8192).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        if bf16 {
            let interleaved = (n, k, ldy) == (48, 2560, 96) && matches!(y_offset, 0 | 48);
            let moe = matches!((n, k), (512, 2560) | (1, 2560)) && ldy == n && y_offset == 0;
            if (!interleaved && !moe) || (*beta != 0.0 && *beta != 1.0) {
                return Err(Error::InvalidQwenShape);
            }
        } else if !matches!((n, k), (10240, 2560) | (6144, 2560) | (2560, 6144) | (640, 2560) | (2560, 640))
            || ldy != n
            || y_offset != 0
            || *beta != 0.0
        {
            return Err(Error::InvalidQwenShape);
        }
        x.validate_projection_extent(t as usize * k as usize * 2, 2)?;
        w.validate_projection_extent(n as usize * k as usize * 2, 2)?;
        let whole = t as usize * ldy as usize * 4;
        y.validate_projection_extent(whole, 4)?;
        let consumed = ((t as usize - 1) * ldy as usize + n as usize) * 4;
        let output = y.checked_subspan(whole, y_offset * 4, consumed)?;
        let dtype = if bf16 { 14 } else { 2 };
        let alpha = 1.0f32;
        // SAFETY: fixed shapes/stride/offset from authentic WHOLE loans.
        // The exclusive actual workspace and producer-owned arguments,
        // buffers and weights are retained through its same-stream drain.
        // Default cuBLAS HOST scalar mode consumes alpha/beta in this call.
        check("cublasGemmEx", unsafe {
            (self.gemm)(
                self.handle.ok_or(Error::ContextPoisoned)? as *mut c_void,
                1,
                0,
                n,
                t,
                k,
                (&alpha as *const f32).cast(),
                w.qwen_address() as *const c_void,
                dtype,
                k,
                x.qwen_address() as *const c_void,
                dtype,
                k,
                (beta as *const f32).cast(),
                output.qwen_address() as *mut c_void,
                0,
                ldy,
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
