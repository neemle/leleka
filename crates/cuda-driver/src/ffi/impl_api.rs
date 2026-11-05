//! Moved out of the parent module by STRA-338: impl Api.

#[allow(unused_imports)]
use super::*;

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl Api {
    pub(crate) fn memory_info(&self) -> Result<(usize, usize)> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_capabilities(&self) -> Result<u32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_mmq(&self, kind: u32) -> Result<ModuleHandle> {
        let _ = crate::mmq::asset(kind);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_function(
        &self,
        module: ModuleHandle,
        format: Option<(crate::mmq::MmqFormat, crate::mmq::Tile)>,
        fixup: bool,
    ) -> Result<FunctionHandle> {
        let _ = (
            module.0,
            format.map(|(f, j)| if fixup { f.fixup_entry(j) } else { f.entry(j) }),
        );
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_shared(&self, function: FunctionHandle, bytes: u32) -> Result<()> {
        let _ = (function.0, bytes);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_iq3_native_integer(&self) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn iq3_native_integer_function(
        &self,
        m: ModuleHandle,
        reduce: bool,
    ) -> Result<FunctionHandle> {
        let _ = (m.0, reduce);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_iq3_native_integer(
        &self,
        f: FunctionHandle,
        tokens: u32,
        reduce: bool,
        args: &mut Iq3NativeIntegerArguments,
    ) -> Result<()> {
        let _ = (f.0, tokens, reduce, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_native_resident_d4(&self) -> Result<ModuleHandle> {
        let _ = crate::mmq::resident::native_activation::asset();
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn native_resident_d4_function(&self, m: ModuleHandle) -> Result<FunctionHandle> {
        let _ = m.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_head_greedy(&self) -> Result<ModuleHandle> {
        let _ = crate::head_greedy::asset();
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn head_greedy_function(
        &self,
        module: ModuleHandle,
        last: bool,
    ) -> Result<FunctionHandle> {
        let _ = (module.0, last);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_head_greedy(
        &self,
        function: FunctionHandle,
        last: bool,
        args: &mut HeadGreedyArguments,
    ) -> Result<()> {
        let _ = (function.0, last, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_original_group_shared_limit(&self) -> Result<u32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_mmq_original_group(&self, kind: u32) -> Result<ModuleHandle> {
        let _ = crate::mmq::resident::original_group::asset(kind);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_original_group_function(
        &self,
        m: ModuleHandle,
        k: u32,
        w: u32,
        f: bool,
    ) -> Result<FunctionHandle> {
        let _ = (m.0, k, w, f);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_mmq_original_gather(
        &self,
        f: FunctionHandle,
        w: u32,
        a: &mut MmqOriginalGatherArguments,
    ) -> Result<()> {
        let _ = (f.0, w, a.parameters());
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn launch_mmq_original_group_helper(
        &self,
        f: FunctionHandle,
        w: u32,
        a: &mut MmqResidentArguments,
    ) -> Result<()> {
        let _ = (f.0, w, a.parameters());
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn launch_mmq_original_swiglu(
        &self,
        f: FunctionHandle,
        r: u32,
        a: &mut MmqOriginalSwigluArguments,
    ) -> Result<()> {
        let _ = (f.0, r, a.parameters());
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn load_mmq_resident(&self) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn mmq_resident_function(&self, m: ModuleHandle, k: u8) -> Result<FunctionHandle> {
        let _ = (m.0, k);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_mmq_resident(
        &self,
        f: FunctionHandle,
        w: u32,
        a: &mut MmqResidentArguments,
    ) -> Result<()> {
        let _ = (f.0, w, a.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn quantize_mmq(
        &self,
        function: FunctionHandle,
        l: crate::mmq::Layout,
        args: &mut MmqQuantArguments,
    ) -> Result<()> {
        let _ = (function.0, l, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn project_mmq(
        &self,
        function: FunctionHandle,
        l: crate::mmq::Layout,
        grid: u32,
        args: &mut MmqArguments,
    ) -> Result<()> {
        let _ = (function.0, l, grid, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn fixup_mmq(
        &self,
        function: FunctionHandle,
        grid: u32,
        args: &mut MmqFixupArguments,
    ) -> Result<()> {
        let _ = (function.0, grid, args.parameters());
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn load_qsa_selected(&self) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn qsa_selected_function(
        &self,
        module: ModuleHandle,
        gather: bool,
    ) -> Result<FunctionHandle> {
        let _ = (module.0, gather);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_qsa_selected(
        &self,
        f: FunctionHandle,
        count: u32,
        args: &mut QsaSelectedArguments,
    ) -> Result<()> {
        let _ = (f.0, count, args.parameters());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load_qwen_module(&self, _: &crate::qwen_ffi::Asset) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn qwen_function(
        &self,
        module: ModuleHandle,
        operation: crate::qwen_ffi::Operation,
    ) -> Result<FunctionHandle> {
        let _ = (module.0, operation.entry());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_qwen(
        &self,
        function: FunctionHandle,
        _: crate::qwen_ffi::Operation,
        arguments: &mut crate::qwen_ffi::Arguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.parameters(), arguments.layout());
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn load() -> Result<Self> {
        if cfg!(feature = "cuda-driver") {
            Err(Error::UnsupportedPlatform)
        } else {
            Err(Error::Disabled)
        }
    }
    pub(crate) fn load_fixed_module(&self, _: FixedOperation) -> Result<ModuleHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn fixed_function(
        &self,
        module: ModuleHandle,
        operation: FixedOperation,
    ) -> Result<FunctionHandle> {
        if let FixedOperation::Projection(kind) = operation {
            let _ = projection_entry(kind);
        }
        let _ = module.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn unload(&self, module: ModuleHandle) -> Result<()> {
        let _ = module.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut LaunchArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn launch_matvec(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut MatvecArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_q8_quantize(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut Q8QuantizeArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_q5_projection(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut Q5ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_q6_projection(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut Q6ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_projection(
        &self,
        function: FunctionHandle,
        _: u32,
        arguments: &mut ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch_grouped_projection(
        &self,
        function: FunctionHandle,
        _: u32,
        _: u32,
        arguments: &mut ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    // These methods cannot be reached through the safe API: load always fails.
    pub(crate) fn launch_grouped_swiglu(
        &self,
        function: FunctionHandle,
        _: u32,
        _: u32,
        arguments: &mut ProjectionArguments,
    ) -> Result<()> {
        let _ = (function.0, arguments.storage);
        Err(Error::UnsupportedPlatform)
    }
    // These methods cannot be reached through the safe API: load always fails.
    pub(crate) fn init(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn version(&self) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn device(&self, _: i32) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn create(&self, _: i32) -> Result<ContextHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn destroy(&self, _: ContextHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn push(&self, _: ContextHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn pop(&self) -> Result<ContextHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn allocate(&self, _: usize) -> Result<BufferHandle> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn free(&self, _: BufferHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_from(&self, _: BufferHandle, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_to(&self, _: BufferHandle, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn zero(&self, _: u64, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_moe_group_column(&self, _: BufferHandle, _: BufferHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_mmq_weight(&self, _: BufferHandle, _: BufferHandle, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_moe_down(&self, _: BufferHandle, _: BufferHandle) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_original_down_group(
        &self,
        _: BufferHandle,
        _: BufferHandle,
        _: usize,
    ) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
