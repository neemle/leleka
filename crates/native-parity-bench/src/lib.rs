//! Actual CUDA acquisition for the unchanged Original benchmark frontend (moved out of
//! leleka-native-cpu-expert so that the CPU expert adapter does not depend on the CUDA driver;
//! STRA-338 S11).
#![allow(unsafe_code)]
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use leleka_native_cpu_expert::{
    rust_bench_frontend::{self, gpu::ParityGpu},
    rust_ggml::NativeFormat,
};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod platform {
    use super::*;
    use leleka_cuda_driver::{Context, Driver, NativeParity, NativeParityExpert};
    pub struct NativeGpu<'ctx> {
        owner: NativeParity<'ctx>,
    }
    impl<'ctx> NativeGpu<'ctx> {
        pub fn new(context: &'ctx Context<'ctx>) -> Result<Self, String> {
            Ok(Self {
                owner: context.native_parity()?,
            })
        }
    }
    impl<'ctx> ParityGpu for NativeGpu<'ctx> {
        type Expert = NativeParityExpert<'ctx>;
        fn prepare_expert(
            &mut self,
            f: &NativeFormat,
            blob: &[u8],
            input: &[f32],
        ) -> Result<Self::Expert, String> {
            f.validate().map_err(|e| format!("{e:?}"))?;
            if f.n_embd != 2560 || f.n_ff != 640 {
                return Err("Original benchmark geometry".into());
            }
            self.owner
                .prepare_expert(f.gu.original_id(), f.down.original_id(), blob, input)
        }
        fn enqueue_expert(&mut self, e: &mut Self::Expert) -> Result<(), String> {
            self.owner.enqueue_expert(e)
        }
        fn download_expert(&mut self, e: &mut Self::Expert) -> Result<Vec<f32>, String> {
            self.owner.download_expert(e)
        }
        fn old_kernels(&self) -> bool {
            self.owner.old_kernels()
        }
        fn set_old_kernels(&mut self, old: bool) {
            self.owner.set_old_kernels(old)
        }
        fn dequantize_expert_role(
            &mut self,
            e: &Self::Expert,
            role: usize,
        ) -> Result<(Vec<f32>, Vec<u16>), String> {
            self.owner.dequantize_expert_role(e, role)
        }
        fn embed_expert_gate(
            &mut self,
            e: &Self::Expert,
            rows: &[i32],
        ) -> Result<Vec<f32>, String> {
            self.owner.embed_expert_gate(e, rows)
        }
        fn release_expert(&mut self, e: Self::Expert) -> Result<(), String> {
            self.owner.release_expert(e)
        }
        fn q5_one_min(&mut self, w: &[u8], x: &[f32]) -> Result<(Vec<f32>, Vec<u8>), String> {
            self.owner.q5_one_min(w, x)
        }
        fn embed_type_supported(&self, t: i32) -> bool {
            leleka_cuda_driver::native_parity_embed_supported(t)
        }
        fn iq_supported(&self, t: i32) -> bool {
            leleka_cuda_driver::native_parity_iq_supported(t)
        }
        fn row_bytes(&self, t: i32, n: usize) -> usize {
            leleka_cuda_driver::native_parity_row_bytes(t, n)
        }
        fn bf16_embedding(
            &mut self,
            t: &[u16],
            ids: &[i32],
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            self.owner.bf16_embedding(t, ids)
        }
        fn close(self) -> Result<(), String> {
            self.owner.close()
        }
    }
    pub fn main() -> i32 {
        let args: Vec<String> = std::env::args().collect();
        if args.len() < 2 {
            return rust_bench_frontend::unbound_main();
        }
        // This is the process-entry leaf, before CUDA/native pool can start threads.
        // SAFETY: set_var is sound only while no other thread touches the environment: this is the first
        // action of the process-entry leaf (src/bin/native_expert_parity.rs `fn main`), before
        // Driver::load/create_context (CUDA starts threads) or any native pool thread exists.
        // `pub fn main` must therefore never be called from a multithreaded host.
        if std::env::var_os("LELEKA_IQ_MT_MIN").is_none() {
            unsafe {
                std::env::set_var("LELEKA_IQ_MT_MIN", "1");
            }
        }
        match run_with_context(&args) {
            Ok(code) => code,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        }
    }

    /// Acquire the CUDA context, run the frontend inside it and close the context afterwards.
    fn run_with_context(args: &[String]) -> Result<i32, String> {
        let driver = Driver::load().map_err(|e| e.to_string())?;
        let device = driver.device(0).map_err(|e| e.to_string())?;
        let context = device
            .create_context(isize::MAX as usize)
            .map_err(|e| e.to_string())?;
        // All expert owners die inside run; actual Context is closed afterwards.
        // SAFETY: `run`'s contract asks for process entry before any thread; the CUDA context above
        // violates that, which is benign only because LELEKA_IQ_MT_MIN was set above, so run()'s
        // absent-only setenv branch is never taken.
        let code = unsafe { rust_bench_frontend::run(args, || NativeGpu::new(&context)) };
        let close = context.close().map_err(|e| e.to_string());
        if code != 0 {
            return Ok(code);
        }
        close?;
        Ok(0)
    }
}
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub fn main() -> i32 {
    platform::main()
}
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
pub fn main() -> i32 {
    eprintln!("Original CUDA parity requires Linux with 64-bit pointers");
    1
}
