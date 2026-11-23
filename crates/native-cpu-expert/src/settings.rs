//! The only place of this crate that reads the process environment (`env-read` ratchet of `architecture.json`), and
//! the catalogue of the operator settings and host probes the kernels dispatch on: each is a named [`Setting`] that is
//! computed on first use and kept for the process life. A call site asks the catalogue; it never reads a variable or
//! caches a parse of its own.

use std::env::{self, VarError};
use std::ffi::{OsStr, OsString};
use std::sync::OnceLock;

/// `std::env::var`: the text of an environment variable.
#[inline]
pub(crate) fn var<K: AsRef<OsStr>>(key: K) -> Result<String, VarError> {
    env::var(key)
}

/// `std::env::var_os`: an environment variable that may not be valid text.
#[inline]
pub(crate) fn var_os<K: AsRef<OsStr>>(key: K) -> Option<OsString> {
    env::var_os(key)
}

/// A value that one function computes (from variables, or from the CPU) on the first read; a hot path pays one atomic
/// load afterwards.
pub(crate) struct Setting<T> {
    compute: fn() -> T,
    value: OnceLock<T>,
}

impl<T> Setting<T> {
    pub(crate) const fn new(compute: fn() -> T) -> Self {
        Self { compute, value: OnceLock::new() }
    }

    #[inline]
    pub(crate) fn get_ref(&self) -> &T {
        self.value.get_or_init(self.compute)
    }
}

impl<T: Copy> Setting<T> {
    #[inline]
    pub(crate) fn get(&self) -> T {
        *self.get_ref()
    }
}

// What the CPU offers (a probe of the host, immutable for the process).
pub(crate) static HOST_AVX2: Setting<bool> = Setting::new(crate::rust_simd::probe_avx2);
pub(crate) static HOST_AVX512: Setting<bool> = Setting::new(crate::rust_simd::probe_avx512);
/// Whether the compiled GGML kernels are admitted on this CPU.
pub(crate) static GGML_ADMITTED: Setting<bool> = Setting::new(crate::rust_ggml_native::probe);
/// The kernel dispatch: the CPU plus the `STRATA_*` switches.
pub(crate) static DISPATCH: Setting<crate::rust_simd::Dispatch> =
    Setting::new(crate::rust_simd::dispatch_from_environment);

// The operator's A/B switches of the kernels.
/// `LELEKA_IQ_SINGLE=legacy` keeps the generic single-token tree for IQ3_S / IQ3_XXS.
pub(crate) static IQ3_SINGLE_FAST: Setting<bool> = Setting::new(iq3_single_fast);
/// `LELEKA_IQ_MULTI=register` builds the multi-token AVX-512 IQ3 halves in registers.
pub(crate) static IQ3_MULTI_FAST: Setting<bool> = Setting::new(iq3_multi_fast);
/// `LELEKA_Q8K=legacy` keeps the scalar `q8_k` on the borrowed-group path.
pub(crate) static Q8K_FAST: Setting<bool> = Setting::new(q8k_fast);
/// `STRATA_CPU_YMM` set: the legacy rows take the 256-bit kernel instead of the 512-bit one.
pub(crate) static CPU_ZMM: Setting<bool> = Setting::new(cpu_zmm);
/// `STRATA_KQ256`: route multi-token Q4_K / Q5 / Q8 rows through the 256-bit kq kernels.
pub(crate) static KQ256: Setting<bool> = Setting::new(kq256);
/// `LELEKA_POOL_TASKS_PER_THREAD` (1..=16, default 3): tasks per participating thread in a phase.
pub(crate) static POOL_TASKS_PER_THREAD: Setting<usize> = Setting::new(pool_tasks_per_thread);

fn iq3_single_fast() -> bool {
    var("LELEKA_IQ_SINGLE").as_deref() != Ok("legacy")
}

fn iq3_multi_fast() -> bool {
    var("LELEKA_IQ_MULTI").as_deref() == Ok("register")
}

fn q8k_fast() -> bool {
    var("LELEKA_Q8K").as_deref() != Ok("legacy")
}

fn cpu_zmm() -> bool {
    var_os("STRATA_CPU_YMM").is_none()
}

fn kq256() -> bool {
    var("STRATA_KQ256").ok().is_some_and(|s| crate::rust_simd::atoi(&s) != 0)
}

fn pool_tasks_per_thread() -> usize {
    var("LELEKA_POOL_TASKS_PER_THREAD").ok().and_then(|v| v.parse().ok()).filter(|v| (1..=16).contains(v)).unwrap_or(3)
}
