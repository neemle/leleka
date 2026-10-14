//! Run-time ISA dispatch for the Leleka CPU runtime's kernels (no `unsafe` here).
//!
//! One binary serves every x86-64 CPU: [`Dispatch::best`] picks the highest level the CPU and OS
//! support, and the `LELEKA_CPU_ISA` environment variable can force a lower one (see
//! [`Dispatch::from_env`]). The chosen level is reported by [`Dispatch::isa`] so status endpoints
//! and benchmark records can state which kernels actually ran.

use std::fmt;

pub use leleka_cpu_sys::{KernelError, MAX_DOT_LEN};

/// Name of the environment variable that forces a kernel level.
pub const ISA_ENV: &str = "LELEKA_CPU_ISA";

/// Kernel levels, ordered from the portable reference to the widest supported instruction set.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Isa {
    /// Portable C reference; accepts every int8 value.
    Scalar,
    /// 256-bit AVX2.
    Avx2,
    /// AVX2 plus VEX-encoded AVX-VNNI (`vpdpbusd`), as on Arrow Lake and Alder Lake class CPUs.
    AvxVnni,
}

impl Isa {
    pub const ALL: [Isa; 3] = [Isa::Scalar, Isa::Avx2, Isa::AvxVnni];

    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::AvxVnni => "avx-vnni",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "scalar" => Some(Self::Scalar),
            "avx2" => Some(Self::Avx2),
            "avx-vnni" | "avxvnni" => Some(Self::AvxVnni),
            _ => None,
        }
    }

    /// Whether this level can run here: CPU and OS support, and compiled into this build.
    pub fn supported(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => leleka_cpu_sys::avx2_available(),
            #[cfg(target_arch = "x86_64")]
            Self::AvxVnni => leleka_cpu_sys::avxvnni_available(),
            #[cfg(not(target_arch = "x86_64"))]
            Self::Avx2 | Self::AvxVnni => false,
        }
    }

    /// The highest supported level.
    pub fn detect_best() -> Self {
        Self::ALL
            .iter()
            .rev()
            .copied()
            .find(|isa| isa.supported())
            .unwrap_or(Self::Scalar)
    }
}

impl fmt::Display for Isa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Why a [`Dispatch`] could not be built.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DispatchError {
    /// The requested level is not available on this CPU, OS or build.
    Unsupported(Isa),
    /// The environment value is not a known level name.
    UnknownLevel(String),
}

impl fmt::Display for DispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(isa) => write!(f, "kernel level {isa} is not supported here"),
            Self::UnknownLevel(text) => {
                write!(
                    f,
                    "unknown value {text:?} for {ISA_ENV} (use scalar, avx2 or avx-vnni)"
                )
            }
        }
    }
}

impl std::error::Error for DispatchError {}

type DotI8 = fn(&[i8], &[i8]) -> Result<i32, KernelError>;
type DotI4 = fn(&[u8], &[i8]) -> Result<i32, KernelError>;
type DotMx = fn(&[u8], &[u8]) -> Result<f32, KernelError>;
type IsumsMx = fn(&[u8], &[u8], &mut [i32]) -> Result<(), KernelError>;

/// A resolved set of kernels for one level. Cheap to copy; resolve once at startup.
#[derive(Clone, Copy)]
pub struct Dispatch {
    isa: Isa,
    dot_i8i8: DotI8,
    dot_i4i8: DotI4,
    dot_mxfp4_q8_0: DotMx,
    isums_mxfp4_q8_0: IsumsMx,
}

impl fmt::Debug for Dispatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dispatch").field("isa", &self.isa).finish()
    }
}

impl Dispatch {
    /// The highest level this CPU, OS and build support.
    pub fn best() -> Self {
        Self::with_isa(Isa::detect_best()).expect("a detected level is supported")
    }

    /// A specific level, refused when it cannot run here.
    pub fn with_isa(isa: Isa) -> Result<Self, DispatchError> {
        if !isa.supported() {
            return Err(DispatchError::Unsupported(isa));
        }
        let (dot_i8i8, dot_i4i8, dot_mxfp4_q8_0, isums_mxfp4_q8_0): (DotI8, DotI4, DotMx, IsumsMx) =
            match isa {
                Isa::Scalar => (
                    leleka_cpu_sys::dot_i8i8_scalar,
                    leleka_cpu_sys::dot_i4i8_scalar,
                    leleka_cpu_sys::dot_mxfp4_q8_0_scalar,
                    leleka_cpu_sys::mxfp4_q8_0_isums_scalar,
                ),
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => (
                    leleka_cpu_sys::dot_i8i8_avx2,
                    leleka_cpu_sys::dot_i4i8_avx2,
                    leleka_cpu_sys::dot_mxfp4_q8_0_avx2,
                    leleka_cpu_sys::mxfp4_q8_0_isums_avx2,
                ),
                #[cfg(target_arch = "x86_64")]
                Isa::AvxVnni => (
                    leleka_cpu_sys::dot_i8i8_avxvnni,
                    leleka_cpu_sys::dot_i4i8_avxvnni,
                    leleka_cpu_sys::dot_mxfp4_q8_0_avxvnni,
                    leleka_cpu_sys::mxfp4_q8_0_isums_avxvnni,
                ),
                #[cfg(not(target_arch = "x86_64"))]
                Isa::Avx2 | Isa::AvxVnni => return Err(DispatchError::Unsupported(isa)),
            };
        Ok(Self {
            isa,
            dot_i8i8,
            dot_i4i8,
            dot_mxfp4_q8_0,
            isums_mxfp4_q8_0,
        })
    }

    /// Resolve from an optional request string (the value of [`ISA_ENV`]): `None` or empty means
    /// the best level; a name forces exactly that level and fails if it cannot run, so a forced
    /// level never silently becomes another one.
    pub fn from_request(request: Option<&str>) -> Result<Self, DispatchError> {
        match request.map(str::trim) {
            None | Some("") => Ok(Self::best()),
            Some(text) => match Isa::parse(text) {
                Some(isa) => Self::with_isa(isa),
                None => Err(DispatchError::UnknownLevel(text.to_owned())),
            },
        }
    }

    /// Resolve from the process environment ([`ISA_ENV`]).
    pub fn from_env() -> Result<Self, DispatchError> {
        Self::from_request(std::env::var(ISA_ENV).ok().as_deref())
    }

    /// The level these kernels run at.
    pub fn isa(&self) -> Isa {
        self.isa
    }

    /// Exact `sum(w[i] * x[i])`; activations must be in `[-127, 127]` for SIMD levels to equal the
    /// scalar level (see the kernel contract in `leleka_cpu.h`).
    pub fn dot_i8i8(&self, w: &[i8], x: &[i8]) -> Result<i32, KernelError> {
        (self.dot_i8i8)(w, x)
    }

    /// Exact dot of packed int4 weights (`value = nibble - 8`, element `2k` in the low nibble of
    /// byte `k`) with int8 activations.
    pub fn dot_i4i8(&self, w4: &[u8], x: &[i8]) -> Result<i32, KernelError> {
        (self.dot_i4i8)(w4, x)
    }

    /// MXFP4 weights (`x`: 17-byte ggml blocks) times Q8_0 activations (`y`: 34-byte ggml blocks).
    /// The per-block integer sums are exact at every level; blocks are combined in float, so levels
    /// differ only by float summation order (see `csrc/leleka_cpu.h`).
    pub fn dot_mxfp4_q8_0(&self, x: &[u8], y: &[u8]) -> Result<f32, KernelError> {
        (self.dot_mxfp4_q8_0)(x, y)
    }

    /// The exact per-block integer sums behind [`Dispatch::dot_mxfp4_q8_0`], for testing.
    pub fn mxfp4_q8_0_block_sums(
        &self,
        x: &[u8],
        y: &[u8],
        out: &mut [i32],
    ) -> Result<(), KernelError> {
        (self.isums_mxfp4_q8_0)(x, y, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_is_always_available_and_best_is_supported() {
        assert!(Isa::Scalar.supported());
        let best = Dispatch::best();
        assert!(best.isa().supported());
        assert!(
            Isa::ALL
                .iter()
                .all(|isa| *isa <= best.isa() || !isa.supported())
        );
    }

    #[test]
    fn requests_force_exactly_the_named_level_or_fail() {
        assert_eq!(
            Dispatch::from_request(Some("scalar")).unwrap().isa(),
            Isa::Scalar
        );
        assert_eq!(
            Dispatch::from_request(Some(" SCALAR ")).unwrap().isa(),
            Isa::Scalar
        );
        assert_eq!(
            Dispatch::from_request(None).unwrap().isa(),
            Isa::detect_best()
        );
        assert_eq!(
            Dispatch::from_request(Some("")).unwrap().isa(),
            Isa::detect_best()
        );
        assert_eq!(
            Dispatch::from_request(Some("avx9000")).unwrap_err(),
            DispatchError::UnknownLevel("avx9000".into())
        );
        for isa in [Isa::Avx2, Isa::AvxVnni] {
            let result = Dispatch::from_request(Some(isa.name()));
            if isa.supported() {
                assert_eq!(result.unwrap().isa(), isa);
            } else {
                assert_eq!(result.unwrap_err(), DispatchError::Unsupported(isa));
            }
        }
    }

    #[test]
    fn names_round_trip() {
        for isa in Isa::ALL {
            assert_eq!(Isa::parse(isa.name()), Some(isa));
        }
        assert_eq!(Isa::parse("avxvnni"), Some(Isa::AvxVnni));
    }
}
