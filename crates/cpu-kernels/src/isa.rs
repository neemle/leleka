//! The kernel levels, their names and CPU support, and the error of choosing one.

#[allow(unused_imports)]
use super::*;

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
                write!(f, "unknown value {text:?} for {ISA_ENV} (use scalar, avx2 or avx-vnni)")
            }
        }
    }
}

impl std::error::Error for DispatchError {}
