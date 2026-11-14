//! The opt-in model of the experimental kernels: Mode and the OptIn set (all off by default), the Program
//! catalogue and the modes each needs, the pin / seal admission gates (fail closed), ExperimentalError, grid helpers.

use super::{
    CVEC_ENTRIES, CVEC_PTX, Entry, Error, ExperimentalError, KEYLESS_ENTRIES, KEYLESS_PTX, KV_Q4_ENTRIES, KV_Q4_PTX,
    KV_Q8_ENTRIES, KV_Q8_PTX, KV_STREAM_ENTRIES, KV_STREAM_PTX, MAX_GRID_X, MAX_GRID_YZ, Mode, OptIn, PINS, Program,
    PtxPin, QSA_ATTN_ENTRIES, QSA_ATTN_PTX, Result, fmt, qwen_ffi,
};

impl Mode {
    pub const ALL: [Mode; 6] =
        [Mode::KvQ40, Mode::KvK8V4, Mode::KvRotatedInt8, Mode::KeylessVOnly, Mode::KvStreamed, Mode::ControlVectors];
    pub const fn name(self) -> &'static str {
        match self {
            Self::KvQ40 => "kv-q4_0",
            Self::KvK8V4 => "kv-k8v4",
            Self::KvRotatedInt8 => "kv-int8-rotated",
            Self::KeylessVOnly => "keyless-v-only",
            Self::KvStreamed => "kv-streamed",
            Self::ControlVectors => "control-vectors",
        }
    }
    pub(super) const fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

impl OptIn {
    pub const NONE: OptIn = OptIn { bits: 0 };
    pub fn with(mut self, mode: Mode) -> Self {
        self.bits |= mode.bit();
        self
    }
    pub fn is_enabled(&self, mode: Mode) -> bool {
        self.bits & mode.bit() != 0
    }
    pub fn is_empty(&self) -> bool {
        self.bits == 0
    }
    pub fn modes(&self) -> impl Iterator<Item = Mode> + '_ {
        Mode::ALL.into_iter().filter(|m| self.is_enabled(*m))
    }
    /// Whether any mode that needs `program` is enabled.
    pub fn enables(&self, program: Program) -> bool {
        program.needed_by().iter().any(|m| self.is_enabled(*m))
    }
    /// Stable text for a configuration digest: empty when nothing is enabled, otherwise the sorted mode names.
    pub fn digest_text(&self) -> String {
        self.modes().map(Mode::name).collect::<Vec<_>>().join(",")
    }
}

impl Program {
    pub const ALL: [Program; 6] =
        [Program::KvQ4, Program::KvQ8, Program::KvStream, Program::Keyless, Program::QsaAttn, Program::Cvec];
    pub const fn name(self) -> &'static str {
        match self {
            Self::KvQ4 => "kv_q4",
            Self::KvQ8 => "kv_q8",
            Self::KvStream => "kv_stream",
            Self::Keyless => "keyless",
            Self::QsaAttn => "qsa_attn",
            Self::Cvec => "cvec",
        }
    }
    /// The modes any one of which makes the program reachable.
    pub const fn needed_by(self) -> &'static [Mode] {
        match self {
            Self::KvQ4 => &[Mode::KvQ40, Mode::KvK8V4, Mode::KvRotatedInt8],
            Self::KvQ8 => &[Mode::KvK8V4, Mode::KvRotatedInt8, Mode::KeylessVOnly],
            Self::KvStream => &[Mode::KvStreamed],
            Self::Keyless => &[Mode::KeylessVOnly],
            Self::QsaAttn => &[Mode::KvQ40, Mode::KvK8V4, Mode::KeylessVOnly],
            Self::Cvec => &[Mode::ControlVectors],
        }
    }
    pub fn ptx(self) -> &'static [u8] {
        match self {
            Self::KvQ4 => KV_Q4_PTX,
            Self::KvQ8 => KV_Q8_PTX,
            Self::KvStream => KV_STREAM_PTX,
            Self::Keyless => KEYLESS_PTX,
            Self::QsaAttn => QSA_ATTN_PTX,
            Self::Cvec => CVEC_PTX,
        }
    }
    pub const fn pin(self) -> &'static PtxPin {
        &PINS[self as usize]
    }
    /// The checked-in CUDA C++ source of the program (a literal port of the named Original file).
    pub const fn source(self) -> &'static str {
        match self {
            Self::KvQ4 => include_str!("../experimental_kv_q4.cu"),
            Self::KvQ8 => include_str!("../experimental_kv_q8.cu"),
            Self::KvStream => include_str!("../experimental_kv_stream.cu"),
            Self::Keyless => include_str!("../experimental_keyless.cu"),
            Self::QsaAttn => include_str!("../experimental_qsa_attn.cu"),
            Self::Cvec => include_str!("../experimental_cvec.cu"),
        }
    }
    pub fn entries(self) -> &'static [Entry] {
        match self {
            Self::KvQ4 => &KV_Q4_ENTRIES,
            Self::KvQ8 => &KV_Q8_ENTRIES,
            Self::KvStream => &KV_STREAM_ENTRIES,
            Self::Keyless => &KEYLESS_ENTRIES,
            Self::QsaAttn => &QSA_ATTN_ENTRIES,
            Self::Cvec => &CVEC_ENTRIES,
        }
    }
}
impl fmt::Display for ExperimentalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::NotEnabled(program) => {
                write!(f, "experimental program {program} is off: enable one of its modes explicitly")
            }
            Self::Unpinned(program) => write!(
                f,
                "experimental program {program} PTX is not pinned for its checked-in source \
                 (TODO-ROOT: pin zero, PTX bytes or source digest differ)"
            ),
            Self::Driver(error) => write!(f, "{error}"),
        }
    }
}
impl std::error::Error for ExperimentalError {}
impl From<Error> for ExperimentalError {
    fn from(error: Error) -> Self {
        Self::Driver(error)
    }
}
pub(crate) fn invalid<T>(message: &'static str) -> Result<T> {
    Err(ExperimentalError::Invalid(message))
}

/// Fail closed: zero pins, malformed bytes or a digest mismatch all refuse.
pub fn admit_ptx(program: Program, ptx: &'static [u8], pin: &PtxPin) -> Result<()> {
    let refuse = ExperimentalError::Unpinned(program.name());
    if pin.source_sha256 == [0; 32] || pin.ptx_sha256 == [0; 32] {
        return Err(refuse);
    }
    if ptx.len() < 2 || ptx.last() != Some(&0) || ptx[..ptx.len() - 1].contains(&0) || !ptx.is_ascii() {
        return Err(refuse);
    }
    if qwen_ffi::sha256(&ptx[..ptx.len() - 1]) != pin.ptx_sha256 {
        return Err(refuse);
    }
    Ok(())
}

/// Whether the PTX pinned for `program` was built from the checked-in `.cu` (the pin's `source_sha256` is the
/// digest of that source).
pub fn source_is_sealed(program: Program) -> bool {
    qwen_ffi::sha256(program.source().as_bytes()) == program.pin().source_sha256
}

/// All gates in order: opt-in, the PTX pin, then the source seal. No driver call happens before all pass.
pub fn admit(program: Program, opt_in: &OptIn) -> Result<()> {
    if !opt_in.enables(program) {
        return Err(ExperimentalError::NotEnabled(program.name()));
    }
    admit_ptx(program, program.ptx(), program.pin())?;
    if !source_is_sealed(program) {
        return Err(ExperimentalError::Unpinned(program.name()));
    }
    Ok(())
}

pub(super) fn grid_x(blocks: u64) -> Result<u32> {
    if blocks == 0 || blocks > MAX_GRID_X {
        return invalid("experimental launch grid exceeds the CUDA x limit (or is empty)");
    }
    Ok(blocks as u32)
}
pub(super) fn grid_yz(value: u64) -> Result<u32> {
    if value == 0 || value > MAX_GRID_YZ {
        return invalid("experimental launch grid exceeds the CUDA y/z limit (or is empty)");
    }
    Ok(value as u32)
}
