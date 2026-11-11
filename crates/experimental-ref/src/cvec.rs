//! Control vectors (`--control-vector[-scaled]`, `--cvec-mode`, `--cvec-dir`; `kernels/cvec.{hpp,cu}`,
//! `load_control_vectors` in `generate.cpp`): GGUF parsing, the per-layer direction/scale tables, and the
//! kernel's application to the hyper-connection residual streams.
//!
//! After layer `l`'s FFN write, every one of the `hc` residual streams `h` of every token becomes
//! * project: `h <- h - s_l (h . v_l) v_l` with `v_l = d / |d|`, `s_l = |d|` (the steered component is removed
//!   or, for `s != 1`, scaled);
//! * add: `h <- h + d` (llama.cpp's stock additive vector)
//!   for `l` in `[first, last]`; `d` is the sum over files of `scale * direction.<src>` with `src = l` or one fixed
//!   layer (`single:L`, project mode). Layer 0 has no direction.
//!
//! EXPERIMENTAL: steering changes model output by design. Off unless a vector is loaded; a loaded one is
//! switched per request (`on`); with the switch off and no pending write the kernel does nothing.

/// Threads of the kernel block and the register capacity of one stream (`n_embd <= 256 * 16`).
pub const THREADS: usize = 256;
pub const MAXK: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CvecError {
    /// GGUF structure: bad magic, version, truncated header, duplicate tensor, bad dims, array too long, ...
    Gguf(String),
    /// `general.architecture` is not `controlvector`.
    NotAControlVector(String),
    /// A `direction.<l>` tensor is not `n_embd` f32.
    BadTensor {
        file: String,
        tensor: String,
        n_embd: i64,
    },
    NoDirections(String),
    /// `--cvec-dir single:L` names a layer the vector has no direction for.
    NoSingleDirection(i64),
    /// No layer in `[first, last]` is steered.
    NothingSteered {
        first: i64,
        last: i64,
    },
    UnsupportedEmbd,
    BadTables,
}

// ------------------------------------------------------------------------------------------------ GGUF

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub ggml_type: u32,
    /// Byte range of the tensor data in the file (checked to lie inside it).
    pub data: std::ops::Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufFile {
    pub architecture: Option<String>,
    pub model_hint: Option<String>,
    pub tensors: Vec<GgufTensor>,
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

enum Meta {
    Str(String),
    Uint(u64),
    Other,
}

// ---------------------------------------------------------------------------------------------- tables

/// `--cvec-mode`: 0 project, 1 add (llama.cpp's default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CvecMode {
    Project = 0,
    Add = 1,
}

/// The loader's options (`Options::cvec_*`): `first`/`last` of `<= 0` mean the defaults `1` / last layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CvecOptions {
    pub first: i64,
    pub last: i64,
    pub mode: CvecMode,
    /// `--cvec-dir single:L` (project mode only); `-1` = per-layer.
    pub single: i64,
}

/// The tables `cvec_upload` takes plus the description the engine keeps (`Cvec`).
#[derive(Clone, Debug, PartialEq)]
pub struct CvecTables {
    /// `n_layers * n_embd`: project = the unit `v_l`, add = `d_l`; zero rows elsewhere.
    pub dir: Vec<f32>,
    /// `n_layers`: project = `s_l`, add = 1; 0 = the layer is not steered.
    pub s: Vec<f32>,
    pub mode: CvecMode,
    pub first: i64,
    pub last: i64,
    pub n_embd: i64,
    pub hc: i64,
    pub steered: Vec<bool>,
    /// What `INFO` reports.
    pub summary: String,
}

#[cfg(test)]
mod tests;

mod cvec_error_display_error;
#[allow(unused_imports)]
pub use cvec_error_display_error::*;
mod load_control_vectors;
#[allow(unused_imports)]
pub use load_control_vectors::*;
