//! Control vectors (`include/strata/kernels/cvec.hpp`, `load_control_vectors` in
//! `src/program/generate.cpp`): a steering direction added to, or projected out of, the residual
//! stream after chosen layers, loaded from llama.cpp control-vector GGUF files.
//!
//! This is the host side: reading the files and building the `dir` / `s` tables the kernel
//! uploads. The tables are bit-exact against the Original's loader (golden fixture compiled from
//! the verbatim function, `oracle/gen_cvec_fixtures.cpp`). The device side
//! (`h <- h + d` / `h <- h - s (h.v) v`) is a kernel and stays with the engine.
//!
//! * `add`:     `d_l` = sum over files of `scale * direction.<l>`; the table row is `d_l`, `s_l = 1`.
//! * `project`: `v_l = d_l / |d_l|`, `s_l = |d_l|` (norm in `f64`).
//! * layer 0 has no direction; `direction.<l>` with `l >= n_layers` is ignored (as in llama.cpp).
//! * `single:L` (project mode only) uses layer `L`'s direction at every steered layer.

/// The tensor facts the loader needs.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorTensor {
    pub name: String,
    /// ggml type id (0 = F32).
    pub kind: u32,
    pub elements: u64,
    /// Present for F32 tensors.
    pub values: Vec<f32>,
}

/// A parsed control-vector GGUF.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorFile {
    pub architecture: Option<String>,
    pub model_hint: Option<String>,
    pub tensors: Vec<VectorTensor>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Project,
    Add,
}

/// The loader's options (`--cvec-mode`, `--cvec-dir`, `--control-vector-layer-range`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// `<= 0`: layer 1 (layer 0 has no direction).
    pub first: i32,
    /// `<= 0` or `>= n_layers`: the last layer.
    pub last: i32,
    pub mode: Mode,
    /// `single:L` (project mode): layer L's direction at every steered layer; `-1` = per layer.
    pub single: i32,
}

/// What the kernel uploads.
#[derive(Clone, Debug, PartialEq)]
pub struct Tables {
    /// `n_layers * n_embd`: project = the unit `v_l`, add = `d_l`; zero rows elsewhere.
    pub dir: Vec<f32>,
    /// `n_layers`: project = `s_l`, add = 1, 0 = the layer is not steered.
    pub s: Vec<f32>,
    pub mode: Mode,
    pub first: i32,
    pub last: i32,
    pub steered: usize,
    /// What `INFO` reports: `project:1-47`, `add:2-3`, `project:1-47:single12`.
    pub summary: String,
    /// Non-fatal remarks (a vector made for another model).
    pub warnings: Vec<String>,
}

#[cfg(test)]
mod tests;

mod impl_cursor;
#[allow(unused_imports)]
pub use impl_cursor::*;
mod build_tables;
#[allow(unused_imports)]
pub use build_tables::*;
