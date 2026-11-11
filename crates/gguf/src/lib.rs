//! Bounded GGUF reader for the Leleka CPU runtime.
//!
//! Reads the header (metadata and tensor directory) of a GGUF file from any `Read`, never the tensor
//! data, and validates everything the runtime later relies on: sizes against the file length, tensor
//! types against known block geometry, offsets against alignment, overlap and the end of the file.
//! Allocation is bounded by the file size and fixed limits, so a hostile header cannot ask for more
//! memory than the file could possibly contain. No dependencies and no `unsafe`.
//!
//! Format: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md> (versions 2 and 3, little endian).

use std::collections::HashSet;
use std::fmt;
use std::io::Read;

pub mod inventory;

/// Default tensor data alignment when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Limits that bound allocation while reading an untrusted header.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_metadata: u64,
    pub max_tensors: u64,
    pub max_string_bytes: u64,
    pub max_array_len: u64,
    pub max_dims: u32,
    pub max_array_depth: u32,
    /// Check that every tensor lies inside the file. Turn off only to inspect the header of a file
    /// that is still being written; the result then proves nothing about the tensor data.
    pub check_data_range: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_metadata: 1 << 20,
            max_tensors: 1 << 20,
            max_string_bytes: 1 << 24,
            max_array_len: 1 << 24,
            max_dims: 8,
            max_array_depth: 4,
            check_data_range: true,
        }
    }
}

/// One entry of the tensor directory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dimension 0 (the row length) varies fastest.
    pub dims: Vec<u64>,
    pub tensor_type: TensorType,
    /// Offset from the start of the tensor data section.
    pub offset: u64,
    pub elements: u64,
    pub bytes: u64,
}

mod error;
pub use error::GgufError;
mod value;
pub use value::Value;
mod tensor_type;
pub use tensor_type::TensorType;
mod file;
pub use file::Gguf;
mod reader;
use reader::Reader;
