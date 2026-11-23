//! KAR-2 container writer for already encoded tensors. Compression policy and
//! GGUF conversion are separate; this module never chooses a lossy precision.

use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

use sha2::{Digest, Sha256};

use crate::kar;

pub struct SourceIdentity<'a> {
    pub name: &'a str,
    pub architecture: &'a str,
    pub builder: &'a str,
    pub digest: [u8; 32],
    pub total_elements: u64,
    pub bytes: u64,
}

pub struct Tensor<'a> {
    pub name: &'a str,
    pub dims: &'a [u64],
    pub source_dtype: u8,
    pub source_digest: [u8; 32],
    pub source_offset: u64,
    pub data: TensorData<'a>,
}

pub enum TensorData<'a> {
    Raw(&'a [u8]),
    RawFile {
        path: &'a Path,
        offset: u64,
        bytes: u64,
    },
    Nested {
        group: u16,
        nesting: u8,
        planes_min: u8,
        planes_max: u8,
        scales: &'a [u16],
        books: &'a [&'a [u16]],
        planes: &'a [&'a [u32]],
    },
    /// Canonical KAR-2 section bytes produced by a tensor encoder. The writer
    /// checks layout, f16 values, zero padding, and the supplied section hash.
    NestedFile {
        group: u16,
        nesting: u8,
        planes_min: u8,
        planes_max: u8,
        levels: u8,
        path: &'a Path,
        offset: u64,
        bytes: u64,
        digest: [u8; 32],
    },
}

struct NestedLayout {
    n_padded: u64,
    section_bytes: u64,
    scales_offset: u64,
    books_offset: u64,
    planes_offset: u64,
    plane_stride: u32,
    payload_bits: u64,
}

struct Placed<'a> {
    tensor: &'a Tensor<'a>,
    name_offset: u32,
    n_elements: u64,
    n_padded: u64,
    section_offset: u64,
    section_bytes: u64,
    scales_offset: u64,
    books_offset: u64,
    planes_offset: u64,
    plane_stride: u32,
    payload_crc32: u32,
}

pub struct SectionSummary {
    pub bytes: u64,
    pub digest: [u8; 32],
}

#[derive(Clone, Copy)]
enum RegionRule {
    FiniteScale,
    FiniteBook,
    ZeroPadding,
}

#[cfg(test)]
mod tests;

mod archive_entry_points;
mod archive_file;
mod archive_plan;
#[allow(unused_imports)]
pub use archive_entry_points::*;
mod archive_write_steps;
#[allow(unused_imports)]
pub use archive_write_steps::*;
mod nested_layout;
#[allow(unused_imports)]
pub use nested_layout::*;
mod section_payload;
#[allow(unused_imports)]
pub use section_payload::*;
mod directory_record;
#[allow(unused_imports)]
pub use directory_record::*;
