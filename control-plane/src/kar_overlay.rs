//! Experimental higher-precision KAR records for selected tensors of an
//! already verified base archive. This does not install a serving overlay.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    gguf, gguf_f32_stream, kar, kar_codec, kar_sample, kar_stream_encode, kar_writer,
    model::Manifest,
};

#[derive(Deserialize)]
struct Candidates {
    schema: String,
    source_archive_sha256: String,
    proposed_levels: u8,
    records: Vec<Candidate>,
}

#[derive(Deserialize)]
struct Candidate {
    name: String,
    elements: u64,
}

#[derive(Deserialize)]
struct BaseProvenance {
    schema: String,
    #[serde(default)]
    ple_part_elements: Option<u64>,
    archive_sha256: String,
    derived_f32_sha256: String,
    derived_f32_bytes: u64,
    shards: Vec<BaseShard>,
    tensors: Vec<BaseTensor>,
    #[serde(default)]
    partitioned_tensors: Vec<PartitionedTensor>,
}

#[derive(Deserialize)]
struct PartitionedTensor {
    parent_name: String,
    parent_dimensions: Vec<u64>,
    source_kind: u32,
    parts: Vec<PartitionPart>,
}

#[derive(Deserialize)]
struct PartitionPart {
    name: String,
    dimensions: Vec<u64>,
    source_byte_offset: u64,
    source_bytes: u64,
    source_sha256: String,
    derived_offset: u64,
    derived_bytes: u64,
    f32_sha256: String,
}

#[derive(Deserialize)]
struct BaseShard {
    name: String,
    gguf_sha256: String,
    gguf_bytes: u64,
}

#[derive(Deserialize)]
struct BaseTensor {
    name: String,
    source_kind: u32,
    source_sha256: String,
    derived_offset: u64,
    derived_bytes: u64,
    f32_sha256: String,
}

#[derive(Deserialize)]
struct OverlayProvenance {
    schema: String,
    base_archive_sha256: String,
    overlay_archive_sha256: String,
    levels: u8,
    records: Vec<OverlayRecord>,
}

#[derive(Deserialize)]
struct OverlayRecord {
    name: String,
    derived_offset: u64,
    f32_sha256: String,
    section_bytes: u64,
    relative_l2: f64,
}

/// A verified mapping for a future GPU loader. It does not decode or enable
/// the experimental overlay for serving.
#[derive(Serialize)]
pub struct Resolution {
    pub schema: &'static str,
    pub base_archive_sha256: String,
    pub overlay_archive_sha256: String,
    pub records: Vec<ResolvedRecord>,
    pub replacement_count: usize,
}

#[derive(Serialize)]
pub struct ResolvedRecord {
    pub name: String,
    pub archive: &'static str,
    pub archive_index: usize,
    pub source_offset: u64,
    pub source_sha256: String,
    pub dimensions: Vec<u64>,
}

#[derive(Serialize)]
pub struct Comparison {
    pub schema: &'static str,
    pub base_archive_sha256: String,
    pub overlay_archive_sha256: String,
    pub verification: &'static str,
    pub records: Vec<ComparedRecord>,
}

#[derive(Serialize)]
pub struct ComparedRecord {
    pub name: String,
    pub elements: u64,
    pub base_relative_l2: f64,
    pub overlay_relative_l2: f64,
}

#[derive(Clone)]
struct Location {
    path: PathBuf,
    absolute: u64,
    kind: u32,
    source_bytes: u64,
    dimensions: Vec<u64>,
}

struct CandidateSource<'a> {
    location: Location,
    source_sha256: &'a str,
    f32_sha256: &'a str,
    derived_offset: u64,
    derived_bytes: u64,
}

struct Prepared {
    name: String,
    dimensions: Vec<u64>,
    source_offset: u64,
    f32_sha256: [u8; 32],
    section_path: PathBuf,
    section_bytes: u64,
    section_sha256: [u8; 32],
    relative_l2: f64,
}

struct Staging(PathBuf);

struct PendingArchive {
    path: PathBuf,
    committed: bool,
}

pub struct Summary {
    pub archive_bytes: u64,
    pub archive_sha256: [u8; 32],
    pub record_count: usize,
    pub maximum_relative_l2: f64,
    pub provenance_path: PathBuf,
}

mod sidecar_and_tensor_locations;
#[allow(unused_imports)]
pub use sidecar_and_tensor_locations::*;
mod base_provenance;
#[allow(unused_imports)]
pub use base_provenance::*;
mod resolve_verified;
#[allow(unused_imports)]
pub use resolve_verified::*;
mod encode_overlay;
#[allow(unused_imports)]
pub use encode_overlay::*;
mod prepare;
#[allow(unused_imports)]
pub use prepare::*;
mod compare;
#[allow(unused_imports)]
pub use compare::*;
mod write_provenance;
#[allow(unused_imports)]
pub use write_provenance::*;
