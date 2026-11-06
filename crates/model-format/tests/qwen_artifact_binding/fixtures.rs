//! Independently constructed synthetic data from Speck143 v3, not product output.
use crate::gguf::{Summary, TensorIndex, TensorInfo, VerifiedGgufFile};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::{Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

pub const FORMATS: [(u32, u64, u64); 13] = [
    (0, 1, 4),
    (1, 1, 2),
    (8, 32, 34),
    (12, 256, 144),
    (13, 256, 176),
    (14, 256, 210),
    (18, 256, 98),
    (20, 32, 18),
    (21, 256, 110),
    (22, 256, 82),
    (23, 256, 136),
    (30, 1, 2),
    (42, 64, 18),
];

#[derive(Clone)]
pub enum Meta {
    U16(u16),
    I32(i32),
    U64(u64),
    F32(f32),
    Text(String),
    U64s(Vec<u64>),
    Texts(Vec<String>),
}

pub struct TinyOwner {
    pub directory: PathBuf,
    pub path: PathBuf,
    pub tensors: Vec<TensorInfo>,
    pub payloads: Vec<Vec<u8>>,
    pub bytes: Vec<u8>,
    metadata_locations: BTreeMap<String, MetadataLocation>,
}
#[derive(Clone, Copy)]
struct MetadataLocation {
    key: usize,
    value: usize,
    kind: u32,
}

mod geometry_fn;
#[allow(unused_imports)]
pub use geometry_fn::geometry;
#[allow(unused_imports)]
pub use geometry_fn::byte_len;
#[allow(unused_imports)]
pub use geometry_fn::logical_indexes;
#[allow(unused_imports)]
pub use geometry_fn::index;
mod metadata_fn;
#[allow(unused_imports)]
pub use metadata_fn::metadata;
#[allow(unused_imports)]
use metadata_fn::string;
mod impl_tinyowner;
