//! The engine of the NPU service: model weights, compiled graphs, and one product at a time.

use crate::expand::{self, Format, GROUP};
use crate::graph;
use leleka_gguf::{Gguf, TensorType};
use leleka_openvino::{Compiled, Core, Element, OpenVino, Request, Tensor};
use leleka_shm::{ReadMap, Shared};
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Row counts the compiled graphs are specialised for; a product is padded up to the next one.
pub const BUCKETS: [usize; 8] = [32, 64, 128, 256, 512, 1024, 2048, 4096];

#[derive(Clone, Debug)]
pub struct Options {
    /// `openvino_c.dll` (the directory of the other OpenVINO files must be on the loader path).
    pub openvino_dll: PathBuf,
    /// `NPU`, or `CPU` / `GPU` for testing on machines without one.
    pub device: String,
    pub model: PathBuf,
    /// The region file shared with the client; the service maps it.
    pub shm: PathBuf,
    /// Where OpenVINO keeps compiled graphs between runs, if anywhere.
    pub cache_dir: Option<PathBuf>,
}

/// One product to run: `y = x . W^T` for the tensor `name` (and one expert of a stacked tensor).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Product {
    pub name: String,
    pub expert: Option<usize>,
    pub rows: usize,
    pub in_offset: usize,
    pub out_offset: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Done {
    pub micros: u64,
    pub bucket: usize,
    /// The weight needed its scales boosted (see `expand::normalize_scales`): the per-column shifts follow
    /// the result in the shared region, one byte per column, and the client divides column `c` by `2^shift[c]`.
    pub shifted: bool,
}

/// The model file: tensors found by name, bytes borrowed from the mapping.
struct Weights {
    gguf: Gguf,
    map: ReadMap,
}

/// A weight's shape and storage.
struct Matrix<'a> {
    format: Format,
    n: usize,
    k: usize,
    bytes: &'a [u8],
}

struct Slot {
    request: Request,
    x: Tensor,
    w: Tensor,
    s: Tensor,
    /// The weight currently in `w` and `s`, so consecutive products with it skip the expansion.
    loaded: Option<(String, Option<usize>)>,
    /// Per-row scale shifts of the loaded weight (empty when none was needed).
    shifts: Vec<u8>,
}

/// Two slots per graph shape: while the device runs the product in one, the next product's weights are
/// expanded into the other.
struct Pair {
    slots: [Slot; 2],
    /// The slot a weight that is not loaded anywhere is expanded into.
    next: usize,
}

type Key = (usize, usize, usize);

/// OpenVINO objects: the compiled graphs and the slot pairs built on them.
struct Runtime {
    ov: Arc<OpenVino>,
    core: Core,
    device: String,
    graphs: HashMap<Key, Compiled>,
    index: HashMap<Key, usize>,
    pairs: Vec<Pair>,
}

pub struct Engine {
    runtime: Runtime,
    weights: Weights,
    shm: Shared,
    device_name: String,
    scratch: Vec<u8>,
    profile: Profile,
}

/// What a product needs resolved before it can run.
struct Plan<'a> {
    bucket: usize,
    matrix: Matrix<'a>,
    key: Key,
    id: (String, Option<usize>),
}

/// Time spent in each phase of `Engine::run_batch`, summed over products.
#[derive(Default)]
struct Profile {
    calls: u64,
    read_in: Duration,
    compile: Duration,
    expand: Duration,
    infer: Duration,
}

mod impl_weights;
#[allow(unused_imports)]
pub use impl_weights::*;
mod impl_engine;
#[allow(unused_imports)]
pub use impl_engine::*;
