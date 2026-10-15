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

impl Weights {
    fn matrix(&self, name: &str, expert: Option<usize>) -> Result<Matrix<'_>, String> {
        let info = self
            .gguf
            .tensor(name)
            .ok_or_else(|| format!("the model has no tensor {name}"))?;
        let format = match info.tensor_type {
            TensorType::Q8_0 => Format::Q8_0,
            TensorType::Mxfp4 => Format::Mxfp4,
            other => {
                return Err(format!(
                    "{name} is {other:?}; only Q8_0 and MXFP4 weights are supported"
                ));
            }
        };
        let k = *info.dims.first().ok_or("a tensor without dimensions")? as usize;
        if !k.is_multiple_of(GROUP) {
            return Err(format!("{name} has {k} columns, not a multiple of {GROUP}"));
        }
        let row_bytes = k / GROUP * format.block_bytes();
        let total_rows = info.dims[1..].iter().product::<u64>() as usize;
        let (first, n) = match expert {
            None => (0, total_rows),
            Some(e) => {
                if info.dims.len() != 3 || e >= info.dims[2] as usize {
                    return Err(format!("{name} has no expert {e}"));
                }
                let per = info.dims[1] as usize;
                (e * per, per)
            }
        };
        let start = self.gguf.absolute_offset(info) as usize + first * row_bytes;
        let bytes = self
            .map
            .as_bytes()
            .get(start..start + n * row_bytes)
            .ok_or_else(|| format!("{name} lies outside the model file"))?;
        Ok(Matrix {
            format,
            n,
            k,
            bytes,
        })
    }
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

fn ov_error(e: leleka_openvino::Error) -> String {
    e.to_string()
}

impl Runtime {
    fn make_slot(&self, key: Key) -> Result<Slot, String> {
        let (k, n, bucket) = key;
        let g = k / GROUP;
        let mut request = self.graphs[&key].request().map_err(ov_error)?;
        let x =
            Tensor::new(&self.ov, Element::F16, &[bucket as i64, k as i64]).map_err(ov_error)?;
        let w = Tensor::new(&self.ov, Element::I8, &[n as i64, g as i64, GROUP as i64])
            .map_err(ov_error)?;
        let s = Tensor::new(&self.ov, Element::F16, &[n as i64, g as i64, 1]).map_err(ov_error)?;
        request.set_input(0, &x).map_err(ov_error)?;
        request.set_input(1, &w).map_err(ov_error)?;
        request.set_input(2, &s).map_err(ov_error)?;
        Ok(Slot {
            request,
            x,
            w,
            s,
            loaded: None,
            shifts: Vec::new(),
        })
    }

    /// The index of the slot pair for a shape, compiling the graph on first use.
    fn pair(&mut self, key: Key) -> Result<usize, String> {
        if let Some(i) = self.index.get(&key) {
            return Ok(*i);
        }
        if !self.graphs.contains_key(&key) {
            let (xml, bin) = graph::matmul_ir(key.2, key.0, key.1);
            let compiled = self
                .core
                .compile(&self.device, &xml, &bin)
                .map_err(ov_error)?;
            self.graphs.insert(key, compiled);
        }
        let pair = Pair {
            slots: [self.make_slot(key)?, self.make_slot(key)?],
            next: 0,
        };
        self.pairs.push(pair);
        self.index.insert(key, self.pairs.len() - 1);
        Ok(self.pairs.len() - 1)
    }
}

/// Two distinct elements of a slice, mutably.
fn two_mut<T>(items: &mut [T], i: usize, j: usize) -> (&mut T, &mut T) {
    assert_ne!(i, j);
    if i < j {
        let (a, b) = items.split_at_mut(j);
        (&mut a[i], &mut b[0])
    } else {
        let (a, b) = items.split_at_mut(i);
        (&mut b[0], &mut a[j])
    }
}

/// Expand `matrix` into the slot's weight and scale tensors and record what it holds.
fn load(slot: &mut Slot, matrix: &Matrix<'_>, id: (String, Option<usize>)) -> Result<(), String> {
    expand::expand_parallel(
        matrix.format,
        matrix.bytes,
        slot.w.bytes_mut().map_err(ov_error)?,
        slot.s.bytes_mut().map_err(ov_error)?,
    );
    slot.shifts = expand::normalize_scales(slot.s.bytes_mut().map_err(ov_error)?, matrix.n);
    if slot.shifts.iter().all(|s| *s == 0) {
        slot.shifts.clear();
    }
    slot.loaded = Some(id);
    Ok(())
}

pub struct Engine {
    runtime: Runtime,
    weights: Weights,
    shm: Shared,
    device_name: String,
    scratch: Vec<u8>,
    profile: Profile,
}

fn io_error(what: &str, e: impl std::fmt::Display) -> String {
    format!("{what}: {e}")
}

/// What a product needs resolved before it can run.
struct Plan<'a> {
    bucket: usize,
    matrix: Matrix<'a>,
    key: Key,
    id: (String, Option<usize>),
}

fn plan<'a>(weights: &'a Weights, p: &Product) -> Result<Plan<'a>, String> {
    if p.rows == 0 {
        return Err("a product needs at least one row".into());
    }
    let bucket = Engine::bucket_for(p.rows).ok_or_else(|| {
        format!(
            "{} rows exceed the largest bucket {}",
            p.rows,
            BUCKETS[BUCKETS.len() - 1]
        )
    })?;
    let matrix = weights.matrix(&p.name, p.expert)?;
    let key = (matrix.k, matrix.n, bucket);
    Ok(Plan {
        bucket,
        matrix,
        key,
        id: (p.name.clone(), p.expert),
    })
}

impl Engine {
    pub fn new(options: &Options) -> Result<Self, String> {
        let ov = OpenVino::load(&options.openvino_dll).map_err(ov_error)?;
        let mut core = Core::new(&ov).map_err(ov_error)?;
        if let Some(dir) = &options.cache_dir {
            core = core.with_cache_dir(dir).map_err(ov_error)?;
        }
        let devices = core.devices().map_err(ov_error)?;
        if !devices.contains(&options.device) {
            return Err(format!(
                "OpenVINO has no device {}; it offers {devices:?}",
                options.device
            ));
        }
        let device_name = core
            .property(&options.device, "FULL_DEVICE_NAME")
            .unwrap_or_default();
        let file = File::open(&options.model).map_err(|e| io_error("cannot open the model", e))?;
        let size = file
            .metadata()
            .map_err(|e| io_error("cannot stat the model", e))?
            .len();
        let gguf = Gguf::read(BufReader::with_capacity(1 << 20, file), size)
            .map_err(|e| io_error("invalid GGUF", e))?;
        let map = ReadMap::open(&options.model).map_err(|e| io_error("cannot map the model", e))?;
        let shm =
            Shared::open(&options.shm).map_err(|e| io_error("cannot map the shared region", e))?;
        Ok(Self {
            runtime: Runtime {
                ov,
                core,
                device: options.device.clone(),
                graphs: HashMap::new(),
                index: HashMap::new(),
                pairs: Vec::new(),
            },
            weights: Weights { gguf, map },
            shm,
            device_name,
            scratch: Vec::new(),
            profile: Profile::default(),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// The bucket for `rows`, if the graphs cover it.
    pub fn bucket_for(rows: usize) -> Option<usize> {
        BUCKETS.iter().copied().find(|b| *b >= rows)
    }

    /// Run one product (see [`Engine::run_batch`]).
    pub fn run(&mut self, p: &Product) -> Result<Done, String> {
        self.run_batch(std::slice::from_ref(p))
            .pop()
            .expect("one result per product")
    }

    /// Run products one after another. Activations are read from and the result written to the shared region
    /// as little-endian half floats: `rows * k` in, `rows * n` out (plus the scale shifts, if any, after it).
    /// Knowing the next product, the weights it needs are expanded on a second thread while the device runs
    /// the current one.
    pub fn run_batch(&mut self, list: &[Product]) -> Vec<Result<Done, String>> {
        (0..list.len()).map(|i| self.run_at(list, i)).collect()
    }

    fn run_at(&mut self, list: &[Product], i: usize) -> Result<Done, String> {
        let started = Instant::now();
        let Self {
            runtime,
            weights,
            shm,
            scratch,
            profile,
            ..
        } = self;
        let p = &list[i];
        let cur = plan(weights, p)?;
        let (n, k) = (cur.matrix.n, cur.matrix.k);
        let (in_bytes, out_bytes) = (p.rows * k * 2, p.rows * n * 2);

        let mut buffer = std::mem::take(scratch);
        buffer.resize(in_bytes.max(out_bytes), 0);
        let lap = Instant::now();
        shm.read(p.in_offset, &mut buffer[..in_bytes])
            .map_err(|e| io_error("reading the activations", e))?;
        profile.read_in += lap.elapsed();

        // pairs for this product and the next one (compiling graphs the first time)
        let lap = Instant::now();
        let ci = runtime.pair(cur.key)?;
        let next = list.get(i + 1).and_then(|np| plan(weights, np).ok());
        let ni = match &next {
            Some(nx) => runtime.pair(nx.key).ok(),
            None => None,
        };
        profile.compile += lap.elapsed();

        // the slot for this product, expanding synchronously if nobody prefetched it
        let lap = Instant::now();
        let idx = {
            let pair = &mut runtime.pairs[ci];
            let found = (0..2).find(|s| pair.slots[*s].loaded.as_ref() == Some(&cur.id));
            let idx = match found {
                Some(s) => s,
                None => {
                    let s = pair.next;
                    load(&mut pair.slots[s], &cur.matrix, cur.id.clone())?;
                    s
                }
            };
            pair.next = 1 - idx;
            idx
        };
        profile.expand += lap.elapsed();

        // borrow the current slot and, if there is a next product to prepare, its target slot
        let (slot, target): (&mut Slot, Option<(&mut Slot, &Plan<'_>)>) = match (ni, &next) {
            (Some(ni), Some(nx)) if ni == ci => {
                let [a, b] = &mut runtime.pairs[ci].slots;
                let (cur_slot, other) = if idx == 0 { (a, b) } else { (b, a) };
                let wanted = other.loaded.as_ref() != Some(&nx.id);
                (cur_slot, wanted.then_some((other, nx)))
            }
            (Some(ni), Some(nx)) => {
                let (a, b) = two_mut(&mut runtime.pairs, ci, ni);
                let hit = (0..2).find(|s| b.slots[*s].loaded.as_ref() == Some(&nx.id));
                let target = if hit.is_some() {
                    None
                } else {
                    let t = b.next;
                    b.next = 1 - t;
                    Some((&mut b.slots[t], nx))
                };
                (&mut a.slots[idx], target)
            }
            _ => (&mut runtime.pairs[ci].slots[idx], None),
        };

        let lap = Instant::now();
        let outcome: Result<Done, String> = std::thread::scope(|scope| {
            let prefetch = target.map(|(tgt, nx)| {
                scope.spawn(move || {
                    // a failed prefetch leaves the slot unloaded; the product then loads it itself and
                    // reports the error
                    let _ = load(tgt, &nx.matrix, nx.id.clone());
                })
            });
            let result = (|| {
                slot.x.write(0, &buffer[..in_bytes]).map_err(ov_error)?;
                slot.x.bytes_mut().map_err(ov_error)?[in_bytes..].fill(0);
                slot.request.infer().map_err(ov_error)?;
                slot.request
                    .output(0)
                    .map_err(ov_error)?
                    .read(0, &mut buffer[..out_bytes])
                    .map_err(ov_error)?;
                shm.write(p.out_offset, &buffer[..out_bytes])
                    .map_err(|e| io_error("writing the result", e))?;
                let shifted = !slot.shifts.is_empty();
                if shifted {
                    shm.write(p.out_offset + out_bytes, &slot.shifts)
                        .map_err(|e| io_error("writing the scale shifts", e))?;
                }
                Ok(Done {
                    micros: 0,
                    bucket: cur.bucket,
                    shifted,
                })
            })();
            if let Some(handle) = prefetch {
                let _ = handle.join();
            }
            result
        });
        profile.infer += lap.elapsed();
        *scratch = buffer;
        profile.calls += 1;
        outcome.map(|mut done| {
            done.micros = started.elapsed().as_micros() as u64;
            done
        })
    }

    /// Where the time of all products so far went, one line.
    pub fn profile_report(&self) -> String {
        let p = &self.profile;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        format!(
            "{} products: read activations {:.0} ms | slots/compile {:.0} | expand weights (not prefetched) {:.0} | run on the device incl. prefetch {:.0}",
            p.calls,
            ms(p.read_in),
            ms(p.compile),
            ms(p.expand),
            ms(p.infer),
        )
    }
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
