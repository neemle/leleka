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
pub const BUCKETS: [usize; 6] = [32, 64, 128, 256, 512, 1024];

#[derive(Clone, Debug)]
pub struct Options {
    /// `openvino_c.dll` (the directory of the other OpenVINO files must be on the loader path).
    pub openvino_dll: PathBuf,
    /// `NPU`, or `CPU` / `GPU` for testing on machines without one.
    pub device: String,
    pub model: PathBuf,
    /// The region file shared with the client; the service maps it.
    pub shm: PathBuf,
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

/// OpenVINO objects: the compiled graphs and the request slots built on them.
struct Runtime {
    ov: Arc<OpenVino>,
    core: Core,
    device: String,
    graphs: HashMap<(usize, usize, usize), Compiled>,
    slots: HashMap<(usize, usize, usize), Slot>,
}

fn ov_error(e: leleka_openvino::Error) -> String {
    e.to_string()
}

impl Runtime {
    fn slot(&mut self, k: usize, n: usize, bucket: usize) -> Result<&mut Slot, String> {
        let key = (k, n, bucket);
        if !self.slots.contains_key(&key) {
            if !self.graphs.contains_key(&key) {
                let (xml, bin) = graph::matmul_ir(bucket, k, n);
                let compiled = self
                    .core
                    .compile(&self.device, &xml, &bin)
                    .map_err(ov_error)?;
                self.graphs.insert(key, compiled);
            }
            let g = k / GROUP;
            let mut request = self.graphs[&key].request().map_err(ov_error)?;
            let x = Tensor::new(&self.ov, Element::F16, &[bucket as i64, k as i64])
                .map_err(ov_error)?;
            let w = Tensor::new(&self.ov, Element::I8, &[n as i64, g as i64, GROUP as i64])
                .map_err(ov_error)?;
            let s =
                Tensor::new(&self.ov, Element::F16, &[n as i64, g as i64, 1]).map_err(ov_error)?;
            request.set_input(0, &x).map_err(ov_error)?;
            request.set_input(1, &w).map_err(ov_error)?;
            request.set_input(2, &s).map_err(ov_error)?;
            self.slots.insert(
                key,
                Slot {
                    request,
                    x,
                    w,
                    s,
                    loaded: None,
                    shifts: Vec::new(),
                },
            );
        }
        Ok(self.slots.get_mut(&key).expect("inserted above"))
    }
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

impl Engine {
    pub fn new(options: &Options) -> Result<Self, String> {
        let ov = OpenVino::load(&options.openvino_dll).map_err(ov_error)?;
        let core = Core::new(&ov).map_err(ov_error)?;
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
                slots: HashMap::new(),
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

    /// Run one product. Activations are read from and the result written to the shared region as
    /// little-endian half floats: `rows * k` in, `rows * n` out.
    pub fn run(&mut self, p: &Product) -> Result<Done, String> {
        let started = Instant::now();
        let mut lap = Instant::now();
        let mut tick = |total: &mut Duration| {
            *total += lap.elapsed();
            lap = Instant::now();
        };
        if p.rows == 0 {
            return Err("a product needs at least one row".into());
        }
        let bucket = Self::bucket_for(p.rows).ok_or_else(|| {
            format!(
                "{} rows exceed the largest bucket {}",
                p.rows,
                BUCKETS[BUCKETS.len() - 1]
            )
        })?;
        let matrix = self.weights.matrix(&p.name, p.expert)?;
        let (n, k) = (matrix.n, matrix.k);
        let (in_bytes, out_bytes) = (p.rows * k * 2, p.rows * n * 2);

        let mut buffer = std::mem::take(&mut self.scratch);
        buffer.resize(in_bytes.max(out_bytes), 0);
        self.shm
            .read(p.in_offset, &mut buffer[..in_bytes])
            .map_err(|e| io_error("reading the activations", e))?;
        tick(&mut self.profile.read_in);

        let slot = self.runtime.slot(k, n, bucket)?;
        tick(&mut self.profile.compile);
        let id = (p.name.clone(), p.expert);
        if slot.loaded.as_ref() != Some(&id) {
            expand::expand_parallel(
                matrix.format,
                matrix.bytes,
                slot.w.bytes_mut().map_err(ov_error)?,
                slot.s.bytes_mut().map_err(ov_error)?,
            );
            tick(&mut self.profile.expand);
            slot.shifts = expand::normalize_scales(slot.s.bytes_mut().map_err(ov_error)?, n);
            if slot.shifts.iter().all(|s| *s == 0) {
                slot.shifts.clear();
            }
            slot.loaded = Some(id);
            tick(&mut self.profile.normalize);
        }
        slot.x.write(0, &buffer[..in_bytes]).map_err(ov_error)?;
        slot.x.bytes_mut().map_err(ov_error)?[in_bytes..].fill(0);
        tick(&mut self.profile.x_write);
        slot.request.infer().map_err(ov_error)?;
        tick(&mut self.profile.infer);
        slot.request
            .output(0)
            .map_err(ov_error)?
            .read(0, &mut buffer[..out_bytes])
            .map_err(ov_error)?;
        tick(&mut self.profile.out_read);
        self.shm
            .write(p.out_offset, &buffer[..out_bytes])
            .map_err(|e| io_error("writing the result", e))?;
        let shifted = !slot.shifts.is_empty();
        if shifted {
            self.shm
                .write(p.out_offset + out_bytes, &slot.shifts)
                .map_err(|e| io_error("writing the scale shifts", e))?;
        }
        self.scratch = buffer;
        tick(&mut self.profile.shm_write);
        self.profile.calls += 1;
        Ok(Done {
            micros: started.elapsed().as_micros() as u64,
            bucket,
            shifted,
        })
    }

    /// Where the time of all products so far went, one line.
    pub fn profile_report(&self) -> String {
        let p = &self.profile;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        format!(
            "{} products: read activations {:.0} ms | slot/compile {:.0} | expand weights {:.0} | scale shifts {:.0} | write activations {:.0} | infer {:.0} | read result {:.0} | write result {:.0}",
            p.calls,
            ms(p.read_in),
            ms(p.compile),
            ms(p.expand),
            ms(p.normalize),
            ms(p.x_write),
            ms(p.infer),
            ms(p.out_read),
            ms(p.shm_write)
        )
    }
}

/// Time spent in each phase of `Engine::run`, summed over products.
#[derive(Default)]
struct Profile {
    calls: u64,
    read_in: Duration,
    compile: Duration,
    expand: Duration,
    normalize: Duration,
    x_write: Duration,
    infer: Duration,
    out_read: Duration,
    shm_write: Duration,
}
