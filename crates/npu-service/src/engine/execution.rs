//! Running the NPU engine: `new`, bucket choice (`bucket_for`), `run`, `run_batch` and `run_at`, reading activations,
//! choosing slots and opening the runtime.
//! Apart from `weights`, which holds the weights the engine runs.

use super::{
    BUCKETS, BufReader, Core, Done, Duration, Engine, File, Gguf, HashMap, Instant, OpenVino, Options, Pair, Plan,
    Product, Profile, ReadMap, Runtime, Shared, Slot, Weights, io_error, load, ov_error, plan, two_mut,
};

impl Engine {
    pub fn new(options: &Options) -> Result<Self, String> {
        let (runtime, device_name) = open_runtime(options)?;
        let file = File::open(&options.model).map_err(|e| io_error("cannot open the model", e))?;
        let size = file.metadata().map_err(|e| io_error("cannot stat the model", e))?.len();
        let gguf =
            Gguf::read(BufReader::with_capacity(1 << 20, file), size).map_err(|e| io_error("invalid GGUF", e))?;
        let map = ReadMap::open(&options.model).map_err(|e| io_error("cannot map the model", e))?;
        let shm = Shared::open(&options.shm).map_err(|e| io_error("cannot map the shared region", e))?;
        Ok(Self {
            runtime,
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

    pub(super) fn run_at(&mut self, list: &[Product], i: usize) -> Result<Done, String> {
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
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
        let (in_bytes, out_bytes) = (p.rows * cur.matrix.k * 2, p.rows * cur.matrix.n * 2);
        let mut buffer = std::mem::take(scratch);
        buffer.resize(in_bytes.max(out_bytes), 0);
        read_activations(shm, profile, p, &mut buffer[..in_bytes])?;
        let (ci, idx, upcoming) = choose_slots(runtime, weights, profile, (list, i), &cur)?;
        // borrow the current slot and, if there is a next product to prepare, its target slot
        let upcoming = upcoming.as_ref().map(|(ni, nx)| (*ni, nx));
        let (slot, target) = borrow_slots(&mut runtime.pairs, (ci, idx), upcoming);
        let lap = Instant::now();
        let io = (p, &mut buffer[..], (in_bytes, out_bytes, cur.bucket));
        let outcome = infer_with_prefetch(slot, target, shm, io);
        profile.infer += lap.elapsed();
        *scratch = buffer;
        profile.calls += 1;
        outcome.map(|done| stamped(done, started))
    }

    /// Where the time of all products so far went, one line.
    pub fn profile_report(&self) -> String {
        let p = &self.profile;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        format!(
            "{} products: read activations {:.0} ms | slots/compile {:.0} | expand weights (not prefetched) {:.0} | \
                run on the device incl. prefetch {:.0}",
            p.calls,
            ms(p.read_in),
            ms(p.compile),
            ms(p.expand),
            ms(p.infer),
        )
    }
}

/// The result with the time since `started`.
fn stamped(mut done: Done, started: Instant) -> Done {
    done.micros = started.elapsed().as_micros() as u64;
    done
}

/// The product's activations from the shared region into `buffer`.
fn read_activations(shm: &Shared, profile: &mut Profile, p: &Product, buffer: &mut [u8]) -> Result<(), String> {
    let lap = Instant::now();
    shm.read(p.in_offset, buffer)
        .map_err(|e| io_error("reading the activations", e))?;
    profile.read_in += lap.elapsed();
    Ok(())
}

/// The successor product's pair and plan, when it has one.
type Upcoming<'w> = Option<(usize, Plan<'w>)>;

/// The slot pair of the product and, when it has a successor, the successor's pair and plan (compiling graphs
/// the first time); the slot for this product, expanding synchronously if nobody prefetched it.
fn choose_slots<'w>(
    runtime: &mut Runtime,
    weights: &'w Weights,
    profile: &mut Profile,
    (list, i): (&[Product], usize),
    cur: &Plan<'_>,
) -> Result<(usize, usize, Upcoming<'w>), String> {
    let lap = Instant::now();
    let ci = runtime.pair(cur.key)?;
    let next = list.get(i + 1).and_then(|np| plan(weights, np).ok());
    let ni = next.as_ref().and_then(|nx| runtime.pair(nx.key).ok());
    profile.compile += lap.elapsed();
    let lap = Instant::now();
    let idx = current_slot(&mut runtime.pairs[ci], cur)?;
    profile.expand += lap.elapsed();
    Ok((ci, idx, ni.zip(next)))
}

/// The core, the device check and the device's name.
fn open_runtime(options: &Options) -> Result<(Runtime, String), String> {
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
    let device_name = core.property(&options.device, "FULL_DEVICE_NAME").unwrap_or_default();
    let runtime = Runtime {
        ov,
        core,
        device: options.device.clone(),
        graphs: HashMap::new(),
        index: HashMap::new(),
        pairs: Vec::new(),
    };
    Ok((runtime, device_name))
}

/// The slot of `pair` that holds the weight of `cur`, expanding it into the next slot if nobody prefetched it.
fn current_slot(pair: &mut Pair, cur: &Plan<'_>) -> Result<usize, String> {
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
    Ok(idx)
}

/// The current slot, and the slot the next product should be prefetched into (when it is not loaded already).
/// `upcoming` is the next product's pair and plan.
fn borrow_slots<'a, 'p>(
    pairs: &'a mut [Pair],
    (ci, idx): (usize, usize),
    upcoming: Option<(usize, &'p Plan<'p>)>,
) -> (&'a mut Slot, Option<(&'a mut Slot, &'p Plan<'p>)>) {
    match upcoming {
        Some((ni, nx)) if ni == ci => {
            let [a, b] = &mut pairs[ci].slots;
            let (cur_slot, other) = if idx == 0 { (a, b) } else { (b, a) };
            let wanted = other.loaded.as_ref() != Some(&nx.id);
            (cur_slot, wanted.then_some((other, nx)))
        }
        Some((ni, nx)) => {
            let (a, b) = two_mut(pairs, ci, ni);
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
        None => (&mut pairs[ci].slots[idx], None),
    }
}

/// Run the product on `slot` while the next product's weights are expanded on a second thread.
fn infer_with_prefetch(
    slot: &mut Slot,
    target: Option<(&mut Slot, &Plan<'_>)>,
    shm: &Shared,
    (p, buffer, sizes): (&Product, &mut [u8], (usize, usize, usize)),
) -> Result<Done, String> {
    std::thread::scope(|scope| {
        let prefetch = target.map(|(tgt, nx)| {
            scope.spawn(move || {
                // a failed prefetch leaves the slot unloaded; the product then loads it itself and
                // reports the error
                let _ = load(tgt, &nx.matrix, nx.id.clone());
            })
        });
        let result = infer_on_slot(slot, shm, (p, buffer), sizes);
        if let Some(handle) = prefetch {
            let _ = handle.join();
        }
        result
    })
}

/// Write the activations to the slot's input, infer, and write the result (and the scale shifts, if any).
fn infer_on_slot(
    slot: &mut Slot,
    shm: &Shared,
    (p, buffer): (&Product, &mut [u8]),
    (in_bytes, out_bytes, bucket): (usize, usize, usize),
) -> Result<Done, String> {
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
        bucket,
        shifted,
    })
}
