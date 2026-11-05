//! Moved out of the parent module by STRA-338: impl Engine.

#[allow(unused_imports)]
use super::*;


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

    pub(super) fn run_at(&mut self, list: &[Product], i: usize) -> Result<Done, String> {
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
