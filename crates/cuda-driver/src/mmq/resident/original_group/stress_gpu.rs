//! Model-free stress of the grouped Original MMQ (gate/up -> SwiGLU -> down) with random routing counts (STRA-235).
//!
//! The failing layers of the 3080 laptop run `mul_mat_q` / `mul_mat_q_stream_k_fixup` (IQ3_S gate/up, IQ4_NL down) with
//! the stream-K grid of `sms` = 48 blocks. This test drives the same kernels through the synchronous group path with
//! random weights, and runs every random layer twice: with the normal grid and with one block per tile
//! (`LELEKA_MMQ_NO_STREAMK_FILE` present). A device fault (CUDA error 700) fails the test at once; a numerical
//! difference between the two grids beyond the summation-order tolerance fails it too. `STRESS_SMS` forces the SM count
//! the stream-K decomposition is planned for (48 = the 3080 laptop, 170 = the 5090), so the laptop's decomposition can
//! be exercised on any card.
//!
//! Run: `STRESS_SMS=48 STRESS_TRIALS=200 cargo test --release -p leleka-cuda-driver --features cuda-driver --lib --
//! --ignored --nocapture original_group_stream_k_stress`. Under `compute-sanitizer` the first out-of-bounds access
//! names the kernel.
use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Weight bytes of `blocks` quantized blocks: a small finite FP16 scale first, random payload after.
fn random_weight(rng: &mut Rng, bytes: usize, block: usize) -> Vec<u8> {
    let mut data: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
    for chunk in data.chunks_exact_mut(block) {
        // FP16 0x2C00 = 0.0625, jittered in the mantissa only
        let scale = 0x2C00u16 | (rng.below(256) as u16);
        chunk[..2].copy_from_slice(&scale.to_le_bytes());
    }
    data
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// The cumulative expert distribution with a power-law skew `alpha` (0 = uniform).
fn cumulative_weights(experts: usize, alpha: f64) -> Vec<f64> {
    let weights: Vec<f64> = (0..experts).map(|e| 1.0 / ((e + 3) as f64).powf(alpha)).collect();
    let total: f64 = weights.iter().sum();
    let mut cumulative = Vec::with_capacity(experts);
    let mut acc = 0.0;
    for w in &weights {
        acc += w / total;
        cumulative.push(acc);
    }
    cumulative
}

/// Ten distinct experts for one token.
fn choose_experts(rng: &mut Rng, cumulative: &[f64], experts: usize) -> [usize; 10] {
    let mut chosen = [usize::MAX; 10];
    let mut n = 0;
    while n < 10 {
        let u = f64::from(rng.unit());
        let e = cumulative.partition_point(|c| *c < u).min(experts - 1);
        if !chosen[..n].contains(&e) {
            chosen[n] = e;
            n += 1;
        }
    }
    chosen
}

/// (counts of the used experts in ascending id order, the source rows sorted per expert) for `tokens` rows with 10
/// distinct experts each, drawn from `experts` with a power-law skew `alpha` (0 = uniform).
fn route(rng: &mut Rng, tokens: u32, experts: usize, alpha: f64) -> (Vec<u32>, Vec<u32>) {
    let cumulative = cumulative_weights(experts, alpha);
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); experts];
    for token in 0..tokens {
        for e in choose_experts(rng, &cumulative, experts) {
            rows[e].push(token);
        }
    }
    let mut counts = Vec::new();
    let mut sorted = Vec::new();
    for list in rows.into_iter().filter(|l| !l.is_empty()) {
        counts.push(list.len() as u32);
        sorted.extend(list);
    }
    (counts, sorted)
}

/// The knobs of one run, from the environment.
struct Config {
    trials: u64,
    seed: u64,
    capacity: u32,
    experts: usize,
    tolerance: f32,
    gu_tolerance: f32,
}

impl Config {
    fn from_env() -> Self {
        Self {
            trials: env_u64("STRESS_TRIALS", 100),
            seed: env_u64("STRESS_SEED", 0x9e37_79b9_7f4a_7c15),
            capacity: env_u64("STRESS_CAPACITY", 2048) as u32,
            experts: env_u64("STRESS_EXPERTS", 512) as usize,
            tolerance: std::env::var("STRESS_TOLERANCE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(2e-3),
            gu_tolerance: std::env::var("STRESS_GU_TOLERANCE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1e-4),
        }
    }
}

/// One random layer: its routing and its activations.
struct Drawn {
    trial: u64,
    tokens: u32,
    alpha: f64,
    values: Vec<f32>,
    counts: Vec<u32>,
    rows: Vec<u32>,
}

impl Drawn {
    fn new(rng: &mut Rng, config: &Config, trial: u64) -> Self {
        let capacity = config.capacity;
        let experts = config.experts;
        let tokens = match rng.below(5) {
            0 => capacity,
            1 => capacity - 1 - rng.below(200) as u32,
            2 => 1 + rng.below(u64::from(capacity)) as u32,
            3 => 1 + rng.below(300) as u32,
            _ => 900 + rng.below(1100) as u32,
        }
        .min(capacity)
        .max(1);
        let alpha = [0.0, 0.4, 0.8, 1.2][rng.below(4) as usize];
        let used = (16 + rng.below((experts - 15) as u64) as usize).min(experts);
        let (counts, rows) = route(rng, tokens, used, alpha);
        let values: Vec<f32> = (0..tokens as usize * 2560).map(|_| rng.unit() * 2.0 - 1.0).collect();
        Self { trial, tokens, alpha, values, counts, rows }
    }

    fn max_count(&self) -> u32 {
        self.counts.iter().max().copied().unwrap_or(0)
    }
}

/// The group bank, the weight pool and the flag file that switches the stream-K grid off.
struct Harness<'c> {
    workspace: MmqWorkspace<'c>,
    pool: Vec<[DeviceBuffer<'c>; 3]>,
    formats: [MmqFormat; 3],
    flag: std::path::PathBuf,
    sms: u32,
}

impl<'c> Harness<'c> {
    fn open(context: &'c Context<'c>, config: &Config, flag: std::path::PathBuf, rng: &mut Rng) -> Self {
        let mut workspace = context.native_integer_iq3_mmq_original_formats_workspace().expect("workspace");
        let natural = workspace.experiment.as_ref().expect("experiment").sms;
        let sms = env_u64("STRESS_SMS", u64::from(natural)) as u32;
        workspace.experiment.as_mut().expect("experiment").sms = sms;
        workspace.enable_original_expert_groups(config.capacity).expect("group bank");
        let (capacity, trials, seed) = (config.capacity, config.trials, config.seed);
        eprintln!(
            "STRESS device sms {natural}, planned for {sms}, capacity {capacity}, trials {trials}, seed {seed:#x}"
        );
        let formats = [MmqFormat::Iq3SGateUp, MmqFormat::Iq3SGateUp, MmqFormat::Iq4NlDown];
        let pool = Self::weight_pool(context, formats, rng);
        Self { workspace, pool, formats, flag, sms }
    }

    fn weight_pool(context: &'c Context<'c>, formats: [MmqFormat; 3], rng: &mut Rng) -> Vec<[DeviceBuffer<'c>; 3]> {
        let gu = formats[0].layout(1).expect("gate/up layout");
        let down = formats[2].layout(1).expect("down layout");
        let mut pool: Vec<[DeviceBuffer<'_>; 3]> = Vec::new();
        for _ in 0..4 {
            let mut set = Vec::new();
            for (layout, bytes) in [(&gu, gu.raw_weight), (&gu, gu.raw_weight), (&down, down.raw_weight)] {
                let mut buffer = context.allocate(bytes).expect("weight buffer");
                buffer.copy_from(&random_weight(rng, bytes, layout.block_bytes)).expect("weight upload");
                set.push(buffer);
            }
            let [a, b, c]: [DeviceBuffer<'_>; 3] = set.try_into().ok().expect("three buffers");
            pool.push([a, b, c]);
        }
        pool
    }

    /// Run the layer once with the stream-K grid (`arm` 0) or one block per tile (`arm` 1).
    fn arm(&mut self, drawn: &Drawn, arm: usize, seed: u64) -> [Vec<f32>; 2] {
        if arm == 1 {
            std::fs::File::create(&self.flag).expect("flag");
        } else {
            let _ = std::fs::remove_file(&self.flag);
        }
        // the switch looks at the file at most every 250 ms
        std::thread::sleep(std::time::Duration::from_millis(300));
        match self.run_layer(drawn) {
            Ok(collected) => collected,
            Err(error) => panic!(
                "STRESS FAULT trial {} arm {arm} (1 = one block per tile): {error:?}; tokens {} experts {} alpha {} \
                 seed {seed:#x}; max count {}",
                drawn.trial,
                drawn.tokens,
                drawn.counts.len(),
                drawn.alpha,
                drawn.max_count()
            ),
        }
    }

    /// [gate/up products, down products] of the layer.
    fn run_layer(&mut self, drawn: &Drawn) -> Result<[Vec<f32>; 2]> {
        let mut collected: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut layer =
            self.workspace.prepare_original_expert_layer(&drawn.values, drawn.tokens, &drawn.counts, &drawn.rows)?;
        let mut staged = 0usize;
        for group_start in (0..drawn.counts.len()).step_by(16) {
            let n = (drawn.counts.len() - group_start).min(16);
            for _ in 0..n {
                let set = &self.pool[staged % self.pool.len()];
                layer.stage_expert(self.formats, [&set[0], &set[1], &set[2]])?;
                staged += 1;
            }
            let _ = layer.run_group()?;
            Self::collect_group(&layer, &mut collected)?;
            layer.finish_group()?;
        }
        layer.finish()?;
        Ok(collected)
    }

    fn collect_group(layer: &OriginalMmqLayer<'_, '_>, collected: &mut [Vec<f32>; 2]) -> Result<()> {
        let nr = (layer.bounds[layer.next + layer.staged] - layer.bounds[layer.next]) as usize;
        for (which, (index, floats)) in [(GU, nr * 1280), (D, nr * 2560)].into_iter().enumerate() {
            let mut bytes = vec![0u8; floats * 4];
            let start = if index == GU { layer.bounds[layer.next] as usize * 1280 * 4 } else { 0 };
            layer.bank()?.buffers[index].as_ref().ok_or(Error::ContextPoisoned)?.copy_to_range(start, &mut bytes)?;
            collected[which]
                .extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        }
        Ok(())
    }
}

/// The largest difference of each product between the two grids, relative to the output range.
fn relative_diffs(outputs: &[[Vec<f32>; 2]]) -> [f32; 2] {
    let mut diffs = [0f32; 2];
    for which in 0..2 {
        let (a, b) = (&outputs[0][which], &outputs[1][which]);
        assert_eq!(a.len(), b.len());
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        diffs[which] = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale;
    }
    diffs
}

/// gate/up: integer dot products, only the float summation order differs. Down: its input is the re-quantized SwiGLU,
/// so one flipped Q8 rounding of the first stage shows up as up to ~1e-3 of the range.
fn check_tolerances(config: &Config, drawn: &Drawn, diffs: [f32; 2], sms: u32) {
    if diffs[0] > config.gu_tolerance || diffs[1] > config.tolerance {
        panic!(
            "STRESS MISMATCH trial {}: stream-K vs one block per tile differ by {:e} (gate/up) / {:e} (down) of the \
             output range; tokens {} experts {} alpha {} max count {} sms {sms} seed {:#x}",
            drawn.trial,
            diffs[0],
            diffs[1],
            drawn.tokens,
            drawn.counts.len(),
            drawn.alpha,
            drawn.max_count(),
            config.seed
        );
    }
}

/// The environment switches the stress needs before any other thread exists.
fn configure_environment(flag: &std::path::Path) {
    let _ = std::fs::remove_file(flag);
    // SAFETY: set before any other thread exists in this test process and before the first read of the variable.
    unsafe { std::env::set_var("LELEKA_MMQ_NO_STREAMK_FILE", flag) };
    // the first arm must be the stream-K grid also on an sm_86 device, which avoids it by default
    unsafe { std::env::set_var("LELEKA_MMQ_STREAMK", "1") };
}

/// Run the random layers; returns (worst down difference, worst gate/up difference, layers).
fn run_trials(harness: &mut Harness<'_>, config: &Config, rng: &mut Rng) -> (f32, f32, u64) {
    let (mut worst, mut worst_gu, mut layers) = (0f32, 0f32, 0u64);
    for trial in 0..config.trials {
        let drawn = Drawn::new(rng, config, trial);
        let outputs = [harness.arm(&drawn, 0, config.seed), harness.arm(&drawn, 1, config.seed)];
        let diffs = relative_diffs(&outputs);
        worst_gu = worst_gu.max(diffs[0]);
        worst = worst.max(diffs[1]);
        layers += 1;
        check_tolerances(config, &drawn, diffs, harness.sms);
        if trial % 20 == 0 {
            eprintln!(
                "STRESS trial {trial}: tokens {} experts {} max count {} worst relative difference so far gate/up \
                 {worst_gu:e}, down {worst:e}",
                drawn.tokens,
                drawn.counts.len(),
                drawn.max_count()
            );
        }
    }
    (worst, worst_gu, layers)
}

#[test]
#[ignore = "GPU stress; no model"]
fn original_group_stream_k_stress() {
    let flag = std::env::temp_dir().join(format!("leleka-mmq-nostreamk-{}.flag", std::process::id()));
    configure_environment(&flag);
    let config = Config::from_env();
    let mut rng = Rng(config.seed | 1);
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(12 << 30).expect("context");
    let mut harness = Harness::open(&context, &config, flag.clone(), &mut rng);
    let sms = harness.sms;
    let (worst, worst_gu, layers) = run_trials(&mut harness, &config, &mut rng);
    let _ = std::fs::remove_file(&flag);
    eprintln!(
        "STRESS OK: {layers} random layers x 2 grids at sms {sms}, worst relative difference gate/up {worst_gu:e}, \
         down {worst:e}"
    );
    drop(harness.pool);
    let _ = harness.workspace.close();
}
