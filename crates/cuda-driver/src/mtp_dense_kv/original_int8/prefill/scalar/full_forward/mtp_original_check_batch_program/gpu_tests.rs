//! Model-free GPU proof of `mtp_original_check_batch`: for a finite buffer set and for a NaN or Inf placed at the
//! edges and in the middle of every checked buffer (floats and Q8_1 scale pairs), the status words of one batched
//! launch, through the tail interface and through the scalar prefix interface, equal the ones of the separate
//! launches of `mtp_original_finite` and `mtp_original_q8_guard`.
//! Run: `cargo test -p leleka-cuda-driver --features cuda-driver --lib check_batch_program_gpu -- --ignored`.
use super::*;
use crate::{DeviceBuffer, Driver};
use leleka_cuda_model::draft_check_batch::encode;

const FLOATS: [usize; 3] = [12288, 640, 4];
const BLOCKS: usize = 80;
const WORDS: usize = 16;

fn floats_bytes(n: usize, at: Option<(usize, f32)>) -> Vec<u8> {
    let mut v = vec![1.0f32; n];
    if let Some((i, x)) = at {
        v[i] = x;
    }
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `BLOCKS` Q8_1 blocks of 36 bytes: a finite scale pair, one half replaced by a non-finite code at (block, half).
fn blocks_bytes(at: Option<(usize, usize, u16)>) -> Vec<u8> {
    let mut b = vec![0u8; BLOCKS * 36];
    for i in 0..BLOCKS {
        b[i * 36..i * 36 + 4].copy_from_slice(&[0x00, 0x38, 0x00, 0x40]);
    }
    if let Some((block, half, code)) = at {
        let o = block * 36 + 2 * half;
        b[o..o + 2].copy_from_slice(&code.to_le_bytes());
    }
    b
}

struct Fault {
    floats: [Option<(usize, f32)>; 3],
    scale: Option<(usize, usize, u16)>,
}

fn faults() -> Vec<Fault> {
    let none = || Fault { floats: [None; 3], scale: None };
    let mut all = vec![none()];
    for (buffer, n) in FLOATS.into_iter().enumerate() {
        for i in [0, 1, 255, 256, n / 2, n - 1] {
            for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut f = none();
                f.floats[buffer] = Some((i.min(n - 1), x));
                all.push(f);
            }
        }
    }
    for block in [0, 1, 79] {
        for half in [0, 1] {
            for code in [0x7e00u16, 0x7c00, 0xfc00] {
                all.push(Fault { floats: [None; 3], scale: Some((block, half, code)) });
            }
        }
    }
    all
}

fn address(buffer: &DeviceBuffer<'_>) -> u64 {
    buffer.handle.expect("handle").qwen_address()
}

fn read_status(status: &DeviceBuffer<'_>) -> Vec<u32> {
    let bytes = status.copy_to_owned(WORDS * 4).expect("read");
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

/// The device buffers, the checks over them and the two ways to launch them.
struct Rig<'a> {
    context: &'a Context<'a>,
    stream: usize,
    data: Vec<DeviceBuffer<'a>>,
    blocks: DeviceBuffer<'a>,
    status: DeviceBuffer<'a>,
    checks: Vec<Check>,
    batch: CheckBatchModules,
    singles: FM,
}

impl<'a> Rig<'a> {
    fn new(context: &'a Context<'a>, stream: usize) -> Self {
        let data: Vec<DeviceBuffer<'a>> = FLOATS.iter().map(|n| context.allocate(n * 4).expect("alloc")).collect();
        let blocks = context.allocate(BLOCKS * 36).expect("alloc");
        let status = context.allocate(WORDS * 4).expect("alloc");
        let bases = [(CheckKind::Finite, &data[0], FLOATS[0]), (CheckKind::Finite, &data[1], FLOATS[1])];
        let bases = bases.into_iter().chain([(CheckKind::Finite, &data[2], FLOATS[2])]);
        let bases = bases.chain([(CheckKind::Q8Scale, &blocks, BLOCKS)]);
        let flag = address(&status);
        let checks = bases
            .enumerate()
            .map(|(i, (kind, b, count))| Check {
                kind,
                data: address(b),
                count: count as u32,
                flag: flag + 4 * i as u64,
            })
            .collect();
        let batch = CheckBatchModules::load(context).expect("sealed batch asset");
        Self { context, stream, data, blocks, status, checks, batch, singles: Self::load_singles(context) }
    }

    /// The separate guard kernels; loading a module needs the context current, as `CheckBatchModules::load` does.
    fn load_singles(context: &Context<'_>) -> FM {
        let (ptx, entries) = symbols::ASSETS[TAIL_CHECKS];
        let guard = context.enter().expect("enter");
        let singles = FM::load(ptx, entries).expect("single checks");
        guard.finish().expect("pop");
        singles
    }

    fn upload(&mut self, fault: &Fault) {
        for (i, buffer) in self.data.iter_mut().enumerate() {
            buffer.copy_from(&floats_bytes(FLOATS[i], fault.floats[i])).expect("upload");
        }
        self.blocks.copy_from(&blocks_bytes(fault.scale)).expect("upload");
    }

    fn run(&mut self, launch: impl FnOnce(&Self)) -> Vec<u32> {
        self.status.copy_from(&[0u8; WORDS * 4]).expect("zero");
        launch(self);
        self.context.synchronize().expect("sync");
        read_status(&self.status)
    }

    fn separate(&self) {
        for c in &self.checks {
            let index = usize::from(c.kind == CheckKind::Q8Scale);
            let mut args = FA::new(vec![F::U64(c.data), F::I32(c.count as i32), F::U64(c.flag)]).unwrap();
            let shape = single_shape(c.single_grid());
            self.singles.launch(index, shape, self.stream, &mut args).expect("single");
        }
    }

    fn tail(&self) {
        let launch = encode(&self.checks).unwrap();
        let mut args = FA::new(vec![F::GrMulti(launch.words.clone())]).unwrap();
        self.batch.tail.launch(0, batch_shape(&launch), self.stream, &mut args).expect("batch");
    }

    fn prefix(&self) {
        let launch = encode(&self.checks).unwrap();
        let mut args = Arguments::new(vec![Arg::GrMulti(launch.words.clone())]).unwrap();
        self.batch.prefix.launch(0, batch_shape(&launch), self.stream, &mut args).expect("batch");
    }
}

/// A readable name of a case for the verdict line.
fn describe(fault: &Fault) -> String {
    let floats = fault.floats.iter().enumerate().find_map(|(i, f)| f.map(|(at, x)| format!("floats[{i}][{at}]={x}")));
    let scale = fault.scale.map(|(block, half, code)| format!("scale block {block} half {half} code {code:#06x}"));
    floats.or(scale).unwrap_or_else(|| "clean".to_string())
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn the_batched_guard_leaves_the_status_words_of_the_separate_launches() {
    let driver = Driver::load().expect("driver");
    let context = driver.device(0).expect("device").create_context(1usize << 30).expect("context");
    // the workspace owns the stream: it must outlive every launch
    let workspace = context.native_batch_workspace().expect("workspace");
    let stream = workspace.blas().expect("blas").stream();
    let mut rig = Rig::new(&context, stream);
    let guard = context.enter().expect("enter");
    let (mut total, mut caught, mut differ) = (0, 0, 0);
    for fault in faults() {
        rig.upload(&fault);
        let separate = rig.run(Rig::separate);
        let (tail, prefix) = (rig.run(Rig::tail), rig.run(Rig::prefix));
        let verdict = if tail == separate && prefix == separate { "equal" } else { "DIFFER" };
        println!("CHECK-BATCH case {} status words {verdict} (separate {separate:?})", describe(&fault));
        total += 1;
        caught += usize::from(separate.iter().any(|w| *w != 0));
        differ += usize::from(verdict == "DIFFER");
    }
    guard.finish().expect("pop");
    println!("CHECK-BATCH summary: {total} cases, {caught} raise a flag, {differ} differ");
    assert_eq!(differ, 0, "the batched guard must leave the separate launches' status words");
    assert_eq!(total - caught, 1, "exactly the clean case raises nothing");
}

fn single_shape(grid: u32) -> LaunchShape {
    LaunchShape::new([grid, 1, 1], [THREADS, 1, 1], 0)
}
