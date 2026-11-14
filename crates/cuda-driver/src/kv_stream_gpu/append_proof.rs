//! The INT8 K/V append proof (STRA-338 size pass: moved out of the test function).

use super::{
    Arg, Context, DeviceBuffer, Driver, ImageLayout, KernelShape, Module, NativeBatchWorkspace, PAGE, Rng, addr,
    expected, f32s, group, i32s, launch, load, upload,
};

const POS0: usize = 4093;
const ROWS: usize = 37;
const IDENTITY_PAGES: usize = 1040;
const RESIDENT_PAGES: usize = 16;

/// The inputs of both append kernels and the expected images of the host copy, the stage and the resident slots.
struct Case {
    k: Vec<f32>,
    v: Vec<f32>,
    table: Vec<i32>,
    ident: [Vec<u8>; 4],
    slots: [Vec<u8>; 4],
}

fn upload_fill<'c>(c: &'c Context<'c>, pages: usize) -> Vec<DeviceBuffer<'c>> {
    PAGE.map(|n| vec![0x5au8; n * pages]).iter().map(|b| upload(c, b).unwrap()).collect()
}

fn assert_run(buffer: &DeviceBuffer<'_>, want: &[u8], label: &str, i: usize) {
    assert!(buffer.copy_to_owned(want.len()).unwrap() == want, "{label} run {i}");
}

fn close_module(c: &Context<'_>, module: Module) {
    let g = c.enter().unwrap();
    module.close().unwrap();
    g.finish().unwrap();
}

impl Case {
    /// 37 rows from 4093: ten pages, some resident (slots in a permuted order), some streamed out
    fn new(rng: &mut Rng) -> Self {
        let mut table = vec![-1i32; IDENTITY_PAGES];
        for (b, s) in (1023..1033).zip([7, -1, 3, -1, 0, 9, -1, 1, 2, -1]) {
            table[b] = s;
        }
        let mut k = Vec::with_capacity(ROWS * 512);
        let mut v = Vec::with_capacity(ROWS * 512);
        for r in 0..ROWS * 8 {
            k.extend_from_slice(&group(rng, r));
            v.extend_from_slice(&group(rng, r + 3));
        }
        let (ident, slots) = expected(
            &k,
            &v,
            (POS0, ROWS),
            ImageLayout {
                table: &table,
                identity_pages: IDENTITY_PAGES,
                resident_pages: RESIDENT_PAGES,
                sentinel: 0x5a,
            },
        );
        Self { k, v, table, ident, slots }
    }

    /// Compare the resident slots, the stage and the host copy of the prompt path; returns the bytes compared.
    fn compare_prompt(&self, res: &[DeviceBuffer<'_>], stage: &[DeviceBuffer<'_>], host: &[DeviceBuffer<'_>]) -> usize {
        let mut compared = 0;
        for i in 0..4 {
            assert_run(&res[i], &self.slots[i], "prompt append: resident", i);
            assert_run(&stage[i], &self.ident[i], "prompt append: stage", i);
            assert_run(&host[i], &self.ident[i], "prompt append: host", i);
            compared += self.slots[i].len() + 2 * self.ident[i].len();
        }
        compared
    }

    /// Compare the resident slots and the host copy of the verify window; returns the bytes compared.
    fn compare_window(&self, res: &[DeviceBuffer<'_>], host: &[DeviceBuffer<'_>]) -> usize {
        let mut compared = 0;
        for i in 0..4 {
            assert_run(&res[i], &self.slots[i], "window append: resident", i);
            assert_run(&host[i], &self.ident[i], "window append: host", i);
            compared += self.slots[i].len() + self.ident[i].len();
        }
        compared
    }
}

/// 1. prompt path (`leleka_qsa_kv_append`): resident slots, identity stage and identity host copy
fn prompt_append<'c>(c: &'c Context<'c>, w: &mut NativeBatchWorkspace<'c>, case: &Case) -> usize {
    let ptx = include_bytes!("../qsa_prompt_kv.ptx");
    let m = load(c, ptx, &[c"leleka_qsa_kv_guard", c"leleka_qsa_kv_append", c"leleka_qsa_kv_scale_guard"])
        .expect("prompt KV asset");
    let kb = upload(c, &f32s(&case.k)).unwrap();
    let vb = upload(c, &f32s(&case.v)).unwrap();
    let tb = upload(c, &i32s(&case.table)).unwrap();
    let res = upload_fill(c, RESIDENT_PAGES);
    let stage = upload_fill(c, IDENTITY_PAGES);
    let host = upload_fill(c, IDENTITY_PAGES);
    let mut args =
        vec![Arg::U64(addr(&kb)), Arg::U64(addr(&vb)), Arg::I64(POS0 as i64), Arg::U64(addr(&tb)), Arg::I64(4)];
    args.extend(res.iter().chain(&stage).chain(&host).map(|b| Arg::U64(addr(b))));
    launch(c, &m, w, KernelShape { index: 1, grid: [ROWS as u32, 2, 8], block: 64 }, args).expect("prompt append");
    let compared = case.compare_prompt(&res, &stage, &host);
    close_module(c, m);
    for b in res.into_iter().chain(stage).chain(host).chain([kb, vb, tb]) {
        b.release().unwrap();
    }
    compared
}

/// The buffers one verify-window row launch reads and writes.
struct WindowBuffers<'a, 'c> {
    res: &'a [DeviceBuffer<'c>],
    host: &'a [DeviceBuffer<'c>],
    table: &'a DeviceBuffer<'c>,
    step: &'a DeviceBuffer<'c>,
    k: &'a DeviceBuffer<'c>,
    v: &'a DeviceBuffer<'c>,
}

fn window_row(c: &Context<'_>, w: &mut NativeBatchWorkspace<'_>, m: &Module, row: usize, b: &WindowBuffers<'_, '_>) {
    let at = (row * 512 * 4) as u64;
    let mut args: Vec<Arg> = b.res.iter().map(|x| Arg::U64(addr(x))).collect();
    args.extend([
        Arg::U64(addr(b.table)),
        Arg::U64(addr(b.step)),
        Arg::U64(addr(b.k) + at),
        Arg::U64(addr(b.v) + at),
        Arg::I32(2),
        Arg::I32(256),
        Arg::I32(4),
    ]);
    args.extend(b.host.iter().map(|x| Arg::U64(addr(x))));
    launch(c, m, w, KernelShape { index: 0, grid: [2, 4, 2], block: 64 }, args).expect("window append");
}

/// 2. verify window (`mtp_original_append`, one launch per row at step[kStepPos]): resident slots + host copy
fn window_append<'c>(c: &'c Context<'c>, w: &mut NativeBatchWorkspace<'c>, case: &Case) -> usize {
    let m = load(c, include_bytes!("../mtp_original_kv.ptx"), &[c"mtp_original_append"]).expect("window KV asset");
    let tb = upload(c, &i32s(&case.table)).unwrap();
    let res = upload_fill(c, RESIDENT_PAGES);
    let host = upload_fill(c, IDENTITY_PAGES);
    let mut step = upload(c, &[0u8; 16]).unwrap();
    let kb = upload(c, &f32s(&case.k)).unwrap();
    let vb = upload(c, &f32s(&case.v)).unwrap();
    for r in 0..ROWS {
        step.copy_from(&i32s(&[(POS0 + r) as i32, 0, 0, 0])).unwrap();
        let buffers = WindowBuffers { res: &res, host: &host, table: &tb, step: &step, k: &kb, v: &vb };
        window_row(c, w, &m, r, &buffers);
    }
    let compared = case.compare_window(&res, &host);
    close_module(c, m);
    for b in res.into_iter().chain(host).chain([kb, vb, tb, step]) {
        b.release().unwrap();
    }
    compared
}

pub(super) fn prove() {
    let driver = Driver::load().expect("CUDA library");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(768 << 20).expect("bounded context");
    let c = &context;
    let mut w = c.native_batch_workspace().expect("workspace");
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let case = Case::new(&mut rng);
    let mut compared = prompt_append(c, &mut w, &case);
    compared += window_append(c, &mut w, &case);
    w.close().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
    eprintln!(
        "kv-int8 append: prompt and window kernels bit-exact vs the Original reference over {compared} bytes \
         ({ROWS} rows, 7 group kinds)"
    );
}
