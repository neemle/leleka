#![cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "q6_oracle.rs"]
mod oracle;
use leleka_cuda_driver::{Context, DeviceBuffer, Driver, Error, Q6KProjectionShape};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};
fn upload<'a>(ctx: &'a Context<'_>, data: &[u8]) -> DeviceBuffer<'a> {
    let mut b = ctx.allocate(data.len()).unwrap();
    b.copy_from(data).unwrap();
    b
}
fn read(b: &DeviceBuffer<'_>) -> Vec<u8> {
    let mut x = vec![0; b.len()];
    b.copy_to(&mut x).unwrap();
    x
}
fn compare_output(actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.as_chunks::<4>().0.iter().zip(expected.as_chunks::<4>().0.iter()).enumerate() {
        let a = u32::from_le_bytes(*a);
        let b = u32::from_le_bytes(*b);
        if f32::from_bits(b).is_nan() {
            assert!(f32::from_bits(a).is_nan(), "row {i} NaN classification");
        } else {
            assert_eq!(a, b, "row {i} native exactbits");
        }
    }
}
/// Private evidence root, independent native oracle and trusted PTX of one run.
struct Evidence<'a> {
    root: &'a Path,
    native: &'a Path,
    ptx: &'a Path,
}
#[derive(Clone, Copy)]
struct Case {
    rows: usize,
    columns: usize,
    pattern: usize,
}
impl Case {
    fn stem(self) -> String {
        format!("m{}-n{}-p{}", self.rows, self.columns, self.pattern)
    }
}
/// Frozen inputs of one case: packed weights, activation bytes and the native F32 result.
struct Frozen<'a> {
    w: &'a [u8],
    xb: &'a [u8],
    result: &'a [u8],
}
fn native_output(native: &Path, input: &Path, result: &Path, ptx: &Path) -> Output {
    Command::new("timeout")
        .args(["--signal=TERM", "--kill-after=5", "30"])
        .arg(native)
        .arg(input)
        .arg(result)
        .arg(ptx)
        .output()
        .unwrap()
}
fn native_input(case: Case, w: &[u8], xb: &[u8]) -> Vec<u8> {
    let mut data = Vec::new();
    for h in [0x36314b51, case.rows as u32, case.columns as u32] {
        data.extend_from_slice(&h.to_le_bytes());
    }
    data.extend_from_slice(w);
    data.extend_from_slice(xb);
    data
}
fn run_native(evidence: &Evidence<'_>, stem: &str, data: &[u8]) -> Vec<u8> {
    let input = evidence.root.join(format!("{stem}.input"));
    let result = evidence.root.join(format!("{stem}.native"));
    fs::write(&input, data).unwrap();
    let output = native_output(evidence.native, &input, &result, evidence.ptx);
    fs::write(evidence.root.join(format!("{stem}.stdout")), &output.stdout).unwrap();
    fs::write(evidence.root.join(format!("{stem}.stderr")), &output.stderr).unwrap();
    assert!(output.status.success(), "native {stem}: {}", String::from_utf8_lossy(&output.stderr));
    fs::read(&result).unwrap()
}
fn assert_q8_blocks(nativeq: &[u8], pattern: usize) {
    if pattern == 1 {
        for block in nativeq.as_chunks::<36>().0.iter() {
            assert_eq!(&block[..4], &[0, 0x3c, 0, 0]);
            assert_eq!(&block[4..8], &[127, 129, 1, 255]);
            assert!(block[8..].iter().all(|&v| v == 0));
        }
    }
    if pattern == 2 || pattern == 3 {
        for block in nativeq.as_chunks::<36>().0.iter() {
            assert_eq!(&block[..2], &[0, 0]);
            assert_eq!(&block[2..4], if pattern == 3 { &[0, 128] } else { &[0, 0] });
            assert!(block[4..].iter().all(|&v| v == 0));
        }
    }
}
fn assert_hand_projection(result: &[u8], columns: usize, pattern: usize) {
    if pattern == 7 {
        for word in result.as_chunks::<4>().0.iter() {
            assert_eq!(f32::from_le_bytes(*word), 65024.0 * (columns / 256) as f32, "independent hand projection");
        }
    }
    if pattern == 8 {
        for (row, word) in result.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(*word),
                if row.is_multiple_of(2) { f32::INFINITY.to_bits() } else { f32::NEG_INFINITY.to_bits() },
                "independent signed infinity case"
            );
        }
    }
    if pattern == 9 {
        assert!(result.as_chunks::<4>().0.iter().all(|word| f32::from_le_bytes(*word).is_nan()));
    }
}
fn assert_native_result(expected: &[u8], case: Case, stem: &str) {
    let Case { rows, columns, pattern } = case;
    let qb = columns / 32 * 36;
    assert_eq!(expected.len(), 16 + 2 * qb + rows * 4);
    assert_eq!(u32::from_le_bytes(expected[0..4].try_into().unwrap()), 0x36314f51);
    assert_eq!(&expected[4..8], &(rows as u32).to_le_bytes());
    assert_eq!(&expected[8..12], &(columns as u32).to_le_bytes());
    assert_eq!(&expected[12..16], &0u32.to_le_bytes(), "native-math activation admission");
    let nativeq = &expected[16..16 + qb];
    let candidateq = &expected[16 + qb..16 + 2 * qb];
    assert_eq!(candidateq, nativeq, "all independently quantized Q8 bytes {stem}");
    assert_q8_blocks(nativeq, pattern);
    assert_hand_projection(&expected[16 + 2 * qb..], columns, pattern);
}
fn run_candidate(ctx: &Context<'_>, evidence: &Evidence<'_>, case: Case, stem: &str, frozen: &Frozen<'_>) {
    let Case { rows, columns, .. } = case;
    let dw = upload(ctx, frozen.w);
    let dx = upload(ctx, frozen.xb);
    let sentinel = vec![0xa5; rows * 4];
    let mut dy = upload(ctx, &sentinel);
    let charged = ctx.allocated_bytes();
    ctx.q6_k_q8_1(&dw, &dx, &mut dy, Q6KProjectionShape { rows, columns }).expect("safe resident public projection");
    let actual = read(&dy);
    compare_output(&actual, frozen.result);
    assert_eq!(read(&dw), frozen.w, "compressed weights immutable");
    assert_eq!(read(&dx), frozen.xb, "resident activation immutable");
    assert_eq!(ctx.allocated_bytes(), charged, "healthy temporary cleanup");
    // Repeat proves the public cache path and stable ownership, against the SAME
    // frozen native result, not a first candidate run used as a baseline.
    ctx.q6_k_q8_1(&dw, &dx, &mut dy, Q6KProjectionShape { rows, columns }).unwrap();
    compare_output(&read(&dy), frozen.result);
    fs::write(evidence.root.join(format!("{stem}.actual")), &actual).unwrap();
    dw.release().unwrap();
    dx.release().unwrap();
    dy.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), 0);
}
fn run_case(ctx: &Context<'_>, evidence: &Evidence<'_>, case: Case) {
    let Case { rows, columns, pattern } = case;
    let w = oracle::weights(rows, columns, pattern);
    let x = oracle::activation(columns, pattern);
    let xb = oracle::f32bytes(&x);
    let stem = case.stem();
    let expected = run_native(evidence, &stem, &native_input(case, &w, &xb));
    assert_native_result(&expected, case, &stem);
    let qb = columns / 32 * 36;
    run_candidate(ctx, evidence, case, &stem, &Frozen { w: &w, xb: &xb, result: &expected[16 + 2 * qb..] });
    println!("Q6_NATIVE PASS {stem} q8_bytes={qb} outputs={rows} exactbits=true repeat=true cleanup=0");
}
fn run_matrix(ctx: &Context<'_>, evidence: &Evidence<'_>) {
    for rows in [1, 3, 4, 5] {
        for columns in [256, 512, 768, 1024, 2560, 6144] {
            run_case(ctx, evidence, Case { rows, columns, pattern: 0 });
        }
    }
    for pattern in 1..=6 {
        run_case(ctx, evidence, Case { rows: 5, columns: 6144, pattern });
    }
    for pattern in 7..=9 {
        run_case(ctx, evidence, Case { rows: 3, columns: 256, pattern });
    }
    for pattern in 10..=12 {
        run_case(ctx, evidence, Case { rows: 3, columns: 512, pattern });
    }
}
#[test]
#[ignore = "requires installed NVIDIA GPU, pinned independent native fixture and explicit private evidence root"]
fn installed_driver_q6_native_parity() {
    assert_eq!(std::env::var("LELEKA_CUDA_REAL_GPU").as_deref(), Ok("1"));
    let root = PathBuf::from(std::env::var("LELEKA_Q6_EVIDENCE").unwrap());
    let native = PathBuf::from(std::env::var("LELEKA_Q6_NATIVE_ORACLE").unwrap());
    let ptx = PathBuf::from(std::env::var("LELEKA_Q6_TRUSTED_PTX").unwrap());
    assert!(root.is_absolute() && native.is_absolute() && ptx.is_absolute());
    fs::create_dir_all(&root).unwrap();
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(1 << 20).unwrap();
    run_matrix(&ctx, &Evidence { root: &root, native: &native, ptx: &ptx });
    ctx.close().unwrap();
    println!("Q6_PARITY_SUMMARY cases=36 public_launches=72 q8_exact=true outputs_exact=true context_close=ok");
}
const REFUSAL_CASES: [(&str, f32); 6] = [
    ("nan", f32::NAN),
    ("positive_inf", f32::INFINITY),
    ("negative_inf", f32::NEG_INFINITY),
    ("half_sum_overflow", 4096.0),
    ("scale_overflow", f32::MAX),
    ("flushed_nonzero_divisor", f32::MIN_POSITIVE),
];
fn refusal_activation(name: &str, value: f32) -> Vec<u8> {
    let mut x = vec![0.0; 256];
    if name == "half_sum_overflow" {
        x[..32].fill(value);
    } else {
        x[0] = value;
    }
    oracle::f32bytes(&x)
}
fn refuse_activation(ctx: &Context<'_>, dw: &DeviceBuffer<'_>, dy: &mut DeviceBuffer<'_>, case: (&str, f32)) {
    let (name, value) = case;
    let sentinel = vec![0xa5; 4];
    let xb = refusal_activation(name, value);
    let dx = upload(ctx, &xb);
    let charged = ctx.allocated_bytes();
    assert_eq!(
        ctx.q6_k_q8_1(dw, &dx, dy, Q6KProjectionShape { rows: 1, columns: 256 }),
        Err(Error::InvalidQ8Activation),
        "{name}"
    );
    assert_eq!(read(dy), sentinel, "{name} output untouched");
    assert_eq!(read(&dx), xb);
    assert_eq!(ctx.allocated_bytes(), charged);
    ctx.synchronize().unwrap();
    dx.release().unwrap();
    println!("Q6_REFUSAL PASS {name} output_unchanged=true healthy=true");
}
#[test]
#[ignore = "requires installed NVIDIA driver, explicit opt-in"]
fn installed_driver_q6_numeric_refusals() {
    assert_eq!(std::env::var("LELEKA_CUDA_REAL_GPU").as_deref(), Ok("1"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(1 << 20).unwrap();
    let w = oracle::weights(1, 256, 0);
    let dw = upload(&ctx, &w);
    let mut dy = upload(&ctx, &[0xa5; 4]);
    for case in REFUSAL_CASES {
        refuse_activation(&ctx, &dw, &mut dy, case);
    }
    dw.release().unwrap();
    dy.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), 0);
    ctx.close().unwrap();
}

/// Real private tensor under test: blk.0.attn_qkv.weight, 10240 rows by 2560 columns.
const REAL_M: usize = 10240;
const REAL_N: usize = 2560;
const REAL_WB: usize = REAL_M * (REAL_N / 256) * 210;
const REAL_QB: usize = REAL_N / 32 * 36;
struct RealPaths {
    root: PathBuf,
    input: PathBuf,
    native: PathBuf,
    ptx: PathBuf,
}
fn real_paths() -> RealPaths {
    let root = PathBuf::from(std::env::var("LELEKA_Q6_EVIDENCE").unwrap());
    let input = PathBuf::from(std::env::var("LELEKA_Q6_REAL_INPUT").unwrap());
    let native = PathBuf::from(std::env::var("LELEKA_Q6_NATIVE_ORACLE").unwrap());
    let ptx = PathBuf::from(std::env::var("LELEKA_Q6_TRUSTED_PTX").unwrap());
    assert!(root.is_absolute() && input.is_absolute() && native.is_absolute() && ptx.is_absolute());
    RealPaths { root, input, native, ptx }
}
fn assert_real_input(data: &[u8]) {
    assert_eq!(data.len(), 12 + REAL_WB + REAL_N * 4);
    assert_eq!(&data[..4], &0x36314b51u32.to_le_bytes());
    assert_eq!(&data[4..8], &(REAL_M as u32).to_le_bytes());
    assert_eq!(&data[8..12], &(REAL_N as u32).to_le_bytes());
    // Synthetic activation must equal our independent deterministic input,
    // rather than a captured request or an arbitrary external fixture.
    assert_eq!(&data[12 + REAL_WB..], oracle::f32bytes(&oracle::activation(REAL_N, 0)));
}
fn run_real_native(paths: &RealPaths) -> Vec<u8> {
    let result = paths.root.join("real-qwen-q6.native");
    let out = native_output(&paths.native, &paths.input, &result, &paths.ptx);
    fs::write(paths.root.join("real-qwen-q6.stdout"), &out.stdout).unwrap();
    fs::write(paths.root.join("real-qwen-q6.stderr"), &out.stderr).unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    fs::read(result).unwrap()
}
fn assert_real_native(expected: &[u8]) {
    assert_eq!(expected.len(), 16 + 2 * REAL_QB + REAL_M * 4);
    assert_eq!(&expected[..4], &0x36314f51u32.to_le_bytes());
    assert_eq!(&expected[12..16], &0u32.to_le_bytes());
    assert_eq!(&expected[16..16 + REAL_QB], &expected[16 + REAL_QB..16 + 2 * REAL_QB], "separate fresh Q8 bytes");
}
fn run_real_candidate(root: &Path, data: &[u8], expected: &[u8]) {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(32 << 20).unwrap();
    let w = upload(&ctx, &data[12..12 + REAL_WB]);
    let x = upload(&ctx, &data[12 + REAL_WB..]);
    let mut y = upload(&ctx, &vec![0xa5; REAL_M * 4]);
    let resident = ctx.allocated_bytes();
    for _ in 0..2 {
        ctx.q6_k_q8_1(&w, &x, &mut y, Q6KProjectionShape { rows: REAL_M, columns: REAL_N }).unwrap();
        compare_output(&read(&y), &expected[16 + 2 * REAL_QB..]);
        assert_eq!(ctx.allocated_bytes(), resident);
    }
    assert_eq!(read(&w), data[12..12 + REAL_WB]);
    assert_eq!(read(&x), data[12 + REAL_WB..]);
    fs::write(root.join("real-qwen-q6.actual"), read(&y)).unwrap();
    w.release().unwrap();
    x.release().unwrap();
    y.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), 0);
    ctx.close().unwrap();
}
#[test]
#[ignore = "one explicitly selected private Qwen Q6_K tensor; synthetic activation; no model-forward claim"]
fn installed_driver_q6_real_tensor_component() {
    assert_eq!(std::env::var("LELEKA_CUDA_REAL_GPU").as_deref(), Ok("1"));
    let paths = real_paths();
    fs::create_dir_all(&paths.root).unwrap();
    let data = fs::read(&paths.input).unwrap();
    assert_real_input(&data);
    let expected = run_real_native(&paths);
    assert_real_native(&expected);
    run_real_candidate(&paths.root, &data, &expected);
    println!(
        "Q6_REAL_COMPONENT PASS tensor=blk.0.attn_qkv.weight rows=10240 columns=2560 packed_bytes=21504000 \
         q8_bytes=2880 outputs=10240 exactbits=true repeat=true synthetic_activation=true cleanup=0 \
         scope=single_projection"
    );
}
