#![cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use leleka_cuda_driver::{
    Context, DenseFormat as D, DeviceBuffer, Driver, Error, ProjectionKind as K, ProjectionSpec, RoutedFormat as R,
};
use std::{fs, path::PathBuf, process::Command};
const MODES: [K; 10] = [
    K::Dense(D::Q8_0),
    K::Dense(D::Q4_K),
    K::Routed(R::IQ3_XXS),
    K::Routed(R::IQ3_S),
    K::Routed(R::IQ2_S),
    K::Dense(D::IQ4_NL),
    K::Routed(R::IQ4_NL),
    K::Dense(D::IQ4_XS),
    K::Routed(R::IQ4_XS),
    K::Routed(R::Q2_0),
];
const BLOCK: [(usize, usize); 10] =
    [(32, 34), (256, 144), (256, 98), (256, 110), (256, 82), (32, 18), (32, 18), (256, 136), (256, 136), (64, 18)];
fn upload<'a>(c: &'a Context<'_>, bytes: &[u8]) -> DeviceBuffer<'a> {
    let mut b = c.allocate(bytes.len()).unwrap();
    b.copy_from(bytes).unwrap();
    b
}
fn exact_result(a: &[u8], b: &[u8]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let a = u32::from_le_bytes(*a);
        let b = u32::from_le_bytes(*b);
        if f32::from_bits(b).is_nan() {
            assert!(f32::from_bits(a).is_nan());
        } else {
            assert_eq!(a, b);
        }
    }
}
struct OraclePaths {
    root: PathBuf,
    native: PathBuf,
    ptx: PathBuf,
}
#[derive(Clone, Copy)]
struct Case {
    mode: usize,
    m: usize,
    n: usize,
    pattern: usize,
}
impl Case {
    fn new(mode: usize, m: usize, n: usize, pattern: usize) -> Self {
        Self { mode, m, n, pattern }
    }
    fn stem(self) -> String {
        let Case { mode, m, n, pattern } = self;
        format!("mode{mode}-m{m}-n{n}-p{pattern}")
    }
}
fn weights(shape: Case) -> Vec<u8> {
    let Case { mode, m, n, pattern } = shape;
    let (elements, bytes) = BLOCK[mode];
    let mut w = vec![0u8; m * (n / elements) * bytes];
    for (i, b) in w.iter_mut().enumerate() {
        *b = ((i * 37 + pattern * 19) % 256) as u8;
    }
    for b in w.chunks_exact_mut(bytes) {
        b[..2].copy_from_slice(&[0, 0x3c]);
        if mode == 1 {
            b[2..4].copy_from_slice(&[0, 0x3c]);
        }
    }
    w
}
fn activation_value(i: usize, pattern: usize) -> f32 {
    match pattern {
        1 => {
            if i.is_multiple_of(2) {
                -0.0
            } else {
                0.0
            }
        }
        2 => {
            if i.is_multiple_of(2) {
                1. / 1_048_576.
            } else {
                -1. / 1_048_576.
            }
        }
        3 => f32::from_bits(1),
        4 => match i % 32 {
            0 => 65504.,
            1 => -65504.,
            _ => 0.,
        },
        _ => (i % 31) as f32 / 4.0 - 3.75,
    }
}
fn activation(shape: Case) -> Vec<u8> {
    (0..shape.n).flat_map(|i| activation_value(i, shape.pattern).to_le_bytes()).collect()
}
fn native_input(shape: Case, w: &[u8], x: &[u8]) -> Vec<u8> {
    let mut data = Vec::new();
    for h in [0x31464b51, shape.mode as u32, shape.m as u32, shape.n as u32] {
        data.extend_from_slice(&h.to_le_bytes());
    }
    data.extend_from_slice(w);
    data.extend_from_slice(x);
    data
}
fn run_native(paths: &OraclePaths, shape: Case, w: &[u8], x: &[u8]) -> Vec<u8> {
    let OraclePaths { root, native, ptx } = paths;
    let stem = shape.stem();
    let input = root.join(format!("{stem}.input"));
    let result = root.join(format!("{stem}.native"));
    fs::write(&input, native_input(shape, w, x)).unwrap();
    let out = Command::new("timeout")
        .args(["--signal=TERM", "--kill-after=5", "60"])
        .arg(native)
        .arg(&input)
        .arg(&result)
        .arg(ptx)
        .output()
        .unwrap();
    fs::write(root.join(format!("{stem}.stdout")), &out.stdout).unwrap();
    fs::write(root.join(format!("{stem}.stderr")), &out.stderr).unwrap();
    assert!(out.status.success(), "native {stem}: {}", String::from_utf8_lossy(&out.stderr));
    fs::read(&result).unwrap()
}
fn assert_reference(reference: &[u8], shape: Case) {
    let Case { mode, m, n, .. } = shape;
    let qb = n / 32 * 36;
    assert_eq!(reference.len(), 20 + 2 * qb + 4 * m);
    for (i, h) in [0x31464f51, mode as u32, m as u32, n as u32, 0].into_iter().enumerate() {
        assert_eq!(&reference[i * 4..i * 4 + 4], &h.to_le_bytes());
    }
    assert_eq!(&reference[20..20 + qb], &reference[20 + qb..20 + 2 * qb], "independent native/candidate Q8 bytes");
}
fn assert_unchanged(buffer: &DeviceBuffer<'_>, expected: &[u8]) {
    let mut unchanged = vec![0; expected.len()];
    buffer.copy_to(&mut unchanged).unwrap();
    assert_eq!(unchanged, expected);
}
fn candidate_output(c: &Context<'_>, shape: Case, inputs: (&[u8], &[u8]), reference: &[u8]) -> Vec<u8> {
    let Case { mode, m, n, .. } = shape;
    let (w, x) = inputs;
    let qb = n / 32 * 36;
    let weights = upload(c, w);
    let activation = upload(c, x);
    let mut output = upload(c, &vec![99; 4 * m]);
    let before = c.allocated_bytes();
    let mut y = vec![0; 4 * m];
    for _ in 0..2 {
        c.project_q8_1(&weights, &activation, &mut output, ProjectionSpec { kind: MODES[mode], rows: m, columns: n })
            .unwrap();
        assert_eq!(c.allocated_bytes(), before);
        output.copy_to(&mut y).unwrap();
        exact_result(&y, &reference[20 + 2 * qb..]);
    }
    assert_unchanged(&weights, w);
    assert_unchanged(&activation, x);
    y
}
fn case(c: &Context<'_>, paths: &OraclePaths, shape: Case) {
    let w = weights(shape);
    let x = activation(shape);
    let reference = run_native(paths, shape, &w, &x);
    assert_reference(&reference, shape);
    let y = candidate_output(c, shape, (&w, &x), &reference);
    fs::write(paths.root.join(format!("{}.actual", shape.stem())), &y).unwrap();
    let Case { mode, m, n, pattern } = shape;
    println!("FAMILY_GPU PASS mode={mode} M={m} N={n} pattern={pattern} exact_non_nan_bits=true");
}
const REFUSAL_INPUTS: [(&str, f32); 6] = [
    ("nan", f32::NAN),
    ("positive_inf", f32::INFINITY),
    ("negative_inf", f32::NEG_INFINITY),
    ("half_sum_overflow", 4096.),
    ("scale_overflow", f32::MAX),
    ("flushed_nonzero_divisor", f32::MIN_POSITIVE),
];
fn refusal_input(name: &str, value: f32) -> Vec<u8> {
    let mut x = vec![0f32; 256];
    if name == "half_sum_overflow" {
        x[..32].fill(value);
    } else {
        x[0] = value;
    }
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn project_single_row(
    c: &Context<'_>,
    mode: usize,
    weights: &DeviceBuffer<'_>,
    activation: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
) -> Result<(), Error> {
    c.project_q8_1(weights, activation, output, ProjectionSpec { kind: MODES[mode], rows: 1, columns: 256 })
}
fn numeric_refusals(c: &Context<'_>, mode: usize) {
    let (elements, bytes) = BLOCK[mode];
    let mut w = vec![0; (256 / elements) * bytes];
    for block in w.chunks_exact_mut(bytes) {
        block[..2].copy_from_slice(&[0, 0x3c]);
    }
    let weights = upload(c, &w);
    let sentinel = [99; 4];
    let mut output = upload(c, &sentinel);
    for (name, value) in REFUSAL_INPUTS {
        let input = refusal_input(name, value);
        let activation = upload(c, &input);
        let before = c.allocated_bytes();
        assert_eq!(project_single_row(c, mode, &weights, &activation, &mut output), Err(Error::InvalidQ8Activation));
        assert_unchanged(&output, &sentinel);
        assert_unchanged(&activation, &input);
        assert_unchanged(&weights, &w);
        assert_eq!(c.allocated_bytes(), before);
        c.synchronize().unwrap();
        println!("FAMILY_REFUSAL PASS mode={mode} case={name} output_unchanged=true healthy=true");
    }
}
fn real_gpu_paths() -> OraclePaths {
    assert_eq!(std::env::var("LELEKA_FAMILY_REAL_GPU").as_deref(), Ok("1"));
    assert!(std::env::var_os("LELEKA_CUDA_MOCK_HARNESS").is_none());
    let root = PathBuf::from(std::env::var("LELEKA_FAMILY_GPU_ROOT").unwrap());
    assert!(root.is_absolute() && root.is_dir());
    let native = PathBuf::from(std::env::var("LELEKA_FAMILY_NATIVE").unwrap());
    let ptx = PathBuf::from(std::env::var("LELEKA_FAMILY_QUANTIZER_PTX").unwrap());
    assert!(native.is_absolute() && ptx.is_absolute());
    OraclePaths { root, native, ptx }
}
fn selected_modes() -> Vec<usize> {
    // Explicit subset is a partial producer check, never all-ten-mode acceptance.
    let selected: Vec<usize> = std::env::var("LELEKA_FAMILY_MODES")
        .unwrap_or_else(|_| "0,1,2,3,4,5,6,7,8,9".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(!selected.is_empty());
    for &i in &selected {
        assert!(i < 10);
    }
    selected
}
fn small_shapes(c: &Context<'_>, paths: &OraclePaths, mode: usize) {
    let block = BLOCK[mode].0;
    let widths = if mode == 2 { vec![256, 512, 768, 1024, 1280, 2560] } else { vec![block, 256, 512] };
    for m in [1, 3, 4, 5] {
        for &n in &widths {
            for p in [0, 1] {
                case(c, paths, Case::new(mode, m, n, p));
            }
        }
    }
}
fn model_shapes(c: &Context<'_>, paths: &OraclePaths, mode: usize) {
    let (m, n) = match mode {
        0 | 5 | 6 | 9 => (2560, 640),
        1 => (6144, 2560),
        _ => (640, 2560),
    };
    case(c, paths, Case::new(mode, m, n, 0));
    if mode == 0 || mode == 5 || mode == 6 {
        for n in [32, 64, 96, 224, 256, 288, 640] {
            case(c, paths, Case::new(mode, 5, n, 0));
        }
    }
}
fn boundary_shapes(c: &Context<'_>, paths: &OraclePaths, mode: usize) {
    let boundary = match mode {
        0 => Some(1024),
        1 | 5 => Some(2048),
        7 => Some(4096),
        _ => None,
    };
    if let Some(b) = boundary {
        for n in [b - 256, b, b + 256] {
            case(c, paths, Case::new(mode, 5, n, 0));
        }
    }
}
fn run_mode(c: &Context<'_>, paths: &OraclePaths, mode: usize) {
    small_shapes(c, paths, mode);
    model_shapes(c, paths, mode);
    boundary_shapes(c, paths, mode);
    for pattern in [2, 3, 4] {
        case(c, paths, Case::new(mode, 3, 256, pattern));
    }
    numeric_refusals(c, mode);
    // Same cached module follows refusals with fresh zeroed numeric status.
    case(c, paths, Case::new(mode, 3, 256, 0));
}
#[test]
#[ignore = "explicit serialized real installed-Driver gate; never CPU mock qualification"]
fn installed_driver_public_family_parity() {
    let paths = real_gpu_paths();
    let selected = selected_modes();
    let d = Driver::load().unwrap();
    let c = d.device(0).unwrap().create_context(128 * 1024 * 1024).unwrap();
    for mode in selected {
        run_mode(&c, &paths, mode);
    }
    assert_eq!(c.allocated_bytes(), 0);
    c.close().unwrap();
}
