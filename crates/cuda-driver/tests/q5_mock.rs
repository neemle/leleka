#![cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
use leleka_cuda_driver::{Context, Device, DeviceBuffer, Driver, Error, Q5KProjectionShape};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
#[derive(Debug)]
struct Row {
    stage: String,
    code: i32,
    current: usize,
    depth: usize,
    charged: usize,
    bytes: usize,
}
fn trace() -> Vec<Row> {
    fs::read_to_string(std::env::var("MOCK_CUDA_TRACE").unwrap())
        .unwrap_or_default()
        .lines()
        .map(|l| {
            let v: Vec<_> = l.split_whitespace().collect();
            assert_eq!(v.len(), 7);
            Row {
                stage: v[0].into(),
                code: v[1].parse().unwrap(),
                current: v[2].parse().unwrap(),
                depth: v[3].parse().unwrap(),
                charged: v[5].parse().unwrap(),
                bytes: v[6].parse().unwrap(),
            }
        })
        .collect()
}
fn count(rows: &[Row], name: &str) -> usize {
    rows.iter().filter(|r| r.stage == name).count()
}
fn driver_codes(e: &Error) -> Vec<i32> {
    match e {
        Error::Driver { code, .. } => vec![*code],
        Error::Multiple { primary, secondary } => {
            let mut c = driver_codes(primary);
            c.extend(driver_codes(secondary));
            c
        }
        _ => vec![],
    }
}
const CASES: &[&str] = &[
    "success",
    "small_tail",
    "large_boundary",
    "bounds",
    "sizes",
    "context",
    "budget",
    "nan",
    "inf",
    "sum_overflow",
    "load",
    "second_lookup",
    "null_module",
    "null_function",
    "quant_launch",
    "projection_launch",
    "quant_sync",
    "projection_sync",
    "quant_restore",
    "projection_restore",
    "free",
    "unload",
];
fn inject_failure(c: &mut Command, case: &str) {
    match case {
        "load" | "free" | "unload" => {
            c.env("MOCK_CUDA_FAIL", case);
        }
        "second_lookup" => {
            c.env("MOCK_CUDA_FAIL", "lookup:2");
        }
        "null_module" => {
            c.env("MOCK_CUDA_NULL_LOAD", "1");
        }
        "null_function" => {
            c.env("MOCK_CUDA_NULL_FUNCTION", "1");
        }
        v if v.starts_with("quant_") || v.starts_with("projection_") => {
            c.env("MOCK_CUDA_Q5_FAIL", v);
        }
        _ => {}
    }
}
fn child_command(root: &Path, case: &str) -> Command {
    let mut c = Command::new(std::env::current_exe().unwrap());
    c.args(["--exact", "q5_fixture_child", "--ignored", "--nocapture"])
        .env("LELEKA_Q5_CASE", case)
        .env("MOCK_CUDA_TRACE", root.join(format!("trace-q5-{case}")))
        .env("LD_LIBRARY_PATH", root.join("q5"))
        .env("MOCK_CUDA_VECTOR", "1")
        .env_remove("MOCK_CUDA_FAIL")
        .env_remove("MOCK_CUDA_Q5_FAIL")
        .env_remove("MOCK_CUDA_NULL_LOAD")
        .env_remove("MOCK_CUDA_NULL_FUNCTION");
    inject_failure(&mut c, case);
    c
}
#[test]
#[ignore = "isolated CPU ELF protocol fixture only, no GPU arithmetic claim"]
fn isolated_q5_protocol_matrix() {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(), Ok("1"));
    let root = PathBuf::from(std::env::var("LELEKA_CUDA_Q5_MOCK_ROOT").unwrap());
    assert!(root.is_absolute());
    for case in CASES {
        let out = child_command(&root, case).output().unwrap();
        fs::write(root.join(format!("q5-{case}.stdout")), &out.stdout).unwrap();
        fs::write(root.join(format!("q5-{case}.stderr")), &out.stderr).unwrap();
        assert!(
            out.status.success(),
            "{case}\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        println!("Q5_MOCK PASS {case}");
    }
}
/// Geometry and bookkeeping of one child case.
struct Scenario {
    case: String,
    m: usize,
    n: usize,
    wb: usize,
    xb: usize,
    ob: usize,
    resident: usize,
    before: usize,
}
impl Scenario {
    fn new(case: String) -> Self {
        let (m, n) = match case.as_str() {
            "small_tail" => (5, 512),
            "large_boundary" => (3, 2048),
            _ => (1, 256),
        };
        let (wb, xb, ob) = (m * (n / 256) * 176, n * 4, m * 4);
        Self { case, m, n, wb, xb, ob, resident: wb + xb + ob, before: 0 }
    }
    fn shape(&self) -> Q5KProjectionShape {
        Q5KProjectionShape { rows: self.m, columns: self.n }
    }
    fn poisoned(&self) -> bool {
        ["quant_sync", "projection_sync", "quant_restore", "projection_restore"].contains(&self.case.as_str())
    }
    fn fill_value(&self) -> f32 {
        match self.case.as_str() {
            "nan" => f32::NAN,
            "inf" => f32::INFINITY,
            "sum_overflow" => 4096.0,
            _ => 1.0,
        }
    }
}
struct Fixture<'a> {
    w: DeviceBuffer<'a>,
    x: DeviceBuffer<'a>,
    y: DeviceBuffer<'a>,
    input: Vec<u8>,
    sentinel: Vec<u8>,
}
impl<'a> Fixture<'a> {
    fn new(ctx: &'a Context<'_>, sc: &Scenario) -> Self {
        let mut w = ctx.allocate(sc.wb).unwrap();
        w.copy_from(&vec![0; sc.wb]).unwrap();
        let mut x = ctx.allocate(sc.xb).unwrap();
        let mut input = vec![0; sc.xb];
        for word in input.as_chunks_mut::<4>().0.iter_mut() {
            word.copy_from_slice(&sc.fill_value().to_le_bytes());
        }
        x.copy_from(&input).unwrap();
        let mut y = ctx.allocate(sc.ob).unwrap();
        let sentinel = vec![0xa5; sc.ob];
        y.copy_from(&sentinel).unwrap();
        Self { w, x, y, input, sentinel }
    }
    fn project(&mut self, ctx: &Context<'_>, shape: Q5KProjectionShape) -> Result<(), Error> {
        ctx.q5_k_q8_1(&self.w, &self.x, &mut self.y, shape)
    }
    fn release(self) {
        self.w.release().unwrap();
        self.x.release().unwrap();
        self.y.release().unwrap();
    }
    fn discard(self) {
        drop(self.w);
        drop(self.x);
        drop(self.y);
    }
}
fn check_bounds(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    for shape in [
        Q5KProjectionShape { rows: 0, columns: 256 },
        Q5KProjectionShape { rows: 1, columns: 0 },
        Q5KProjectionShape { rows: 1, columns: 255 },
        Q5KProjectionShape { rows: 1, columns: 257 },
        Q5KProjectionShape { rows: usize::MAX, columns: 256 },
        Q5KProjectionShape { rows: 1, columns: usize::MAX },
        Q5KProjectionShape { rows: i32::MAX as usize + 1, columns: 256 },
    ] {
        assert_eq!(fx.project(ctx, shape), Err(Error::InvalidQ5KProjectionShape));
    }
    assert_eq!(trace().len(), sc.before, "structural admission before native mutation");
}
fn check_sizes(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    let shape = sc.shape();
    for which in 0..3 {
        let mut short = ctx.allocate([sc.wb, sc.xb, sc.ob][which] - 1).unwrap();
        let mark = trace().len();
        let r = match which {
            0 => ctx.q5_k_q8_1(&short, &fx.x, &mut fx.y, shape),
            1 => ctx.q5_k_q8_1(&fx.w, &short, &mut fx.y, shape),
            _ => ctx.q5_k_q8_1(&fx.w, &fx.x, &mut short, shape),
        };
        assert_eq!(r, Err(Error::InvalidQ5KProjectionShape));
        assert_eq!(trace().len(), mark);
        short.release().unwrap();
    }
}
fn check_context(ctx: &Context<'_>, device: &Device<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    let other = device.create_context(2048).unwrap();
    let otherx = other.allocate(sc.xb).unwrap();
    let mark = trace().len();
    assert_eq!(ctx.q5_k_q8_1(&fx.w, &otherx, &mut fx.y, sc.shape()), Err(Error::ContextMismatch));
    assert_eq!(trace().len(), mark);
    otherx.release().unwrap();
    other.close().unwrap();
}
fn check_success(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    assert_eq!(ctx.allocated_bytes(), sc.resident);
    fx.project(ctx, sc.shape()).unwrap();
    let rows = trace();
    assert_eq!(count(&rows, "module_q5"), 1);
    assert_eq!(count(&rows, "lookup_quant"), 1);
    assert_eq!(count(&rows, "lookup_projection"), 1);
    assert_eq!(count(&rows, "q5_quant_complete"), 2);
    assert_eq!(count(&rows, "q5_projection_complete"), 2);
    assert!(
        rows.iter()
            .filter(|r| r.stage == "q5_projection_launch")
            .all(|r| r.bytes == if sc.n < 2048 { sc.m.div_ceil(4) } else { sc.m })
    );
}
fn check_poisoned_failure(ctx: &Context<'_>, result: Result<(), Error>, resident: usize) {
    assert!(driver_codes(&result.unwrap_err()).contains(&700));
    assert!(ctx.allocated_bytes() > resident, "uncertain scratch stays charged");
    let mark = trace().len();
    assert_eq!(ctx.synchronize(), Err(Error::ContextPoisoned));
    assert_eq!(trace().len(), mark);
}
fn check_launch_failure(ctx: &Context<'_>, result: Result<(), Error>, sc: &Scenario) {
    assert!(driver_codes(&result.unwrap_err()).contains(&700));
    if sc.case != "free" && sc.case != "unload" {
        assert_eq!(ctx.allocated_bytes(), sc.resident);
    }
}
fn check_outcome(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario, result: Result<(), Error>) {
    match sc.case.as_str() {
        "success" | "small_tail" | "large_boundary" => {
            result.unwrap();
            check_success(ctx, fx, sc);
        }
        "budget" => {
            assert_eq!(result, Err(Error::BudgetExceeded));
            assert_eq!(trace().len(), sc.before);
        }
        "nan" | "inf" | "sum_overflow" => {
            assert_eq!(result, Err(Error::InvalidQ8Activation));
            assert_eq!(ctx.allocated_bytes(), sc.resident);
            assert_eq!(count(&trace(), "q5_projection_launch"), 0);
            ctx.synchronize().unwrap();
        }
        "unload" => {
            result.unwrap();
        }
        "null_module" | "null_function" => {
            assert!(matches!(result, Err(Error::InvalidDriverValue(_))));
            assert_eq!(count(&trace(), "q5_projection_launch"), 0);
        }
        "quant_sync" | "projection_sync" | "quant_restore" | "projection_restore" => {
            check_poisoned_failure(ctx, result, sc.resident)
        }
        _ => check_launch_failure(ctx, result, sc),
    }
}
fn run_scenario(ctx: &Context<'_>, device: &Device<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    match sc.case.as_str() {
        "bounds" => check_bounds(ctx, fx, sc),
        "sizes" => check_sizes(ctx, fx, sc),
        "context" => check_context(ctx, device, fx, sc),
        _ => {
            let result = fx.project(ctx, sc.shape());
            check_outcome(ctx, fx, sc, result);
        }
    }
}
const UNPUBLISHED_OUTPUT: [&str; 12] = [
    "bounds",
    "sizes",
    "context",
    "budget",
    "nan",
    "inf",
    "sum_overflow",
    "load",
    "second_lookup",
    "null_module",
    "null_function",
    "quant_launch",
];
fn release_buffers(fx: Fixture<'_>, sc: &Scenario) {
    if sc.poisoned() {
        fx.discard();
        return;
    }
    if UNPUBLISHED_OUTPUT.contains(&sc.case.as_str()) {
        let mut data = vec![0; sc.ob];
        fx.y.copy_to(&mut data).unwrap();
        assert_eq!(data, fx.sentinel, "refusal did not publish output");
    }
    let mut data = vec![0; sc.xb];
    fx.x.copy_to(&mut data).unwrap();
    assert_eq!(data, fx.input);
    fx.release();
}
fn close_and_check(ctx: Context<'_>, sc: &Scenario) {
    let close = ctx.close();
    if sc.case == "unload" {
        assert!(driver_codes(&close.unwrap_err()).contains(&700));
    } else {
        close.unwrap();
    }
    let rows = trace();
    assert_eq!(count(&rows, "destroy"), if sc.case == "context" { 2 } else { 1 });
    assert_eq!(count(&rows, "unsafe_q5_pending_free"), 0);
    assert_eq!(count(&rows, "unsafe_pending_unload"), 0);
    if !sc.poisoned() {
        assert_eq!(rows.last().unwrap().charged, 0);
        for r in rows.iter().filter(|r| r.stage == "pop" && r.code == 0) {
            assert_eq!(r.current, 0x11);
            assert_eq!(r.depth, 0);
        }
    }
}
#[test]
#[ignore = "only invoked by isolated_q5_protocol_matrix"]
fn q5_fixture_child() {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(), Ok("1"));
    let case = std::env::var("LELEKA_Q5_CASE").unwrap();
    assert!(CASES.contains(&case.as_str()));
    let mut sc = Scenario::new(case);
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(if sc.case == "budget" { sc.resident } else { 16384 }).unwrap();
    let mut fx = Fixture::new(&ctx, &sc);
    sc.before = trace().len();
    run_scenario(&ctx, &device, &mut fx, &sc);
    release_buffers(fx, &sc);
    close_and_check(ctx, &sc);
    println!("Q5_CHILD {} owned_cleanup=consumed numeric_proof=mock_only", sc.case);
}
