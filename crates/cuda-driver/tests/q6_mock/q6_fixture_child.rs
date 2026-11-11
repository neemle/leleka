//! Tests of q6_mock by topic (moved out of the test file by STRA-338): q6_fixture_child.

#[allow(unused_imports)]
use super::*;
use leleka_cuda_driver::{Context, Device, DeviceBuffer};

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
            "large_boundary" => (3, 1024),
            _ => (1, 256),
        };
        let (wb, xb, ob) = (m * (n / 256) * 210, n * 4, m * 4);
        Self { case, m, n, wb, xb, ob, resident: wb + xb + ob, before: 0 }
    }
    fn shape(&self) -> Q6KProjectionShape {
        Q6KProjectionShape { rows: self.m, columns: self.n }
    }
    fn poisoned(&self) -> bool {
        ["quant_sync", "quant_all_fail", "projection_sync", "quant_restore", "projection_restore"]
            .contains(&self.case.as_str())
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
    fn project(&mut self, ctx: &Context<'_>, shape: Q6KProjectionShape) -> Result<(), Error> {
        ctx.q6_k_q8_1(&self.w, &self.x, &mut self.y, shape)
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
fn check_cache_partition(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    let q5_shape = Q5KProjectionShape { rows: sc.m, columns: sc.n };
    let mut q5w = ctx.allocate(176).unwrap();
    q5w.copy_from(&[0; 176]).unwrap();
    ctx.q5_k_q8_1(&q5w, &fx.x, &mut fx.y, q5_shape).unwrap();
    fx.project(ctx, sc.shape()).unwrap();
    ctx.q5_k_q8_1(&q5w, &fx.x, &mut fx.y, q5_shape).unwrap();
    fx.project(ctx, sc.shape()).unwrap();
    let rows = trace();
    assert_eq!(count(&rows, "module_q5"), 1);
    assert_eq!(count(&rows, "module_q6"), 1);
    assert_eq!(count(&rows, "q5_projection_complete"), 2);
    assert_eq!(count(&rows, "q6_projection_complete"), 2);
    q5w.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), sc.resident);
}
fn check_bounds(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    for shape in [
        Q6KProjectionShape { rows: 0, columns: 256 },
        Q6KProjectionShape { rows: 1, columns: 0 },
        Q6KProjectionShape { rows: 1, columns: 255 },
        Q6KProjectionShape { rows: 1, columns: 257 },
        Q6KProjectionShape { rows: usize::MAX, columns: 256 },
        Q6KProjectionShape { rows: 1, columns: usize::MAX },
        Q6KProjectionShape { rows: i32::MAX as usize + 1, columns: 256 },
    ] {
        assert_eq!(fx.project(ctx, shape), Err(Error::InvalidQ6KProjectionShape));
    }
    assert_eq!(trace().len(), sc.before, "structural admission before native mutation");
}
fn check_sizes(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    let shape = sc.shape();
    for which in 0..3 {
        let mut short = ctx.allocate([sc.wb, sc.xb, sc.ob][which] - 1).unwrap();
        let mark = trace().len();
        let r = match which {
            0 => ctx.q6_k_q8_1(&short, &fx.x, &mut fx.y, shape),
            1 => ctx.q6_k_q8_1(&fx.w, &short, &mut fx.y, shape),
            _ => ctx.q6_k_q8_1(&fx.w, &fx.x, &mut short, shape),
        };
        assert_eq!(r, Err(Error::InvalidQ6KProjectionShape));
        assert_eq!(trace().len(), mark);
        short.release().unwrap();
    }
}
fn check_context(ctx: &Context<'_>, device: &Device<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    let other = device.create_context(1024).unwrap();
    let otherx = other.allocate(sc.xb).unwrap();
    let mark = trace().len();
    assert_eq!(ctx.q6_k_q8_1(&fx.w, &otherx, &mut fx.y, sc.shape()), Err(Error::ContextMismatch));
    assert_eq!(
        ctx.q6_k_q8_1(&fx.w, &otherx, &mut fx.y, Q6KProjectionShape { rows: 0, columns: 0 }),
        Err(Error::ContextMismatch)
    );
    assert_eq!(trace().len(), mark);
    otherx.release().unwrap();
    other.close().unwrap();
}
fn check_success(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    assert_eq!(ctx.allocated_bytes(), sc.resident);
    fx.project(ctx, sc.shape()).unwrap();
    let rows = trace();
    assert_eq!(count(&rows, "module_q6"), 1);
    assert_eq!(count(&rows, "lookup_quant"), 1);
    assert_eq!(count(&rows, "lookup_projection"), 1);
    assert_eq!(count(&rows, "q6_quant_complete"), 2);
    assert_eq!(count(&rows, "q6_projection_complete"), 2);
    assert!(
        rows.iter()
            .filter(|r| r.stage == "q6_projection_launch")
            .all(|r| r.bytes == if sc.n < 1024 { sc.m.div_ceil(4) } else { sc.m })
    );
}
fn check_poisoned_failure(ctx: &Context<'_>, fx: &mut Fixture<'_>, sc: &Scenario, result: Result<(), Error>) {
    let codes = driver_codes(&result.unwrap_err());
    if sc.case == "quant_all_fail" {
        assert_eq!(codes, [700, 700, 700]);
    } else {
        assert!(codes.contains(&700));
    }
    assert!(ctx.allocated_bytes() > sc.resident, "uncertain scratch stays charged");
    let mark = trace().len();
    assert_eq!(fx.project(ctx, Q6KProjectionShape { rows: 0, columns: 0 }), Err(Error::ContextPoisoned));
    assert_eq!(ctx.synchronize(), Err(Error::ContextPoisoned));
    assert_eq!(trace().len(), mark);
}
fn check_launch_failure(ctx: &Context<'_>, sc: &Scenario, result: Result<(), Error>) {
    let case = sc.case.as_str();
    assert!(driver_codes(&result.unwrap_err()).contains(&700));
    if case == "quant_all_fail" {
        unreachable!();
    }
    assert_eq!(
        count(&trace(), "q6_projection_launch"),
        if case == "projection_launch" || case == "free" { 1 } else { 0 }
    );
    if case != "free" && case != "unload" {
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
            assert_eq!(count(&trace(), "q6_projection_launch"), 0);
            ctx.synchronize().unwrap();
        }
        "unload" => {
            result.unwrap();
        }
        "null_module" | "null_function" => {
            assert!(matches!(result, Err(Error::InvalidDriverValue(_))));
            assert_eq!(count(&trace(), "q6_projection_launch"), 0);
        }
        "quant_sync" | "projection_sync" | "quant_restore" | "projection_restore" | "quant_all_fail" => {
            check_poisoned_failure(ctx, fx, sc, result)
        }
        _ => check_launch_failure(ctx, sc, result),
    }
}
fn run_scenario(ctx: &Context<'_>, device: &Device<'_>, fx: &mut Fixture<'_>, sc: &Scenario) {
    match sc.case.as_str() {
        "cache_partition" => check_cache_partition(ctx, fx, sc),
        "bounds" => check_bounds(ctx, fx, sc),
        "sizes" => check_sizes(ctx, fx, sc),
        "context" => check_context(ctx, device, fx, sc),
        _ => {
            let result = fx.project(ctx, sc.shape());
            check_outcome(ctx, fx, sc, result);
        }
    }
}
const UNPUBLISHED_OUTPUT: [&str; 17] = [
    "bounds",
    "sizes",
    "context",
    "budget",
    "nan",
    "inf",
    "sum_overflow",
    "load",
    "first_lookup",
    "second_lookup",
    "second_alloc",
    "status_init",
    "status_read",
    "quant_all_fail",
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
fn assert_quant_all_fail_stages(sc: &Scenario) {
    if sc.case == "quant_all_fail" {
        let failed = trace().into_iter().filter(|r| r.code == 700).map(|r| r.stage).collect::<Vec<_>>();
        assert_eq!(failed, ["launch", "sync", "pop"]);
    }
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
    assert_eq!(count(&rows, "unsafe_q6_pending_free"), 0);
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
#[ignore = "only invoked by isolated_q6_protocol_matrix"]
fn q6_fixture_child() {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(), Ok("1"));
    let case = std::env::var("LELEKA_Q6_CASE").unwrap();
    assert!(CASES.contains(&case.as_str()));
    let mut sc = Scenario::new(case);
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(if sc.case == "budget" { sc.resident } else { 16384 }).unwrap();
    let mut fx = Fixture::new(&ctx, &sc);
    sc.before = trace().len();
    run_scenario(&ctx, &device, &mut fx, &sc);
    release_buffers(fx, &sc);
    assert_quant_all_fail_stages(&sc);
    close_and_check(ctx, &sc);
    println!("Q6_CHILD {} owned_cleanup=consumed numeric_proof=mock_only", sc.case);
}
