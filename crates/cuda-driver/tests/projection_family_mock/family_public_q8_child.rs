//! Tests of projection_family_mock by topic (moved out of the test file by STRA-338): family_public_q8_child.

#[allow(unused_imports)]
use super::*;
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::path::Path;

struct Labels {
    module: &'static str,
    completion: &'static str,
    launch: &'static str,
}

struct Probe {
    case: String,
    mode: usize,
    columns: usize,
    wbytes: usize,
    labels: Labels,
}

struct Faults {
    status: u32,
    base: String,
    family: String,
}

struct Baseline {
    trace: PathBuf,
    trace_bytes: Vec<u8>,
    charge: usize,
}

struct Fixture<'a> {
    weights: DeviceBuffer<'a>,
    activation: DeviceBuffer<'a>,
    output: DeviceBuffer<'a>,
}

impl<'a> Fixture<'a> {
    fn new(context: &'a Context<'_>, columns: usize, wbytes: usize) -> Self {
        let mut weights = context.allocate(wbytes).unwrap();
        weights.copy_from(&vec![3; wbytes]).unwrap();
        let mut activation = context.allocate(columns * 4).unwrap();
        activation.copy_from(&vec![0; columns * 4]).unwrap();
        let mut output = context.allocate(20).unwrap();
        output.copy_from(&[99; 20]).unwrap();
        Self { weights, activation, output }
    }

    fn project(&mut self, context: &Context<'_>, spec: ProjectionSpec) -> Result<(), Error> {
        context.project_q8_1(&self.weights, &self.activation, &mut self.output, spec)
    }

    fn release(self) {
        drop(self.weights);
        drop(self.activation);
        drop(self.output);
    }
}

impl Faults {
    fn from_env() -> Self {
        Self {
            status: std::env::var("MOCK_FAMILY_STATUS").unwrap_or_else(|_| "0".into()).parse::<u32>().unwrap(),
            base: std::env::var("MOCK_CUDA_FAIL").unwrap_or_default(),
            family: std::env::var("MOCK_CUDA_FAMILY_FAIL").unwrap_or_default(),
        }
    }

    fn close_fails(&self) -> bool {
        matches!(self.base.as_str(), "unload:1" | "unload:2" | "destroy:1")
    }

    fn operation_failure(&self, case: &str) -> bool {
        matches!(case, "budget" | "size" | "shape")
            || self.status != 0
            || !self.family.is_empty()
            || (!self.base.is_empty() && !self.close_fails())
    }

    fn poisoned(&self) -> bool {
        self.family.contains("sync") || self.family.contains("restore") || self.base == "lookup:2,unload:1"
    }
}

fn columns_for(mode: usize) -> usize {
    match mode {
        0 => 640,
        1 | 3 | 4 | 7 | 8 => 256,
        2 => 768,
        5 | 6 => 640,
        9 => 64,
        _ => unreachable!(),
    }
}

fn valid_weight_bytes_for(mode: usize) -> usize {
    match mode {
        0 => 3400,
        1 => 720,
        2 => 1470,
        3 => 550,
        4 => 410,
        5 | 6 => 1800,
        7 | 8 => 680,
        9 => 90,
        _ => unreachable!(),
    }
}

fn weight_bytes_for(case: &str, mode: usize) -> usize {
    let valid_weight_bytes = valid_weight_bytes_for(mode);
    if case == "size" { valid_weight_bytes - 2 } else { valid_weight_bytes }
}

fn budget_bytes_for(mode: usize) -> usize {
    match mode {
        0 => 6000,
        1 => 2000,
        2 => 5000,
        3 => 1800,
        4 => 1700,
        5 | 6 => 5000,
        7 | 8 => 1800,
        9 => 400,
        _ => unreachable!(),
    }
}

fn labels_for(mode: usize) -> Labels {
    let (module, completion, launch) = match mode {
        0 => ("module_family_q8 ", "family_projection_complete ", "family_projection_launch "),
        1 => ("module_family_q4k ", "family_q4k_projection_complete ", "family_q4k_projection_launch "),
        3 => ("module_family_iq3s ", "family_iq3s_projection_complete ", "family_iq3s_projection_launch "),
        4 => ("module_family_iq2s ", "family_iq2s_projection_complete ", "family_iq2s_projection_launch "),
        5 | 6 => ("module_family_iq4nl ", "family_iq4nl_projection_complete ", "family_iq4nl_projection_launch "),
        7 | 8 => ("module_family_iq4xs ", "family_iq4xs_projection_complete ", "family_iq4xs_projection_launch "),
        9 => ("module_family_q2 ", "family_q2_projection_complete ", "family_q2_projection_launch "),
        _ => ("module_family_iq3xxs ", "family_iq3xxs_projection_complete ", "family_iq3xxs_projection_launch "),
    };
    Labels { module, completion, launch }
}

fn child_selection() -> (String, usize) {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(), Ok("1"));
    assert_eq!(std::env::var("LELEKA_FAMILY_Q8_ENABLED").as_deref(), Ok("1"));
    let case = std::env::var("LELEKA_FAMILY_PUBLIC_CASE").unwrap();
    let mode: usize = std::env::var("LELEKA_FAMILY_PUBLIC_MODE").unwrap_or_else(|_| "0".into()).parse().unwrap();
    assert!(mode <= 9);
    if mode == 9 {
        assert_eq!(std::env::var("LELEKA_FAMILY_Q2_ENABLED").as_deref(), Ok("1"));
    }
    (case, mode)
}

fn open_context<'d>(driver: &'d Driver, case: &str, mode: usize) -> Context<'d> {
    let budget = if case == "budget" { budget_bytes_for(mode) } else { 8192 };
    driver.device(0).unwrap().create_context(budget).unwrap()
}

fn capture_baseline(context: &Context<'_>) -> Baseline {
    let trace = PathBuf::from(std::env::var("MOCK_CUDA_TRACE").unwrap());
    Baseline { trace_bytes: fs::read(&trace).unwrap(), charge: context.allocated_bytes(), trace }
}

fn count_rows(rows: &str, label: &str) -> usize {
    rows.lines().filter(|l| l.starts_with(label)).count()
}

fn expected_output() -> Vec<u8> {
    (0..5).flat_map(|r| (17f32 + r as f32).to_le_bytes()).collect()
}

fn assert_outcome(context: &Context<'_>, probe: &Probe, faults: &Faults, result: &Result<(), Error>, base: &Baseline) {
    let case = &probe.case;
    assert_eq!(result.is_err(), faults.operation_failure(case), "{case}: {result:?}");
    if matches!(case.as_str(), "budget" | "size" | "shape") {
        assert_eq!(*result, Err(if case == "budget" { Error::BudgetExceeded } else { Error::InvalidProjectionShape }));
        assert_eq!(fs::read(&base.trace).unwrap(), base.trace_bytes);
        assert_eq!(context.allocated_bytes(), base.charge);
    } else if faults.status != 0 {
        assert_eq!(*result, Err(Error::InvalidQ8Activation));
    }
}

fn expected_charge(probe: &Probe, faults: &Faults, before: usize) -> usize {
    let scratch_bytes = probe.columns / 32 * 36;
    if faults.poisoned() {
        before + scratch_bytes + 4
    } else if faults.base == "free:1" {
        before + 4
    } else if faults.base == "free:2" {
        before + scratch_bytes
    } else {
        before
    }
}

fn clean_spec(probe: &Probe) -> ProjectionSpec {
    ProjectionSpec { kind: KINDS[probe.mode], rows: 5, columns: probe.columns }
}

fn assert_clean_run(context: &Context<'_>, probe: &Probe, fx: &mut Fixture<'_>, trace: &Path, y: &mut [u8; 20]) {
    let expected = expected_output();
    assert_eq!(y.as_slice(), expected);
    fx.project(context, clean_spec(probe)).unwrap();
    fx.output.copy_to(y).unwrap();
    assert_eq!(y.as_slice(), expected);
    let rows = fs::read_to_string(trace).unwrap();
    assert_eq!(count_rows(&rows, "module_family_quantizer "), 1);
    assert_eq!(count_rows(&rows, probe.labels.module), 1);
}

fn assert_cleanup_error_output(probe: &Probe, y: &[u8; 20], rows: &str) {
    // Both scratch frees follow a successfully synchronized projection.
    // A cleanup error retains its budget but does not undo computed output.
    assert_eq!(y.as_slice(), expected_output());
    assert_eq!(count_rows(rows, probe.labels.completion), 1);
}

fn assert_buffers_unchanged(probe: &Probe, fx: &Fixture<'_>) {
    let mut x = vec![1; probe.columns * 4];
    fx.activation.copy_to(&mut x).unwrap();
    assert_eq!(x, vec![0; probe.columns * 4]);
    let mut w = vec![0; probe.wbytes];
    fx.weights.copy_to(&mut w).unwrap();
    assert_eq!(w, vec![3; probe.wbytes]);
}

fn assert_live_state(context: &Context<'_>, probe: &Probe, faults: &Faults, fx: &mut Fixture<'_>, seen: (&Path, &str)) {
    let (trace, rows) = seen;
    let mut y = [0; 20];
    fx.output.copy_to(&mut y).unwrap();
    if !faults.operation_failure(&probe.case) {
        assert_clean_run(context, probe, fx, trace, &mut y);
    } else if matches!(faults.base.as_str(), "free:1" | "free:2") {
        assert_cleanup_error_output(probe, &y, rows);
    } else if !faults.family.contains("projection") {
        assert_eq!(y, [99; 20]);
        assert!(!rows.lines().any(|l| l.starts_with(probe.labels.launch)));
    }
    assert_buffers_unchanged(probe, fx);
}

fn assert_poisoned_output(fx: &Fixture<'_>) {
    let mut y = [99; 20];
    assert_eq!(fx.output.copy_to(&mut y), Err(Error::ContextPoisoned));
    assert_eq!(y, [99; 20]);
}

fn assert_recovery(context: &Context<'_>, probe: &Probe, fx: &mut Fixture<'_>, base: &Baseline) {
    fx.project(context, clean_spec(probe)).unwrap();
    let rows = fs::read_to_string(&base.trace).unwrap();
    assert_eq!(count_rows(&rows, "module_family_quantizer "), 1);
    assert_eq!(count_rows(&rows, probe.labels.module), 2);
    assert_eq!(count_rows(&rows, "unload "), 1);
    assert_eq!(count_rows(&rows, probe.labels.completion), 1);
    assert_eq!(context.allocated_bytes(), base.charge);
}

fn close_context(context: Context<'_>, faults: &Faults, poisoned: bool) {
    let close = context.close();
    if faults.close_fails() {
        assert!(close.is_err());
    } else if !poisoned {
        close.unwrap();
    }
}

fn assert_final_trace(trace: &Path, faults: &Faults) {
    let rows = fs::read_to_string(trace).unwrap();
    assert!(!rows.contains("unsafe_"));
    if faults.base == "unload:1" {
        assert_eq!(count_rows(&rows, "unload "), 1);
    }
    if faults.base == "unload:2" {
        assert_eq!(count_rows(&rows, "unload "), 2);
    }
}

#[test]
#[ignore = "requires frozen integrated assets; CPU transport only"]
fn family_public_q8_child() {
    let (case, mode) = child_selection();
    let columns = columns_for(mode);
    let labels = labels_for(mode);
    let driver = Driver::load().unwrap();
    let context = open_context(&driver, &case, mode);
    let wbytes = weight_bytes_for(&case, mode);
    let mut fx = Fixture::new(&context, columns, wbytes);
    let base = capture_baseline(&context);
    let spec_columns = if case == "shape" { columns + 1 } else { columns };
    let result = fx.project(&context, ProjectionSpec { kind: KINDS[mode], rows: 5, columns: spec_columns });
    let faults = Faults::from_env();
    let probe = Probe { case, mode, columns, wbytes, labels };
    assert_outcome(&context, &probe, &faults, &result, &base);
    let rows = fs::read_to_string(&base.trace).unwrap();
    let poisoned = faults.poisoned();
    assert_eq!(context.allocated_bytes(), expected_charge(&probe, &faults, base.charge));
    if !poisoned {
        assert_live_state(&context, &probe, &faults, &mut fx, (&base.trace, &rows));
    } else {
        assert_poisoned_output(&fx);
    }
    if probe.case == "recover" {
        assert_recovery(&context, &probe, &mut fx, &base);
    }
    fx.release();
    close_context(context, &faults, poisoned);
    assert_final_trace(&base.trace, &faults);
    println!("FAMILY_PUBLIC PASS mode={mode} {} transport_only=true", probe.case);
}
