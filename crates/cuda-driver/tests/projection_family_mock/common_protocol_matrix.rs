//! Tests of projection_family_mock by topic (moved out of the test file by STRA-338): common_protocol_matrix.

#[allow(unused_imports)]
use super::*;
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{path::Path, process::Output};

#[derive(Default)]
struct TransportCase {
    name: String,
    n: usize,
    base: &'static str,
    family: &'static str,
    status: u32,
    failure: bool,
    close_failure: bool,
}

const TRANSPORT_FAULTS: [&str; 7] = ["load", "lookup:1", "lookup:1,unload:1", "htod:2", "dtoh:1", "free:1", "free:2"];
const QUANT_FAULTS: [&str; 4] =
    ["quant_launch", "quant_sync", "quant_restore", "quant_launch,quant_sync,quant_restore"];

fn transport_cases() -> Vec<TransportCase> {
    let mut cases = Vec::new();
    for n in [32, 64, 96, 224, 256, 288, 640] {
        cases.push(TransportCase { name: format!("tail{n}"), n, ..Default::default() });
    }
    for status in [1u32, 2, 3, 0x80000000] {
        cases.push(TransportCase { name: format!("status{status}"), n: 640, status, ..Default::default() });
    }
    for fault in TRANSPORT_FAULTS {
        let name = fault.replace(':', "-");
        cases.push(TransportCase { name, n: 640, base: fault, failure: true, ..Default::default() });
    }
    for fault in QUANT_FAULTS {
        let name = fault.replace(',', "-");
        cases.push(TransportCase { name, n: 640, family: fault, failure: true, ..Default::default() });
    }
    for fault in ["unload:1", "destroy:1"] {
        let name = format!("close-{}", fault.replace(':', "-"));
        cases.push(TransportCase { name, n: 640, base: fault, close_failure: true, ..Default::default() });
    }
    cases
}

fn spawn_transport_child(unit: &str, trace: &Path, case: &TransportCase) -> Output {
    Command::new(unit)
        .args(["--exact", "family_tests::family_quantizer_transport_child", "--ignored", "--nocapture"])
        .env("MOCK_CUDA_TRACE", trace)
        .env("LELEKA_FAMILY_N", case.n.to_string())
        .env("MOCK_CUDA_FAIL", case.base)
        .env("MOCK_CUDA_FAMILY_FAIL", case.family)
        .env("MOCK_FAMILY_STATUS", case.status.to_string())
        .env("LELEKA_FAMILY_EXPECT_FAILURE", if case.failure { "1" } else { "0" })
        .env("LELEKA_FAMILY_CLOSE_FAILURE", if case.close_failure { "1" } else { "0" })
        .output()
        .unwrap()
}

fn write_child_output(root: &Path, stem: &str, out: &Output) {
    fs::write(root.join(format!("{stem}.stdout")), &out.stdout).unwrap();
    fs::write(root.join(format!("{stem}.stderr")), &out.stderr).unwrap();
    assert!(
        out.status.success(),
        "{stem}: {} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_transport_trace(case: &TransportCase, trace: &str) {
    assert!(!trace.contains("unsafe_"));
    if !case.failure {
        assert!(trace.contains("family_quant_complete"));
    }
    if case.close_failure || case.name == "lookup-1,unload-1" {
        assert_eq!(trace.lines().filter(|l| l.starts_with("unload ")).count(), 1, "consumed unload cannot be retried");
    }
    if case.name == "quant_sync" {
        assert!(!trace.lines().any(|line| line.starts_with("free ")));
    }
}

fn run_transport_case(root: &Path, unit: &str, case: &TransportCase) {
    let name = &case.name;
    let trace = root.join(format!("{name}.trace"));
    let out = spawn_transport_child(unit, &trace, case);
    write_child_output(root, name, &out);
    assert_transport_trace(case, &fs::read_to_string(trace).unwrap());
    println!("FAMILY_TRANSPORT PASS {name} n={}", case.n);
}

/// Which of the ten projection modes this producer build admits (one env flag per format slot).
fn enabled_modes() -> [bool; 10] {
    const FLAGS: [&str; 10] = [
        "LELEKA_FAMILY_Q8_ENABLED",
        "LELEKA_FAMILY_Q4K_ENABLED",
        "LELEKA_FAMILY_IQ3XXS_ENABLED",
        "LELEKA_FAMILY_IQ3S_ENABLED",
        "LELEKA_FAMILY_IQ2S_ENABLED",
        "LELEKA_FAMILY_IQ4NL_ENABLED",
        "LELEKA_FAMILY_IQ4NL_ENABLED",
        "LELEKA_FAMILY_IQ4XS_ENABLED",
        "LELEKA_FAMILY_IQ4XS_ENABLED",
        "LELEKA_FAMILY_Q2_ENABLED",
    ];
    FLAGS.map(|flag| std::env::var(flag).as_deref() == Ok("1"))
}

fn refuse_foreign_context(driver: &Driver, context: &Context<'_>, w: &DeviceBuffer<'_>, y: &mut DeviceBuffer<'_>) {
    let foreign = driver.device(0).unwrap().create_context(64).unwrap();
    let z = foreign.allocate(4).unwrap();
    assert_eq!(
        context.project_q8_1(w, &z, y, ProjectionSpec { kind: KINDS[0], rows: 1, columns: 32 }),
        Err(Error::ContextMismatch)
    );
    // Release the completed admission/refusal fixtures before allocating the
    // mixed-mode matrix below. The mock has a deliberately finite buffer table.
    drop(z);
    foreign.close().unwrap();
}

fn refuse_unavailable(driver: &Driver, context: &Context<'_>, enabled: &[bool; 10], trace: &Path) {
    let mut w = context.allocate(4).unwrap();
    w.copy_from(&[3; 4]).unwrap();
    let x = context.allocate(4).unwrap();
    let mut y = context.allocate(4).unwrap();
    y.copy_from(&[99; 4]).unwrap();
    let before = fs::read(trace).unwrap();
    let charged = context.allocated_bytes();
    for (index, kind) in KINDS.into_iter().enumerate() {
        let refusal = if enabled[index] { Error::InvalidProjectionShape } else { Error::UnsupportedProjection };
        let spec = ProjectionSpec { kind, rows: 0, columns: usize::MAX };
        assert_eq!(context.project_q8_1(&w, &x, &mut y, spec), Err(refusal));
    }
    assert_eq!(fs::read(trace).unwrap(), before);
    assert_eq!(context.allocated_bytes(), charged);
    let mut bytes = [0; 4];
    y.copy_to(&mut bytes).unwrap();
    assert_eq!(bytes, [99; 4]);
    refuse_foreign_context(driver, context, &w, &mut y);
    drop(w);
    drop(x);
    drop(y);
}

type PublicCase = (String, &'static str, &'static str, u32);

const PUBLIC_BASE_FAULTS: [&str; 14] = [
    "load:1",
    "load:2",
    "lookup:1",
    "lookup:2",
    "lookup:2,unload:1",
    "alloc:4",
    "alloc:5",
    "htod:4",
    "dtoh:1",
    "free:1",
    "free:2",
    "unload:1",
    "unload:2",
    "destroy:1",
];
const PUBLIC_FAMILY_FAULTS: [&str; 7] = [
    "quant_launch",
    "projection_launch",
    "quant_sync",
    "projection_sync",
    "quant_restore",
    "projection_restore",
    "projection_launch,projection_sync,projection_restore",
];

fn public_cases() -> Vec<PublicCase> {
    let mut public_cases = vec![
        ("success".to_string(), "", "", 0),
        ("shape".to_string(), "", "", 0),
        ("size".to_string(), "", "", 0),
        ("budget".to_string(), "", "", 0),
        ("recover".to_string(), "lookup:2", "", 0),
    ];
    for status in [1u32, 2, 3, 0x80000000] {
        public_cases.push((format!("status{status}"), "", "", status));
    }
    for fault in PUBLIC_BASE_FAULTS {
        public_cases.push((fault.to_string(), fault, "", 0));
    }
    for fault in PUBLIC_FAMILY_FAULTS {
        public_cases.push((fault.to_string(), "", fault, 0));
    }
    public_cases
}

fn run_public_case(root: &Path, current: &Path, mode: usize, case: &PublicCase) {
    let (name, base, family, status) = case;
    let stem = format!("public-mode{mode}-{}", name.replace([':', ','], "-"));
    let child_trace = root.join(format!("{stem}.trace"));
    let out = Command::new(current)
        .args(["--exact", "family_public_q8_child", "--ignored", "--nocapture"])
        .env("LELEKA_FAMILY_PUBLIC_MODE", mode.to_string())
        .env("LELEKA_FAMILY_PUBLIC_CASE", name)
        .env("MOCK_CUDA_TRACE", &child_trace)
        .env("MOCK_CUDA_FAIL", base)
        .env("MOCK_CUDA_FAMILY_FAIL", family)
        .env("MOCK_FAMILY_STATUS", status.to_string())
        .output()
        .unwrap();
    write_child_output(root, &stem, &out);
    let trace = fs::read_to_string(child_trace).unwrap();
    assert!(!trace.contains("unsafe_"));
    println!("FAMILY_PUBLIC_CASE PASS mode={mode} {name}");
}

fn run_public_modes(root: &Path, enabled: &[bool; 10]) {
    for (mode, &admitted) in enabled.iter().enumerate() {
        if !admitted {
            continue;
        }
        let current = std::env::current_exe().unwrap();
        for case in public_cases() {
            run_public_case(root, &current, mode, &case);
        }
    }
}

fn filled<'a>(context: &'a Context<'_>, fill: u8, bytes: usize) -> DeviceBuffer<'a> {
    let mut buffer = context.allocate(bytes).unwrap();
    buffer.copy_from(&vec![fill; bytes]).unwrap();
    buffer
}

struct MixedBuffers<'a> {
    q8: DeviceBuffer<'a>,
    q4k: DeviceBuffer<'a>,
    iq3: DeviceBuffer<'a>,
    iq3s: DeviceBuffer<'a>,
    iq2s: DeviceBuffer<'a>,
    iq4nl: DeviceBuffer<'a>,
    iq4xs: DeviceBuffer<'a>,
    q2: DeviceBuffer<'a>,
    short: DeviceBuffer<'a>,
    wide: DeviceBuffer<'a>,
    q2_activation: DeviceBuffer<'a>,
}

impl<'a> MixedBuffers<'a> {
    fn new(context: &'a Context<'_>) -> Self {
        Self {
            q8: filled(context, 3, 34),
            q4k: filled(context, 3, 144),
            iq3: filled(context, 3, 98),
            iq3s: filled(context, 3, 110),
            iq2s: filled(context, 3, 82),
            iq4nl: filled(context, 3, 18),
            iq4xs: filled(context, 3, 136),
            q2: filled(context, 3, 18),
            short: filled(context, 0, 128),
            wide: filled(context, 0, 1024),
            q2_activation: filled(context, 0, 256),
        }
    }

    /// (weights, activation, mode, columns) of the eleven mixed public projections.
    fn cases(&self) -> [(&DeviceBuffer<'a>, &DeviceBuffer<'a>, usize, usize); 11] {
        [
            (&self.q8, &self.short, 0, 32),
            (&self.q4k, &self.wide, 1, 256),
            (&self.iq3, &self.wide, 2, 256),
            (&self.iq3s, &self.wide, 3, 256),
            (&self.iq2s, &self.wide, 4, 256),
            (&self.iq4nl, &self.short, 5, 32),
            (&self.iq4nl, &self.short, 6, 32),
            (&self.iq4xs, &self.wide, 7, 256),
            (&self.iq4xs, &self.wide, 8, 256),
            (&self.q2, &self.q2_activation, 9, 64),
            (&self.q8, &self.short, 0, 32),
        ]
    }

    fn release(self) {
        drop(self.wide);
        drop(self.q2_activation);
        drop(self.short);
        drop(self.iq3);
        drop(self.iq4nl);
        drop(self.iq4xs);
        drop(self.q2);
        drop(self.iq2s);
        drop(self.iq3s);
        drop(self.q4k);
        drop(self.q8);
    }
}

fn count_lines_starting(trace: &str, label: &str) -> usize {
    trace.lines().filter(|line| line.starts_with(label)).count()
}

fn assert_mixed_trace(mixed: &str) {
    for label in [
        "module_family_quantizer ",
        "module_family_q8 ",
        "module_family_q4k ",
        "module_family_iq3xxs ",
        "module_family_iq3s ",
        "module_family_iq2s ",
        "module_family_iq4nl ",
        "module_family_iq4xs ",
        "module_family_q2 ",
    ] {
        assert_eq!(count_lines_starting(mixed, label), 1);
    }
    assert_eq!(count_lines_starting(mixed, "family_projection_complete "), 2);
    assert_eq!(count_lines_starting(mixed, "family_q4k_projection_complete "), 1);
    assert_eq!(count_lines_starting(mixed, "family_iq3xxs_projection_complete "), 1);
    for label in ["family_iq3s_projection_complete ", "family_iq2s_projection_complete "] {
        assert_eq!(count_lines_starting(mixed, label), 1);
    }
    assert_eq!(count_lines_starting(mixed, "family_iq4nl_projection_complete "), 2);
    assert_eq!(count_lines_starting(mixed, "family_iq4xs_projection_complete "), 2);
    assert_eq!(count_lines_starting(mixed, "family_q2_projection_complete "), 1);
}

fn mixed_public_cache(context: &Context<'_>, trace: &Path) {
    // One owner, one shared quantizer, distinct format slots (with the
    // IQ4_NL dense/routed entries sharing their single paired module).
    // Neither
    // format may inherit the other's cached function or launch geometry.
    let mixed = MixedBuffers::new(context);
    let mut output = context.allocate(4).unwrap();
    let charged = context.allocated_bytes();
    for (weights, activation, mode, columns) in mixed.cases() {
        let spec = ProjectionSpec { kind: KINDS[mode], rows: 1, columns };
        context
            .project_q8_1(weights, activation, &mut output, spec)
            .unwrap_or_else(|error| panic!("mixed public mode {mode}: {error:?}"));
        assert_eq!(context.allocated_bytes(), charged);
        let mut bytes = [0; 4];
        output.copy_to(&mut bytes).unwrap();
        assert_eq!(bytes, 17f32.to_le_bytes());
    }
    assert_mixed_trace(&fs::read_to_string(trace).unwrap());
    println!("FAMILY_MIXED_CACHE PASS q8-q4k-iq3xxs-iq3s-iq2s-iq4nl-iq4xs-q2-q8 shared_quantizer=true");
    drop(output);
    mixed.release();
}

#[test]
#[ignore = "isolated GPU-hidden Linux CPU ELF only"]
fn common_protocol_matrix() {
    assert_eq!(std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(), Ok("1"));
    let root = PathBuf::from(std::env::var("LELEKA_FAMILY_ROOT").unwrap());
    assert!(root.is_absolute());
    let unit = std::env::var("LELEKA_FAMILY_UNIT_ELF").unwrap();
    for case in transport_cases() {
        run_transport_case(&root, &unit, &case);
    }
    // Production public admission has no substitute asset. All unavailable modes
    // must preserve trace, output, charge and cache even for malformed shapes.
    let enabled = enabled_modes();
    let driver = Driver::load().unwrap();
    let context = driver.device(0).unwrap().create_context(8192).unwrap();
    let trace = PathBuf::from(std::env::var("MOCK_CUDA_TRACE").unwrap());
    refuse_unavailable(&driver, &context, &enabled, &trace);
    run_public_modes(&root, &enabled);
    if enabled.iter().all(|&mode| mode) {
        mixed_public_cache(&context, &trace);
    }
    context.close().unwrap();
}
