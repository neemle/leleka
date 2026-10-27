#![cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
use leleka_cuda_driver::{
    DenseFormat as D, Driver, Error, ProjectionKind as K, ProjectionSpec, RoutedFormat as R,
};
use std::{fs, path::PathBuf, process::Command};
const KINDS: [K; 10] = [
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
#[test]
#[ignore = "isolated GPU-hidden Linux CPU ELF only"]
fn common_protocol_matrix() {
    assert_eq!(
        std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(),
        Ok("1")
    );
    let root = PathBuf::from(std::env::var("LELEKA_FAMILY_ROOT").unwrap());
    assert!(root.is_absolute());
    let unit = std::env::var("LELEKA_FAMILY_UNIT_ELF").unwrap();
    let mut cases = Vec::new();
    for n in [32, 64, 96, 224, 256, 288, 640] {
        cases.push((format!("tail{n}"), n, "", "", 0, false, false));
    }
    for status in [1u32, 2, 3, 0x80000000] {
        cases.push((format!("status{status}"), 640, "", "", status, false, false));
    }
    for fault in [
        "load",
        "lookup:1",
        "lookup:1,unload:1",
        "htod:2",
        "dtoh:1",
        "free:1",
        "free:2",
    ] {
        cases.push((fault.replace(':', "-"), 640, fault, "", 0, true, false));
    }
    for fault in [
        "quant_launch",
        "quant_sync",
        "quant_restore",
        "quant_launch,quant_sync,quant_restore",
    ] {
        cases.push((fault.replace(',', "-"), 640, "", fault, 0, true, false));
    }
    for fault in ["unload:1", "destroy:1"] {
        cases.push((
            format!("close-{}", fault.replace(':', "-")),
            640,
            fault,
            "",
            0,
            false,
            true,
        ));
    }
    for (name, n, base, family, status, failure, close_failure) in cases {
        let trace = root.join(format!("{name}.trace"));
        let out = Command::new(&unit)
            .args([
                "--exact",
                "family_tests::family_quantizer_transport_child",
                "--ignored",
                "--nocapture",
            ])
            .env("MOCK_CUDA_TRACE", &trace)
            .env("LELEKA_FAMILY_N", n.to_string())
            .env("MOCK_CUDA_FAIL", base)
            .env("MOCK_CUDA_FAMILY_FAIL", family)
            .env("MOCK_FAMILY_STATUS", status.to_string())
            .env(
                "LELEKA_FAMILY_EXPECT_FAILURE",
                if failure { "1" } else { "0" },
            )
            .env(
                "LELEKA_FAMILY_CLOSE_FAILURE",
                if close_failure { "1" } else { "0" },
            )
            .output()
            .unwrap();
        fs::write(root.join(format!("{name}.stdout")), &out.stdout).unwrap();
        fs::write(root.join(format!("{name}.stderr")), &out.stderr).unwrap();
        assert!(
            out.status.success(),
            "{name}: {} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let trace = fs::read_to_string(trace).unwrap();
        assert!(!trace.contains("unsafe_"));
        if !failure {
            assert!(trace.contains("family_quant_complete"));
        }
        if close_failure || name == "lookup-1,unload-1" {
            assert_eq!(
                trace.lines().filter(|l| l.starts_with("unload ")).count(),
                1,
                "consumed unload cannot be retried"
            );
        }
        if name == "quant_sync" {
            assert!(!trace.lines().any(|line| line.starts_with("free ")));
        }
        println!("FAMILY_TRANSPORT PASS {name} n={n}");
    }
    // Production public admission has no substitute asset. All unavailable modes
    // must preserve trace, output, charge and cache even for malformed shapes.
    let q8_enabled = std::env::var("LELEKA_FAMILY_Q8_ENABLED").as_deref() == Ok("1");
    let q4k_enabled = std::env::var("LELEKA_FAMILY_Q4K_ENABLED").as_deref() == Ok("1");
    let iq3_enabled = std::env::var("LELEKA_FAMILY_IQ3XXS_ENABLED").as_deref() == Ok("1");
    let iq3s_enabled = std::env::var("LELEKA_FAMILY_IQ3S_ENABLED").as_deref() == Ok("1");
    let iq2s_enabled = std::env::var("LELEKA_FAMILY_IQ2S_ENABLED").as_deref() == Ok("1");
    let iq4nl_enabled = std::env::var("LELEKA_FAMILY_IQ4NL_ENABLED").as_deref() == Ok("1");
    let iq4xs_enabled = std::env::var("LELEKA_FAMILY_IQ4XS_ENABLED").as_deref() == Ok("1");
    let q2_enabled = std::env::var("LELEKA_FAMILY_Q2_ENABLED").as_deref() == Ok("1");
    let driver = Driver::load().unwrap();
    let context = driver.device(0).unwrap().create_context(8192).unwrap();
    let mut w = context.allocate(4).unwrap();
    w.copy_from(&[3; 4]).unwrap();
    let x = context.allocate(4).unwrap();
    let mut y = context.allocate(4).unwrap();
    y.copy_from(&[99; 4]).unwrap();
    let trace = PathBuf::from(std::env::var("MOCK_CUDA_TRACE").unwrap());
    let before = fs::read(&trace).unwrap();
    let charged = context.allocated_bytes();
    for kind in KINDS {
        assert_eq!(
            context.project_q8_1(
                &w,
                &x,
                &mut y,
                ProjectionSpec {
                    kind,
                    rows: 0,
                    columns: usize::MAX
                }
            ),
            if (q8_enabled && kind == KINDS[0])
                || (q4k_enabled && kind == KINDS[1])
                || (iq3_enabled && kind == KINDS[2])
                || (iq3s_enabled && kind == KINDS[3])
                || (iq2s_enabled && kind == KINDS[4])
                || (iq4nl_enabled && (kind == KINDS[5] || kind == KINDS[6]))
                || (iq4xs_enabled && (kind == KINDS[7] || kind == KINDS[8]))
                || (q2_enabled && kind == KINDS[9])
            {
                Err(Error::InvalidProjectionShape)
            } else {
                Err(Error::UnsupportedProjection)
            }
        );
    }
    assert_eq!(fs::read(&trace).unwrap(), before);
    assert_eq!(context.allocated_bytes(), charged);
    let mut bytes = [0; 4];
    y.copy_to(&mut bytes).unwrap();
    assert_eq!(bytes, [99; 4]);
    let foreign = driver.device(0).unwrap().create_context(64).unwrap();
    let z = foreign.allocate(4).unwrap();
    assert_eq!(
        context.project_q8_1(
            &w,
            &z,
            &mut y,
            ProjectionSpec {
                kind: KINDS[0],
                rows: 1,
                columns: 32
            }
        ),
        Err(Error::ContextMismatch)
    );
    // Release the completed admission/refusal fixtures before allocating the
    // mixed-mode matrix below. The mock has a deliberately finite buffer table.
    drop(z);
    foreign.close().unwrap();
    drop(w);
    drop(x);
    drop(y);
    for mode in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] {
        if (mode == 0 && !q8_enabled)
            || (mode == 1 && !q4k_enabled)
            || (mode == 2 && !iq3_enabled)
            || (mode == 3 && !iq3s_enabled)
            || (mode == 4 && !iq2s_enabled)
            || ((mode == 5 || mode == 6) && !iq4nl_enabled)
            || ((mode == 7 || mode == 8) && !iq4xs_enabled)
            || (mode == 9 && !q2_enabled)
        {
            continue;
        }
        let current = std::env::current_exe().unwrap();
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
        for fault in [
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
        ] {
            public_cases.push((fault.to_string(), fault, "", 0));
        }
        for fault in [
            "quant_launch",
            "projection_launch",
            "quant_sync",
            "projection_sync",
            "quant_restore",
            "projection_restore",
            "projection_launch,projection_sync,projection_restore",
        ] {
            public_cases.push((fault.to_string(), "", fault, 0));
        }
        for (name, base, family, status) in public_cases {
            let stem = format!("public-mode{mode}-{}", name.replace([':', ','], "-"));
            let child_trace = root.join(format!("{stem}.trace"));
            let out = Command::new(&current)
                .args([
                    "--exact",
                    "family_public_q8_child",
                    "--ignored",
                    "--nocapture",
                ])
                .env("LELEKA_FAMILY_PUBLIC_MODE", mode.to_string())
                .env("LELEKA_FAMILY_PUBLIC_CASE", &name)
                .env("MOCK_CUDA_TRACE", &child_trace)
                .env("MOCK_CUDA_FAIL", base)
                .env("MOCK_CUDA_FAMILY_FAIL", family)
                .env("MOCK_FAMILY_STATUS", status.to_string())
                .output()
                .unwrap();
            fs::write(root.join(format!("{stem}.stdout")), &out.stdout).unwrap();
            fs::write(root.join(format!("{stem}.stderr")), &out.stderr).unwrap();
            assert!(
                out.status.success(),
                "{stem}: {} {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let trace = fs::read_to_string(child_trace).unwrap();
            assert!(!trace.contains("unsafe_"));
            println!("FAMILY_PUBLIC_CASE PASS mode={mode} {name}");
        }
    }
    if q8_enabled
        && q4k_enabled
        && iq3_enabled
        && iq3s_enabled
        && iq2s_enabled
        && iq4nl_enabled
        && iq4xs_enabled
        && q2_enabled
    {
        // One owner, one shared quantizer, distinct format slots (with the
        // IQ4_NL dense/routed entries sharing their single paired module).
        // Neither
        // format may inherit the other's cached function or launch geometry.
        let mut q8_weights = context.allocate(34).unwrap();
        q8_weights.copy_from(&[3; 34]).unwrap();
        let mut q4k_weights = context.allocate(144).unwrap();
        q4k_weights.copy_from(&[3; 144]).unwrap();
        let mut iq3_weights = context.allocate(98).unwrap();
        iq3_weights.copy_from(&[3; 98]).unwrap();
        let mut iq3s_weights = context.allocate(110).unwrap();
        iq3s_weights.copy_from(&[3; 110]).unwrap();
        let mut iq2s_weights = context.allocate(82).unwrap();
        iq2s_weights.copy_from(&[3; 82]).unwrap();
        let mut iq4nl_weights = context.allocate(18).unwrap();
        iq4nl_weights.copy_from(&[3; 18]).unwrap();
        let mut iq4xs_weights = context.allocate(136).unwrap();
        iq4xs_weights.copy_from(&[3; 136]).unwrap();
        let mut q2_weights = context.allocate(18).unwrap();
        q2_weights.copy_from(&[3; 18]).unwrap();
        let mut short_activation = context.allocate(128).unwrap();
        short_activation.copy_from(&[0; 128]).unwrap();
        let mut wide_activation = context.allocate(1024).unwrap();
        wide_activation.copy_from(&[0; 1024]).unwrap();
        let mut q2_activation = context.allocate(256).unwrap();
        q2_activation.copy_from(&[0; 256]).unwrap();
        let mut output = context.allocate(4).unwrap();
        let charged = context.allocated_bytes();
        for (weights, activation, mode, columns) in [
            (&q8_weights, &short_activation, 0, 32),
            (&q4k_weights, &wide_activation, 1, 256),
            (&iq3_weights, &wide_activation, 2, 256),
            (&iq3s_weights, &wide_activation, 3, 256),
            (&iq2s_weights, &wide_activation, 4, 256),
            (&iq4nl_weights, &short_activation, 5, 32),
            (&iq4nl_weights, &short_activation, 6, 32),
            (&iq4xs_weights, &wide_activation, 7, 256),
            (&iq4xs_weights, &wide_activation, 8, 256),
            (&q2_weights, &q2_activation, 9, 64),
            (&q8_weights, &short_activation, 0, 32),
        ] {
            context
                .project_q8_1(
                    weights,
                    activation,
                    &mut output,
                    ProjectionSpec {
                        kind: KINDS[mode],
                        rows: 1,
                        columns,
                    },
                )
                .unwrap_or_else(|error| panic!("mixed public mode {mode}: {error:?}"));
            assert_eq!(context.allocated_bytes(), charged);
            let mut bytes = [0; 4];
            output.copy_to(&mut bytes).unwrap();
            assert_eq!(bytes, 17f32.to_le_bytes());
        }
        let mixed = fs::read_to_string(&trace).unwrap();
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
            assert_eq!(
                mixed.lines().filter(|line| line.starts_with(label)).count(),
                1
            );
        }
        assert_eq!(
            mixed
                .lines()
                .filter(|line| line.starts_with("family_projection_complete "))
                .count(),
            2
        );
        assert_eq!(
            mixed
                .lines()
                .filter(|line| line.starts_with("family_q4k_projection_complete "))
                .count(),
            1
        );
        assert_eq!(
            mixed
                .lines()
                .filter(|line| line.starts_with("family_iq3xxs_projection_complete "))
                .count(),
            1
        );
        for label in [
            "family_iq3s_projection_complete ",
            "family_iq2s_projection_complete ",
        ] {
            assert_eq!(
                mixed.lines().filter(|line| line.starts_with(label)).count(),
                1
            );
        }
        assert_eq!(
            mixed
                .lines()
                .filter(|line| line.starts_with("family_iq4nl_projection_complete "))
                .count(),
            2
        );
        assert_eq!(
            mixed
                .lines()
                .filter(|line| line.starts_with("family_iq4xs_projection_complete "))
                .count(),
            2
        );
        assert_eq!(
            mixed
                .lines()
                .filter(|line| line.starts_with("family_q2_projection_complete "))
                .count(),
            1
        );
        println!(
            "FAMILY_MIXED_CACHE PASS q8-q4k-iq3xxs-iq3s-iq2s-iq4nl-iq4xs-q2-q8 shared_quantizer=true"
        );
        drop(output);
        drop(wide_activation);
        drop(q2_activation);
        drop(short_activation);
        drop(iq3_weights);
        drop(iq4nl_weights);
        drop(iq4xs_weights);
        drop(q2_weights);
        drop(iq2s_weights);
        drop(iq3s_weights);
        drop(q4k_weights);
        drop(q8_weights);
    }
    context.close().unwrap();
}

#[test]
#[ignore = "requires frozen integrated assets; CPU transport only"]
fn family_public_q8_child() {
    assert_eq!(
        std::env::var("LELEKA_CUDA_MOCK_HARNESS").as_deref(),
        Ok("1")
    );
    assert_eq!(
        std::env::var("LELEKA_FAMILY_Q8_ENABLED").as_deref(),
        Ok("1")
    );
    let case = std::env::var("LELEKA_FAMILY_PUBLIC_CASE").unwrap();
    let mode: usize = std::env::var("LELEKA_FAMILY_PUBLIC_MODE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    assert!(mode <= 9);
    if mode == 9 {
        assert_eq!(
            std::env::var("LELEKA_FAMILY_Q2_ENABLED").as_deref(),
            Ok("1")
        );
    }
    let columns = match mode {
        0 => 640,
        1 | 3 | 4 | 7 | 8 => 256,
        2 => 768,
        5 | 6 => 640,
        9 => 64,
        _ => unreachable!(),
    };
    let valid_weight_bytes = match mode {
        0 => 3400,
        1 => 720,
        2 => 1470,
        3 => 550,
        4 => 410,
        5 | 6 => 1800,
        7 | 8 => 680,
        9 => 90,
        _ => unreachable!(),
    };
    let scratch_bytes = columns / 32 * 36;
    let module_label = if mode == 0 {
        "module_family_q8 "
    } else if mode == 1 {
        "module_family_q4k "
    } else if mode == 3 {
        "module_family_iq3s "
    } else if mode == 4 {
        "module_family_iq2s "
    } else if mode == 5 || mode == 6 {
        "module_family_iq4nl "
    } else if mode == 7 || mode == 8 {
        "module_family_iq4xs "
    } else if mode == 9 {
        "module_family_q2 "
    } else {
        "module_family_iq3xxs "
    };
    let completion_label = if mode == 0 {
        "family_projection_complete "
    } else if mode == 1 {
        "family_q4k_projection_complete "
    } else if mode == 3 {
        "family_iq3s_projection_complete "
    } else if mode == 4 {
        "family_iq2s_projection_complete "
    } else if mode == 5 || mode == 6 {
        "family_iq4nl_projection_complete "
    } else if mode == 7 || mode == 8 {
        "family_iq4xs_projection_complete "
    } else if mode == 9 {
        "family_q2_projection_complete "
    } else {
        "family_iq3xxs_projection_complete "
    };
    let launch_label = if mode == 0 {
        "family_projection_launch "
    } else if mode == 1 {
        "family_q4k_projection_launch "
    } else if mode == 3 {
        "family_iq3s_projection_launch "
    } else if mode == 4 {
        "family_iq2s_projection_launch "
    } else if mode == 5 || mode == 6 {
        "family_iq4nl_projection_launch "
    } else if mode == 7 || mode == 8 {
        "family_iq4xs_projection_launch "
    } else if mode == 9 {
        "family_q2_projection_launch "
    } else {
        "family_iq3xxs_projection_launch "
    };
    let driver = Driver::load().unwrap();
    let context = driver
        .device(0)
        .unwrap()
        .create_context(if case == "budget" {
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
        } else {
            8192
        })
        .unwrap();
    let wbytes = if case == "size" {
        valid_weight_bytes - 2
    } else {
        valid_weight_bytes
    };
    let mut weights = context.allocate(wbytes).unwrap();
    weights.copy_from(&vec![3; wbytes]).unwrap();
    let mut activation = context.allocate(columns * 4).unwrap();
    activation.copy_from(&vec![0; columns * 4]).unwrap();
    let mut output = context.allocate(20).unwrap();
    output.copy_from(&[99; 20]).unwrap();
    let trace = PathBuf::from(std::env::var("MOCK_CUDA_TRACE").unwrap());
    let before_trace = fs::read(&trace).unwrap();
    let before = context.allocated_bytes();
    let result = context.project_q8_1(
        &weights,
        &activation,
        &mut output,
        ProjectionSpec {
            kind: KINDS[mode],
            rows: 5,
            columns: if case == "shape" {
                columns + 1
            } else {
                columns
            },
        },
    );
    let status = std::env::var("MOCK_FAMILY_STATUS")
        .unwrap_or_else(|_| "0".into())
        .parse::<u32>()
        .unwrap();
    let base = std::env::var("MOCK_CUDA_FAIL").unwrap_or_default();
    let family = std::env::var("MOCK_CUDA_FAMILY_FAIL").unwrap_or_default();
    let operation_failure = matches!(case.as_str(), "budget" | "size" | "shape")
        || status != 0
        || !family.is_empty()
        || (!base.is_empty() && !matches!(base.as_str(), "unload:1" | "unload:2" | "destroy:1"));
    assert_eq!(result.is_err(), operation_failure, "{case}: {result:?}");
    if matches!(case.as_str(), "budget" | "size" | "shape") {
        assert_eq!(
            result,
            Err(if case == "budget" {
                Error::BudgetExceeded
            } else {
                Error::InvalidProjectionShape
            })
        );
        assert_eq!(fs::read(&trace).unwrap(), before_trace);
        assert_eq!(context.allocated_bytes(), before);
    } else if status != 0 {
        assert_eq!(result, Err(Error::InvalidQ8Activation));
    }
    let rows = fs::read_to_string(&trace).unwrap();
    let poisoned =
        family.contains("sync") || family.contains("restore") || base == "lookup:2,unload:1";
    let expected_charge = if poisoned {
        before + scratch_bytes + 4
    } else if base == "free:1" {
        before + 4
    } else if base == "free:2" {
        before + scratch_bytes
    } else {
        before
    };
    assert_eq!(context.allocated_bytes(), expected_charge);
    if !poisoned {
        let mut y = [0; 20];
        output.copy_to(&mut y).unwrap();
        if !operation_failure {
            let expected: Vec<u8> = (0..5)
                .flat_map(|r| (17f32 + r as f32).to_le_bytes())
                .collect();
            assert_eq!(y.as_slice(), expected);
            context
                .project_q8_1(
                    &weights,
                    &activation,
                    &mut output,
                    ProjectionSpec {
                        kind: KINDS[mode],
                        rows: 5,
                        columns,
                    },
                )
                .unwrap();
            output.copy_to(&mut y).unwrap();
            assert_eq!(y.as_slice(), expected);
            let rows = fs::read_to_string(&trace).unwrap();
            assert_eq!(
                rows.lines()
                    .filter(|l| l.starts_with("module_family_quantizer "))
                    .count(),
                1
            );
            assert_eq!(
                rows.lines().filter(|l| l.starts_with(module_label)).count(),
                1
            );
        } else if matches!(base.as_str(), "free:1" | "free:2") {
            // Both scratch frees follow a successfully synchronized projection.
            // A cleanup error retains its budget but does not undo computed output.
            let expected: Vec<u8> = (0..5)
                .flat_map(|r| (17f32 + r as f32).to_le_bytes())
                .collect();
            assert_eq!(y.as_slice(), expected);
            assert_eq!(
                rows.lines()
                    .filter(|l| l.starts_with(completion_label))
                    .count(),
                1
            );
        } else if !family.contains("projection") {
            assert_eq!(y, [99; 20]);
            assert!(!rows.lines().any(|l| l.starts_with(launch_label)));
        }
        let mut x = vec![1; columns * 4];
        activation.copy_to(&mut x).unwrap();
        assert_eq!(x, vec![0; columns * 4]);
        let mut w = vec![0; wbytes];
        weights.copy_to(&mut w).unwrap();
        assert_eq!(w, vec![3; wbytes]);
    } else {
        let mut y = [99; 20];
        assert_eq!(output.copy_to(&mut y), Err(Error::ContextPoisoned));
        assert_eq!(y, [99; 20]);
    }
    if case == "recover" {
        context
            .project_q8_1(
                &weights,
                &activation,
                &mut output,
                ProjectionSpec {
                    kind: KINDS[mode],
                    rows: 5,
                    columns,
                },
            )
            .unwrap();
        let rows = fs::read_to_string(&trace).unwrap();
        assert_eq!(
            rows.lines()
                .filter(|l| l.starts_with("module_family_quantizer "))
                .count(),
            1
        );
        assert_eq!(
            rows.lines().filter(|l| l.starts_with(module_label)).count(),
            2
        );
        assert_eq!(rows.lines().filter(|l| l.starts_with("unload ")).count(), 1);
        assert_eq!(
            rows.lines()
                .filter(|l| l.starts_with(completion_label))
                .count(),
            1
        );
        assert_eq!(context.allocated_bytes(), before);
    }
    drop(weights);
    drop(activation);
    drop(output);
    let close = context.close();
    if matches!(base.as_str(), "unload:1" | "unload:2" | "destroy:1") {
        assert!(close.is_err());
    } else if !poisoned {
        close.unwrap();
    }
    let rows = fs::read_to_string(trace).unwrap();
    assert!(!rows.contains("unsafe_"));
    if base == "unload:1" {
        assert_eq!(rows.lines().filter(|l| l.starts_with("unload ")).count(), 1);
    }
    if base == "unload:2" {
        assert_eq!(rows.lines().filter(|l| l.starts_with("unload ")).count(), 2);
    }
    println!("FAMILY_PUBLIC PASS mode={mode} {case} transport_only=true");
}
