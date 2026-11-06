//! Tests of projection_family_mock by topic (moved out of the test file by STRA-338): common_protocol_matrix.

#[allow(unused_imports)]
use super::*;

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
