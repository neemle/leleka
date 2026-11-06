//! Tests of projection_family_mock by topic (moved out of the test file by STRA-338): family_public_q8_child.

#[allow(unused_imports)]
use super::*;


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
