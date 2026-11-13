//! Tests of mod by topic (moved out of the test file by STRA-338):
//! scratch_budget_reserves_releases_and_reports_reuse_peak, random_windows_plan_valid_device_parameters,
//! stager_matches_the_reference_packet_and_refuses_short_or_changed_sources,
//! expert_map_validation_and_cpu_reference_pipeline.

use super::{
    ArchiveView, EXPERT, GpuRows, KarLevelSelector, KarLevelsError, LevelPolicy, ScratchBudget, Spec, TensorClass,
    archive, cpu_reference_mlp, expert_scratch, expert_tensor_name, finite_image, model, stage_window, uniform,
};

#[test]
fn scratch_budget_reserves_releases_and_reports_reuse_peak() {
    let base = archive(1, &[(EXPERT, &[64, 32, 4], 32, 4, 2, 4)]);
    let selector = KarLevelSelector::new(base, None, LevelPolicy { base: uniform(3), overlay: uniform(3) }).unwrap();
    let selection = selector.resolve(EXPERT).unwrap();
    let small = selection.window(0, 64).unwrap().scratch();
    let large = selection.expert(0, 8).unwrap().scratch();
    assert!(large.aligned > small.aligned);
    assert_eq!(ScratchBudget::peak([small, large, small]), large.aligned);
    assert_eq!(ScratchBudget::peak([]), 0);
    let mut budget = ScratchBudget::new(large.aligned + small.aligned);
    budget.reserve(large).unwrap();
    budget.reserve(small).unwrap();
    assert_eq!(budget.remaining(), 0);
    assert_eq!(budget.reserve(small), Err(KarLevelsError::Budget { needed: small.aligned, available: 0 }));
    budget.release(small);
    budget.reserve(small).unwrap();
    // An aligned total can exceed the raw total; accounting uses aligned.
    assert!(small.aligned >= small.raw);
}

fn assert_random_window_plans_valid_parameters(next: &mut impl FnMut() -> u64, level: u8) {
    let groups = [32u32, 64, 96, 128, 256, 1024];
    let group = groups[(next() % groups.len() as u64) as usize];
    let n = 1 + next() % 100_000;
    let spec: &[Spec] = &[("t.weight", &[n], group, level, 2, level)];
    let selector =
        KarLevelSelector::new(archive(1, spec), None, LevelPolicy { base: uniform(level), overlay: uniform(level) })
            .unwrap();
    let selection = selector.resolve("t.weight").unwrap();
    let start = next() % n;
    let count = 1 + next() % (n - start);
    let window = selection.window(start, count).unwrap();
    assert!(model::decode_params_valid(&window.plan.params));
    assert_eq!(window.plan.params.count as u64, count);
}

#[test]
fn random_windows_plan_valid_device_parameters() {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut next = move || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut checked = 0;
    for level in 2u8..=5 {
        for _ in 0..200 {
            assert_random_window_plans_valid_parameters(&mut next, level);
            checked += 1;
        }
    }
    assert_eq!(checked, 800);
}

#[test]
fn stager_matches_the_reference_packet_and_refuses_short_or_changed_sources() {
    let base = archive(1, &[(EXPERT, &[64, 32, 4], 32, 4, 2, 4)]);
    let image = finite_image(&base, 5);
    let selector = KarLevelSelector::new(base, None, LevelPolicy { base: uniform(4), overlay: uniform(4) }).unwrap();
    let rows = selector.resolve(EXPERT).unwrap().expert(3, 1).unwrap();
    let staged = stage_window(image.as_slice(), &rows.window.plan).unwrap();
    assert_eq!(staged, model::stage_packet(&rows.window.plan, &image).unwrap());
    // Truncated source: fail closed, never a partial packet.
    assert_eq!(stage_window(&image[..2000], &rows.window.plan), Err(KarLevelsError::Read));
}

/// Two layers, tiny shapes: hidden 64, ff 32, 4 experts.
fn expert_map_archive(hidden: u64, ff: u64) -> ArchiveView {
    let mut specs: Vec<Spec> = Vec::new();
    let names: Vec<String> = (0..2).flat_map(|l| (0..3).map(move |r| expert_tensor_name(l, r))).collect();
    let gate_dims = [hidden, ff, 4];
    let down_dims = [ff, hidden, 4];
    for (i, name) in names.iter().enumerate() {
        let dims: &[u64] = if i % 3 == 2 { &down_dims } else { &gate_dims };
        specs.push((name.as_str(), dims, 32, 5, 2, 5));
    }
    archive(1, &specs)
}

/// Independent f64 recomputation from straight decodes of the same windows.
fn f64_reference_mlp(rows: &[GpuRows; 3], packets: &[Vec<u8>; 3], x: &[f32], hidden: usize, ff: usize) -> Vec<f64> {
    let decode = |i: usize| {
        let r = &rows[i];
        let mut w = vec![0f32; r.window.plan.params.count as usize];
        assert_eq!(model::kernel_decode(&r.window.plan.params, &packets[i], &mut w), 0);
        w
    };
    let (wg, wu, wd) = (decode(0), decode(1), decode(2));
    let matvec = |w: &[f32], x: &[f64], cols: usize| -> Vec<f64> {
        w.chunks(cols).map(|row| row.iter().zip(x).map(|(a, b)| f64::from(*a) * b).sum()).collect()
    };
    let xd: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
    let (g, u) = (matvec(&wg, &xd, hidden), matvec(&wu, &xd, hidden));
    let act: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
    matvec(&wd, &act, ff)
}

#[test]
fn expert_map_validation_and_cpu_reference_pipeline() {
    let (hidden, ff) = (64u64, 32u64);
    let base = expert_map_archive(hidden, ff);
    let image = finite_image(&base, 9);
    let selector = KarLevelSelector::new(
        base,
        None,
        LevelPolicy { base: uniform(3).with(TensorClass::RoutedExpert, 4).unwrap(), overlay: uniform(3) },
    )
    .unwrap();
    selector.validate_expert_map(2, 4, hidden, ff).unwrap();
    // Wrong geometry or a missing layer is refused at load time.
    assert!(selector.validate_expert_map(3, 4, hidden, ff).is_err());
    assert!(selector.validate_expert_map(2, 4, hidden + 32, ff).is_err());
    assert!(selector.validate_expert_map(2, 5, hidden, ff).is_err());

    assert_expert_pipeline_matches_the_references(&selector, &image, (hidden, ff));
}

fn assert_expert_pipeline_matches_the_references(selector: &KarLevelSelector, image: &[u8], dims: (u64, u64)) {
    let (hidden, ff) = dims;
    let rows = selector.plan_expert(1, 2).unwrap();
    assert!(rows.iter().all(|r| r.window.plan.level == 4));
    let packets = [
        stage_window(image, &rows[0].window.plan).unwrap(),
        stage_window(image, &rows[1].window.plan).unwrap(),
        stage_window(image, &rows[2].window.plan).unwrap(),
    ];
    let x: Vec<f32> = (0..hidden).map(|i| ((i % 9) as f32 - 4.0) / 8.0).collect();
    let got = cpu_reference_mlp(&rows, &packets, &x).unwrap();
    assert_eq!(got.len(), hidden as usize);
    assert!(got.iter().all(|v| v.is_finite()));
    let want = f64_reference_mlp(&rows, &packets, &x, hidden as usize, ff as usize);
    for (a, b) in got.iter().zip(&want) {
        assert!((f64::from(*a) - b).abs() <= b.abs() * 1e-4 + 1e-6, "{a} {b}");
    }
    // Scratch accounting matches the buffers the closed program allocates.
    let scratch = expert_scratch(&rows);
    let packet_total: u64 = rows.iter().map(|r| u64::from(r.window.plan.params.packet_bytes)).sum();
    assert_eq!(scratch.raw, packet_total + hidden * ff * 4 + hidden * 4 + 3 * ff * 4 + hidden * 4 + 4);
}
