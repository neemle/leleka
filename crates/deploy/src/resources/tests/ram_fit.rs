//! How the archive form is charged to the RAM footprint and what a small or low-RAM host falls back to.

use super::{
    ARCHIVE_BYTES, BTreeMap, ENGINE_FIXED_RESIDENT_BYTES, ExpertSource, GIB, KarSource, Preset, Profile,
    SPARSE_MEMFD_BYTES_ESTIMATE, apply, compute, gpu, host, server, server_plan, with_resident_archive,
    with_resident_bytes,
};

#[test]
fn a_sparse_memfd_fits_a_host_the_full_copy_does_not_and_a_resident_one_is_credited_by_its_own_size()
 {
    // 80 GiB available at start: the full pinned form (55.3 GB memfd + the engine's 54 GiB) does not fit next to the 4
    // GiB target and the 2 GiB reserve and is sent to the mapped form; with a 16 GB memfd it does
    let facts = host(32, 121, 80);
    let gpu = gpu(32607, 32100);
    let full = compute(&facts, Some(&gpu), &server(), Preset::Dedicated);
    assert!(full.mapped_resident_gib.is_some(), "{:?}", full.warnings);
    let mut sparse = server();
    sparse.memfd_extents = crate::profile::MemfdExtents::PleOnly;
    let plan = compute(&facts, Some(&gpu), &sparse, Preset::Dedicated);
    assert_eq!(plan.mapped_resident_gib, None, "{:?}", plan.warnings);
    assert_eq!(
        plan.ram_expected_free_after_bytes,
        Some(80 * GIB - (SPARSE_MEMFD_BYTES_ESTIMATE + ENGINE_FIXED_RESIDENT_BYTES)),
        "the footprint is the sparse memfd plus the engine's own memory"
    );
    check_resident_memfd_is_credited_by_its_own_size(&sparse);
    check_fallback_drops_the_sparse_switch(&sparse, &gpu);
}

fn check_resident_memfd_is_credited_by_its_own_size(sparse: &Profile) {
    // a resident sparse memfd is credited with its own size, not the archive's
    let resident = host(32, 121, 66);
    let credited = with_resident_bytes(&resident, sparse.memfd_bytes());
    assert_eq!(
        credited.memory.available,
        66 * GIB + SPARSE_MEMFD_BYTES_ESTIMATE
    );
    assert_eq!(
        with_resident_archive(&resident).memory.available,
        66 * GIB + ARCHIVE_BYTES
    );
}

fn check_fallback_drops_the_sparse_switch(sparse: &Profile, gpu: &crate::facts::Gpu) {
    // a plan that falls back to the mapped form is a different machine: the sparse switch is dropped with the memfd
    let tiny = host(32, 121, 2);
    let mut profile = sparse.clone();
    let fallback = compute(&tiny, Some(gpu), &profile, Preset::Dedicated);
    assert!(fallback.mapped_resident_gib.is_some());
    apply(&fallback, &mut profile, &mut BTreeMap::new(), false);
    assert_eq!(
        (profile.kar_source, profile.memfd_extents),
        (KarSource::File, crate::profile::MemfdExtents::Full)
    );
    profile.validate().unwrap();
}

#[test]
fn a_resident_sealed_archive_is_not_charged_to_the_footprint_twice() {
    // the server with the 51.5 GiB memfd already resident: 121 GiB total, 66 GiB available (what the supervisor sees
    // before the engine starts)
    let resident = host(32, 121, 66);
    let charged_twice = server_plan(&resident, Preset::Dedicated);
    assert!(
        charged_twice.mapped_resident_gib.is_some(),
        "without the correction the pinned form looks impossible"
    );
    let corrected = server_plan(&with_resident_archive(&resident), Preset::Dedicated);
    assert_eq!(
        corrected.mapped_resident_gib, None,
        "the archive is already paid for: the engine's 54 GiB fit next to the 4 GiB target and the 2 GiB reserve"
    );
    assert!(corrected.ram_expected_free_after_bytes.is_some());
    check_a_host_lacking_the_engine_memory_is_mapped();
    check_the_resident_credit_saturates();
}

fn check_a_host_lacking_the_engine_memory_is_mapped() {
    // a host that really lacks the engine's own memory is still sent to the mapped form
    let tiny = host(32, 121, 2);
    assert!(
        server_plan(&with_resident_archive(&tiny), Preset::Dedicated)
            .mapped_resident_gib
            .is_some()
    );
}

fn check_the_resident_credit_saturates() {
    // saturating, not wrapping
    assert!(
        with_resident_archive(&host(1, 1, u64::MAX / GIB))
            .memory
            .available
            >= u64::MAX / 2
    );
}

#[test]
fn the_file_form_of_the_server_profile_is_charged_the_engine_only_not_the_archive() {
    let file = Profile::builtin("rtx5090-32g-file").unwrap();
    assert_eq!(
        (file.kar_source, file.expert_source),
        (KarSource::File, ExpertSource::Resident)
    );
    // 121 GiB host with 100 GiB available and no holder: the 54 GiB of the engine fit; the 55 GB archive is page cache,
    // not a charge
    let plan = compute(
        &host(32, 121, 100),
        Some(&gpu(32607, 32100)),
        &file,
        Preset::Dedicated,
    );
    assert_eq!(plan.mapped_resident_gib, None);
    assert_eq!(plan.ram_expected_free_after_bytes, Some(46 * GIB));
    // the same host is already too small for the memfd profile once it has to create the archive copy
    assert!(
        server_plan(&host(32, 121, 100), Preset::Dedicated)
            .mapped_resident_gib
            .is_some()
    );
    check_a_host_that_cannot_hold_the_bank_is_mapped(&file);
}

fn check_a_host_that_cannot_hold_the_bank_is_mapped(file: &Profile) {
    // a host that cannot hold the bank is sent to the mapped form, and the warning does not claim the archive moves
    let small = host(32, 64, 50);
    let plan = compute(&small, Some(&gpu(32607, 32100)), file, Preset::Dedicated);
    assert!(plan.mapped_resident_gib.is_some());
    assert!(
        plan.warnings[0].contains("the experts are served from disk")
            && !plan.warnings[0].contains("the archive and"),
        "{:?}",
        plan.warnings
    );
    let mut applied = file.clone();
    apply(&plan, &mut applied, &mut BTreeMap::new(), false);
    assert_eq!(
        (applied.kar_source, applied.expert_source),
        (KarSource::File, ExpertSource::Mapped)
    );
    applied.validate().unwrap();
}

#[test]
fn not_enough_ram_for_the_pinned_form_switches_to_mapped_files_instead_of_failing() {
    // 121 GiB host with 70 GiB available: archive and resident experts (105.5 GiB) do not fit at all
    let plan = compute(
        &host(32, 121, 70),
        Some(&gpu(32607, 32100)),
        &server(),
        Preset::Workstation,
    );
    assert_eq!(
        plan.mapped_resident_gib,
        Some(44),
        "70 - 16 target - 2 reserve - 8 overhead"
    );
    assert_eq!(plan.warnings.len(), 1, "{:?}", plan.warnings);
    assert!(plan.render(&host(32, 121, 70)).contains("served from disk"));
    let mut profile = server();
    let mut env = BTreeMap::new();
    apply(&plan, &mut profile, &mut env, false);
    assert_eq!(profile.kar_source, KarSource::File);
    assert_eq!(profile.expert_source, ExpertSource::Mapped);
    assert_eq!(profile.memory.resident_budget_gib, Some(44));
    assert_eq!(profile.memory.lock.as_deref(), Some("off"));
    assert!(profile.min_ram_available_bytes <= 10 * GIB && profile.min_ram_total_bytes <= 16 * GIB);
    profile.validate().unwrap();
}

#[test]
fn the_low_ram_fallback_keeps_a_profile_without_an_archive_without_one() {
    let plan = compute(
        &host(32, 121, 70),
        Some(&gpu(32607, 32100)),
        &Profile::builtin("rtx5090-32g-gguf-ple").unwrap(),
        Preset::Workstation,
    );
    assert!(plan.mapped_resident_gib.is_some(), "{plan:?}");
    let mut profile = Profile::builtin("rtx5090-32g-gguf-ple").unwrap();
    apply(&plan, &mut profile, &mut BTreeMap::new(), false);
    assert_eq!(profile.kar_source, KarSource::None);
    assert_eq!(profile.expert_source, ExpertSource::Mapped);
    profile.validate().unwrap();
}

#[test]
fn a_small_host_gets_zero_resident_experts_and_dedicated_switches_too() {
    let plan = compute(
        &host(16, 24, 12),
        Some(&gpu(16384, 15500)),
        &server(),
        Preset::Dedicated,
    );
    assert_eq!(
        plan.mapped_resident_gib,
        Some(0),
        "12 GiB available is below the 4 GiB target plus 8 GiB overhead"
    );
    let ample = compute(
        &host(64, 256, 240),
        Some(&gpu(32607, 32100)),
        &server(),
        Preset::Workstation,
    );
    assert_eq!(ample.mapped_resident_gib, None);
    assert!(ample.warnings.is_empty(), "{:?}", ample.warnings);
}
