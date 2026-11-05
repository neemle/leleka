//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;
#[test]
fn new_fixed_asset_encoding_refuses_unicode_before_driver_call() {
    assert_eq!(
        validate_projection_ptx(include_bytes!("../q6_k_q8_1.ptx")),
        Ok(())
    );
    assert_eq!(
        validate_projection_ptx(include_bytes!("../q8_1_quantize.ptx")),
        Ok(())
    );
    assert_eq!(validate_projection_ptx(b"// plain ASCII\n\0"), Ok(()));
    assert_eq!(
        validate_projection_ptx("// \u{d7}\n\0".as_bytes()),
        Err(Error::InvalidDriverValue("fixed PTX encoding"))
    );
}
#[test]
fn q4_k_dense_selector_resolves_only_its_qualified_asset() {
    let kind = ProjectionKind::Dense(DenseFormat::Q4_K);
    let bytes = projection_ptx(kind).expect("fixed Q4_K asset is integrated");
    assert_eq!(
        bytes,
        concat!(include_str!("../q4_k_q8_1.ptx"), "\0").as_bytes()
    );
    assert_eq!(validate_projection_ptx(bytes), Ok(()));
    assert_eq!(projection_entry(kind).to_bytes(), b"leleka_q4_k_q8_1_dense");
}
#[test]
fn iq3_s_routed_selector_resolves_only_its_qualified_asset() {
    let kind = ProjectionKind::Routed(RoutedFormat::IQ3_S);
    let bytes = projection_ptx(kind).expect("fixed IQ3_S asset is integrated");
    assert_eq!(
        bytes,
        concat!(include_str!("../iq3_s_q8_1.ptx"), "\0").as_bytes()
    );
    assert_eq!(validate_projection_ptx(bytes), Ok(()));
    assert_eq!(
        projection_entry(kind).to_bytes(),
        b"leleka_iq3_s_q8_1_routed"
    );
}
#[test]
fn iq2_s_routed_selector_resolves_only_its_qualified_asset() {
    let kind = ProjectionKind::Routed(RoutedFormat::IQ2_S);
    let bytes = projection_ptx(kind).expect("fixed IQ2_S asset is integrated");
    assert_eq!(
        bytes,
        concat!(include_str!("../iq2_s_q8_1.ptx"), "\0").as_bytes()
    );
    assert_eq!(validate_projection_ptx(bytes), Ok(()));
    assert_eq!(
        projection_entry(kind).to_bytes(),
        b"leleka_iq2_s_q8_1_routed"
    );
}
#[test]
fn q2_0_routed_selector_resolves_only_its_qualified_asset() {
    let kind = ProjectionKind::Routed(RoutedFormat::Q2_0);
    let bytes = projection_ptx(kind).expect("fixed Q2_0 asset is integrated");
    assert_eq!(
        bytes,
        concat!(include_str!("../q2_0_q8_1.ptx"), "\0").as_bytes()
    );
    assert_eq!(validate_projection_ptx(bytes), Ok(()));
    assert_eq!(
        projection_entry(kind).to_bytes(),
        b"leleka_q2_0_q8_1_routed"
    );
}
#[test]
fn iq4_nl_dense_and_routed_select_distinct_entries_from_one_asset() {
    let dense = ProjectionKind::Dense(DenseFormat::IQ4_NL);
    let routed = ProjectionKind::Routed(RoutedFormat::IQ4_NL);
    let bytes = concat!(include_str!("../iq4_nl_q8_1.ptx"), "\0").as_bytes();
    assert_eq!(projection_ptx(dense), Some(bytes));
    assert_eq!(projection_ptx(routed), Some(bytes));
    assert_eq!(validate_projection_ptx(bytes), Ok(()));
    assert_eq!(
        projection_entry(dense).to_bytes(),
        b"leleka_iq4_nl_q8_1_dense"
    );
    assert_eq!(
        projection_entry(routed).to_bytes(),
        b"leleka_iq4_nl_q8_1_routed"
    );
}
#[test]
fn iq4_xs_dense_and_routed_select_distinct_entries_from_one_asset() {
    let dense = ProjectionKind::Dense(DenseFormat::IQ4_XS);
    let routed = ProjectionKind::Routed(RoutedFormat::IQ4_XS);
    let bytes = concat!(include_str!("../iq4_xs_q8_1.ptx"), "\0").as_bytes();
    assert_eq!(projection_ptx(dense), Some(bytes));
    assert_eq!(projection_ptx(routed), Some(bytes));
    assert_eq!(validate_projection_ptx(bytes), Ok(()));
    assert_eq!(
        projection_entry(dense).to_bytes(),
        b"leleka_iq4_xs_q8_1_dense"
    );
    assert_eq!(
        projection_entry(routed).to_bytes(),
        b"leleka_iq4_xs_q8_1_routed"
    );
}
#[test]
fn packed_alignment_extents_and_overlap() {
    assert_eq!(BufferHandle(2).validate_projection_extent(34, 2), Ok(()));
    assert_eq!(
        BufferHandle(2).validate_projection_extent(4, 4),
        Err(Error::InvalidProjectionShape)
    );
    assert_eq!(
        BufferHandle(u64::MAX - 1).validate_projection_extent(4, 2),
        Err(Error::InvalidProjectionShape)
    );
    assert!(BufferHandle(16).overlaps(8, BufferHandle(12), 8));
    assert!(!BufferHandle(16).overlaps(8, BufferHandle(8), 8));
}
#[test]
fn common_projection_raw_owner_keeps_exact_parameter_widths() {
    let args = ProjectionArguments::new(
        BufferHandle(11),
        BufferHandle(22),
        BufferHandle(33),
        129,
        u32::MAX,
    );
    let pointer = args.storage.as_ptr();
    let moved = vec![args].pop().unwrap();
    let churn: Vec<_> = (0..1024).map(|_| Box::new([7u64; 8])).collect();
    std::hint::black_box(churn);
    assert_eq!(moved.storage.as_ptr(), pointer);
    // SAFETY: live privately raw-owned fixed fields, read their exact widths.
    unsafe {
        for (i, v) in [11u64, 22, 33].into_iter().enumerate() {
            assert_eq!(*(*pointer).parameters[i].cast::<u64>(), v);
        }
        assert_eq!(*(*pointer).parameters[3].cast::<u32>(), 129);
        assert_eq!(*(*pointer).parameters[4].cast::<u32>(), u32::MAX);
    }
}
