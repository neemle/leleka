//! An inspected archive is a port source with the reads and refusals of its own reader.
//! Compiled as a child of the `kar` nested module, which can see the archive builder of the `kar` tests.
use super::super::tests::tiny_archive;
use super::*;
use crate::kar_levels::RangeSource;
use crate::weight_source::{BackingKind, Verification, WeightRange, WeightSource};
use std::fs::File;

/// In range, at the end, past the end, and an offset that overflows.
fn cases(end: u64) -> [(u64, usize); 6] {
    [
        (0, 64),
        (100, 1),
        (end - 8, 8),
        (end - 4, 8),
        (end, 1),
        (u64::MAX, 2),
    ]
}

#[test]
fn inspection_is_a_weight_source_with_the_reads_and_refusals_of_its_own_reader() {
    let bytes = tiny_archive();
    let path = std::env::temp_dir().join(format!("kar-port-{}.kar", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let inspection = KarInspection::inspect(File::open(&path).unwrap()).unwrap();
    let identity = inspection.identity();
    assert_eq!(identity.bytes, bytes.len() as u64);
    assert_eq!(identity.verification, Verification::Unverified);
    assert_eq!(identity.backing, BackingKind::File);
    let port = WeightRange(&inspection);
    for (offset, len) in cases(bytes.len() as u64) {
        let (mut own, mut through) = (vec![0u8; len], vec![0u8; len]);
        let a = RangeSource::read_exact_at(&inspection, offset, &mut own);
        let b = port.read_exact_at(offset, &mut through);
        assert_eq!(a.is_ok(), b.is_ok(), "{offset}+{len}");
        if a.is_ok() {
            assert_eq!(own, through);
            assert_eq!(own, bytes[offset as usize..offset as usize + len]);
        }
    }
    drop(inspection);
    std::fs::remove_file(path).unwrap();
}
