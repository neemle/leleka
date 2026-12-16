//! ONE actual-file transport proof. Fixture-only spans are not Qwen bank or
//! binding capabilities; deterministic available snapshots test admission.
use super::*;
use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};

struct Fixture {
    directory: std::path::PathBuf,
    path: std::path::PathBuf,
    bytes: Vec<u8>,
}
impl Fixture {
    fn new() -> Self {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir().join(format!("leleka-incremental-bank-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("public.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        for (name, elements, offset) in
            [(b"public.first".as_slice(), 16u64, 0u64), (b"public.second".as_slice(), 24, 64)]
        {
            bytes.extend((name.len() as u64).to_le_bytes());
            bytes.extend(name);
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(elements.to_le_bytes());
            bytes.extend(0u32.to_le_bytes()); // genuine F32 GGUF rows
            bytes.extend(offset.to_le_bytes());
        }
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for word in [0u32, 0x80000000, 0x3f800000, 0xbf800000].into_iter().cycle().take(40) {
            bytes.extend(word.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        Self { directory, path, bytes }
    }
    fn digest(&self) -> String {
        let hex: String = Sha256::digest(&self.bytes).iter().map(|byte| format!("{byte:02x}")).collect();
        format!("sha256:{hex}")
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

fn two_spans(index: &gguf::TensorIndex) -> ProvisionalExpertSource {
    let mut capture = ProvisionalExpertSource::test_incremental_cells(index);
    let tensor = &index.tensors[1];
    let descriptor = BankDescriptor {
        role: TensorRole::Layer { layer: 1, role: LayerRole::FfnGateExperts },
        tensor_number: 1,
        raw_kind: tensor.kind,
        experts: 1,
        absolute_start: index.summary.data_start + tensor.offset,
        file_size: index.summary.file_size,
        bytes: tensor.bytes as usize,
    };
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(descriptor.bytes).unwrap();
    let charged_bytes = bytes.capacity();
    capture.incremental.as_mut().unwrap().cells.push(IncrementalTensor {
        descriptor,
        bytes,
        charged_bytes,
        covered: 0,
    });
    capture
}

#[test]
fn original_zeroed_stream_first_incremental_spans_bytes_commitment_and_refusal() {
    let fixture = Fixture::new();
    let mut original = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    let expected = stream_expected(&mut original);
    let index_owner = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    let index = index_owner.index();
    check_chunk_widths(&fixture, index, &expected);
    let start = index.summary.data_start;
    let payload = &fixture.bytes[start as usize..];
    check_partial_observation(index, (start, payload), &expected, &mut original);
    let exact = check_exact_commitment(index, (start, payload), &expected);
    check_discarded_captures(index, (start, payload));
    check_crossing_snapshots(index, (start, payload), &expected, exact);
    check_source_capability(&fixture, index, (start, payload), &expected, &mut original);
    check_admission_limits();
}

/// ORIGINAL strict whole SHA/index + real FD stream FIRST, with the old
/// zeroed destination and copy ordering, before constructing the candidate.
fn stream_expected(original: &mut VerifiedGgufFile) -> Vec<Vec<u8>> {
    let extents: Vec<_> = original.index().tensors.iter().map(|tensor| tensor.bytes).collect();
    let mut expected = Vec::new();
    for (number, extent) in extents.into_iter().enumerate() {
        let mut zeroed = vec![0; extent as usize];
        let mut copied = 0;
        original
            .stream_tensor(number, 0, extent, |part| {
                zeroed[copied..copied + part.len()].copy_from_slice(part);
                copied += part.len();
                Ok(())
            })
            .unwrap();
        assert_eq!(copied, zeroed.len());
        expected.push(zeroed);
    }
    expected
}

/// Genuine indexed spans cross one another and stream chunks. The injected
/// snapshot is only a numeric fixture input, never a physical/model proof.
fn check_chunk_widths(fixture: &Fixture, index: &gguf::TensorIndex, expected: &[Vec<u8>]) {
    for width in [1usize, 7, 63, 64, 65, fixture.bytes.len() + 1] {
        let mut capture = two_spans(index);
        let pointers: Vec<_> =
            capture.incremental.as_ref().unwrap().cells.iter().map(|cell| cell.bytes.as_ptr()).collect();
        let capacities: Vec<_> =
            capture.incremental.as_ref().unwrap().cells.iter().map(|cell| cell.bytes.capacity()).collect();
        assert!(capture.incremental.as_ref().unwrap().cells.iter().all(|cell| cell.bytes.is_empty()));
        assert_eq!(capture.test_remaining_commitment().unwrap(), capacities.iter().sum::<usize>());
        capture.observe(0, &[]);
        for (number, part) in fixture.bytes.chunks(width).enumerate() {
            capture.observe((number * width) as u64, part);
        }
        for (number, cell) in capture.incremental.as_ref().unwrap().cells.iter().enumerate() {
            assert_eq!(cell.bytes, expected[number]);
            assert_eq!(cell.covered, cell.descriptor.bytes);
            assert_eq!(cell.bytes.capacity(), capacities[number]);
            assert_eq!(cell.bytes.as_ptr(), pointers[number]); // no growth/copy
        }
        assert_eq!(capture.test_remaining_commitment().unwrap(), capacities.iter().sum::<usize>() - 160);
    }
}

fn check_partial_observation(
    index: &gguf::TensorIndex,
    (start, payload): (u64, &[u8]),
    expected: &[Vec<u8>],
    original: &mut VerifiedGgufFile,
) {
    let mut partial = ProvisionalExpertSource::test_incremental_cells(index);
    partial.observe(start, &payload[..31]);
    assert_eq!(partial.incremental.as_ref().unwrap().cells[0].bytes, expected[0][..31]);
    assert!(partial.test_incremental_bytes().is_none());
    assert!(partial.test_incremental_mint(original).is_err()); // len==covered isn't full
}

/// Exact remaining capacity includes the other untouched span and any slack; returns the exact admitting snapshot.
fn check_exact_commitment(index: &gguf::TensorIndex, (start, payload): (u64, &[u8]), expected: &[Vec<u8>]) -> usize {
    let mut admitted = two_spans(index);
    let untouched = admitted.test_remaining_commitment().unwrap();
    let headroom = usize::try_from(FUTURE_HEADROOM).unwrap();
    let exact = untouched + FUTURE_OWNERS + headroom;
    let before: Vec<_> = admitted.incremental.as_ref().unwrap().cells.iter().map(|cell| cell.bytes.as_ptr()).collect();
    let error = admitted.test_observe_inner(start, &payload[..31], || Ok(exact - 1));
    assert!(matches!(error, Err(ResidentExpertSourceError::MemoryAdmission)));
    assert!(admitted.incremental.as_ref().unwrap().cells.iter().all(|cell| cell.bytes.is_empty()));
    assert_eq!(admitted.test_remaining_commitment().unwrap(), untouched);
    admitted.test_observe_inner(start, &payload[..31], || Ok(exact)).unwrap();
    assert_eq!(admitted.test_remaining_commitment().unwrap(), untouched - 31);
    let saved = admitted.incremental.as_ref().unwrap().cells[0].bytes.clone();
    let late = admitted.test_observe_inner(start + 31, &payload[31..64], || Ok(exact - 31 - 1));
    assert!(matches!(late, Err(ResidentExpertSourceError::MemoryAdmission)));
    assert_eq!(admitted.incremental.as_ref().unwrap().cells[0].bytes, saved); // refusal before new touch
    admitted.test_observe_inner(start + 31, &payload[31..64], || Ok(exact - 31)).unwrap();
    assert_eq!(admitted.incremental.as_ref().unwrap().cells[0].bytes, expected[0]);
    assert_eq!(admitted.incremental.as_ref().unwrap().cells[0].bytes.as_ptr(), before[0]);
    assert_eq!(admitted.incremental.as_ref().unwrap().cells[1].bytes.as_ptr(), before[1]);
    check_second_span(&mut admitted, (start, payload), expected, exact);
    exact
}

/// The second span takes exactly one memory snapshot for the rest of the payload.
fn check_second_span(
    admitted: &mut ProvisionalExpertSource,
    (start, payload): (u64, &[u8]),
    expected: &[Vec<u8>],
    exact: usize,
) {
    let mut checks = 0;
    admitted
        .test_observe_inner(start + 64, &payload[64..], || {
            checks += 1;
            Ok(exact - 64)
        })
        .unwrap();
    assert_eq!(checks, 1);
    assert_eq!(admitted.incremental.as_ref().unwrap().cells[1].bytes, expected[1]);
}

/// Gaps, repeats and failed snapshots discard the capture.
fn check_discarded_captures(index: &gguf::TensorIndex, (start, payload): (u64, &[u8])) {
    for (position, selected) in [(start + 1, &payload[1..5]), (u64::MAX, &payload[..2])] {
        let mut refused = two_spans(index);
        refused.observe(position, selected);
        assert!(refused.test_discarded());
    }
    let mut repeated = two_spans(index);
    repeated.observe(start, &payload[..4]);
    repeated.observe(start, &payload[..4]);
    assert!(repeated.test_discarded());
    let mut failed_snapshot = two_spans(index);
    let failure =
        failed_snapshot.test_observe_inner(start, payload, || Err(ResidentExpertSourceError::MemoryAdmission));
    assert!(matches!(failure, Err(ResidentExpertSourceError::MemoryAdmission)));
    assert!(failed_snapshot.incremental.as_ref().unwrap().cells.iter().all(|cell| cell.bytes.is_empty()));
    failed_snapshot.fail(ResidentExpertSourceError::MemoryAdmission);
    assert!(failed_snapshot.test_discarded());
}

/// A snapshot that fails after the first span leaves that span written and the second untouched.
fn check_crossing_snapshots(
    index: &gguf::TensorIndex,
    (start, payload): (u64, &[u8]),
    expected: &[Vec<u8>],
    exact: usize,
) {
    let mut crossing = two_spans(index);
    let mut snapshots = 0;
    let later_error = crossing.test_observe_inner(start, payload, || {
        snapshots += 1;
        if snapshots == 1 { Ok(exact) } else { Err(ResidentExpertSourceError::MemoryAdmission) }
    });
    assert!(matches!(later_error, Err(ResidentExpertSourceError::MemoryAdmission)));
    assert_eq!(snapshots, 2);
    assert_eq!(crossing.incremental.as_ref().unwrap().cells[0].bytes, expected[0]);
    assert!(crossing.incremental.as_ref().unwrap().cells[1].bytes.is_empty());
    crossing.fail(ResidentExpertSourceError::MemoryAdmission);
    assert!(crossing.test_discarded()); // actual wrapper drops partial owners
}

/// Full actual source capability after complete transport only. Path aliases
/// cannot replace the owned source; genuine foreign and size change refuse.
fn check_source_capability(
    fixture: &Fixture,
    index: &gguf::TensorIndex,
    (start, payload): (u64, &[u8]),
    expected: &[Vec<u8>],
    original: &mut VerifiedGgufFile,
) {
    let mut full = ProvisionalExpertSource::test_incremental_cells(index);
    full.observe(start, &payload[..64]);
    let resident = full.test_incremental_mint(original).unwrap();
    assert_eq!(&*original.copy_resident_tensor(&resident, 0, vec![0; 64].into_boxed_slice()).unwrap(), &expected[0]);
    let foreign = VerifiedGgufFile::open(&fixture.path, &fixture.digest()).unwrap();
    assert!(foreign.copy_resident_tensor(&resident, 0, vec![0; 64].into_boxed_slice()).is_err());
    let wrong = format!("sha256:{}", "0".repeat(64));
    let old_error = VerifiedGgufFile::open(&fixture.path, &wrong).unwrap_err().to_string();
    let capture_error = match gguf::open_incremental_expert_capture(&fixture.path, &wrong, None) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("wrong whole SHA must refuse"),
    };
    assert_eq!(old_error, capture_error); // deferred capture cannot outrank SHA
    std::fs::OpenOptions::new().write(true).open(&fixture.path).unwrap().set_len(1).unwrap();
    assert!(original.copy_resident_tensor(&resident, 0, vec![0; 64].into_boxed_slice()).is_err());
}

fn check_admission_limits() {
    let headroom = usize::try_from(FUTURE_HEADROOM).unwrap();
    let cap = usize::try_from(SOURCE_CAP).unwrap();
    assert!(capture_admit(cap, FUTURE_OWNERS, cap + FUTURE_OWNERS + headroom).is_ok());
    assert!(capture_admit(cap + 1, 0, usize::MAX).is_err());
    assert!(capture_admit(cap, usize::MAX, usize::MAX).is_err());
}
