//! ONE tiny actual-file bank transport/admission proof, without model authority.
use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

struct Fixture {
    directory: std::path::PathBuf,
    path: std::path::PathBuf,
    bytes: Vec<u8>,
}
impl Fixture {
    fn new() -> Self {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir().join(format!("strata-resident-bank-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("tiny.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let name = b"public.resident.span";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name);
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(16u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        for word in [0x80000000u32, 0, 0x3f800000, 0xbf800000].into_iter().cycle().take(16) {
            bytes.extend(word.to_le_bytes());
        }
        assert!(bytes.len() <= 192);
        std::fs::write(&path, &bytes).unwrap();
        Self { directory, path, bytes }
    }
    fn open(&self) -> VerifiedGgufFile {
        let hex = Sha256::digest(&self.bytes).iter().map(|b| format!("{b:02x}")).collect::<String>();
        VerifiedGgufFile::open(&self.path, &format!("sha256:{hex}")).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}
fn initialized(n: usize) -> Box<[u8]> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(n).unwrap();
    bytes.resize(n, 0x5a);
    bytes.into_boxed_slice()
}
fn original(source: &mut VerifiedGgufFile, offset: u64, n: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    source.stream_tensor(0, offset, n as u64, |part| {
        out.extend_from_slice(part);
        Ok(())
    })?;
    Ok(out)
}

#[test]
fn original_stream_first_resident_bank_bytes_source_fences_and_memory_admission() {
    let fixture = Fixture::new();
    let mut source = fixture.open();
    let reference = original(&mut source, 0, 64).unwrap();
    let bank = check_budget_then_load(&mut source, &reference);
    let identity = source.resident_source_id;
    check_bank_spans(&mut source, &bank);
    check_invalid_bank_spans(&mut source, &bank);
    assert!(matches!(source.load_resident_tensor(1, 64), Err(ResidentLoadError::Source(_))));
    assert!(matches!(source.load_resident_tensor(0, 63), Err(ResidentLoadError::Budget)));
    assert_eq!(source.resident_source_id, identity);
    assert_eq!(&*bank.bytes, reference);
    check_foreign_bank(&fixture, &mut source, &bank, identity);
    check_replaced_path_and_length(&fixture, &mut source, &bank);
    assert_eq!(source.resident_source_id, identity);
    assert_eq!(&*bank.bytes, reference);
    drop(bank);
    drop(source);
    drop(fixture);
    check_read_failure_after_admission();
    check_memory_admission();
}

/// A bank over the budget is refused without an identity or a cursor move; within it, it is the original bytes.
fn check_budget_then_load(source: &mut VerifiedGgufFile, reference: &[u8]) -> ResidentTensor {
    let original_end = source.file.stream_position().unwrap();
    assert!(matches!(source.load_resident_tensor(0, 63), Err(ResidentLoadError::Budget)));
    assert_eq!(source.resident_source_id, None);
    assert_eq!(source.file.stream_position().unwrap(), original_end);
    let bank = source.load_resident_tensor(0, 64).unwrap();
    assert_eq!(&*bank.bytes, reference);
    assert_eq!(bank.len(), 64);
    assert_eq!(bank.charged_bytes(), 64);
    assert_eq!(source.file.stream_position().unwrap(), original_end);
    bank
}

fn check_bank_spans(source: &mut VerifiedGgufFile, bank: &ResidentTensor) {
    for (offset, n) in [(0, 64), (3, 17), (63, 1), (16, 32), (64, 0)] {
        let reference = original(source, offset, n).unwrap();
        source.file.seek(SeekFrom::Start(7)).unwrap();
        let output = initialized(n);
        let pointer = output.as_ptr();
        let actual = source.copy_resident_tensor(bank, offset, output).unwrap();
        assert_eq!(&*actual, reference);
        assert_eq!(actual.as_ptr(), pointer);
        assert_eq!(source.file.stream_position().unwrap(), 7); // Bank hit never seeks.
    }
}

fn check_invalid_bank_spans(source: &mut VerifiedGgufFile, bank: &ResidentTensor) {
    for (offset, n) in [(64, 1), (u64::MAX, 4)] {
        source.file.seek(SeekFrom::Start(11)).unwrap();
        let old = original(source, offset, n).unwrap_err();
        let new = source.copy_resident_tensor(bank, offset, initialized(n)).unwrap_err();
        assert_eq!(old.to_string(), new.to_string());
        assert_eq!(source.file.stream_position().unwrap(), 11);
    }
}

/// Same actual file, independently admitted FD: content equality is not source authority.
fn check_foreign_bank(fixture: &Fixture, source: &mut VerifiedGgufFile, bank: &ResidentTensor, identity: Option<u64>) {
    let mut foreign = fixture.open();
    let foreign_reference = original(&mut foreign, 0, 64).unwrap();
    let foreign_bank = foreign.load_resident_tensor(0, 64).unwrap();
    assert_eq!(&*foreign_bank.bytes, foreign_reference);
    assert_ne!(foreign.resident_source_id, identity);
    assert!(foreign.copy_resident_tensor(bank, 0, initialized(64)).is_err());
    assert!(source.copy_resident_tensor(&foreign_bank, 0, initialized(64)).is_err());
}

/// A replacement path occupant cannot change the already admitted real FD; a changed length refuses.
fn check_replaced_path_and_length(fixture: &Fixture, source: &mut VerifiedGgufFile, bank: &ResidentTensor) {
    let retained = fixture.directory.join("retained.gguf");
    std::fs::rename(&fixture.path, &retained).unwrap();
    std::fs::write(&fixture.path, b"different pathname occupant").unwrap();
    let old = original(source, 0, 64).unwrap();
    source.file.seek(SeekFrom::Start(9)).unwrap();
    assert_eq!(&*source.copy_resident_tensor(bank, 0, initialized(64)).unwrap(), old);
    assert_eq!(source.file.stream_position().unwrap(), 9);
    std::fs::OpenOptions::new().write(true).open(&retained).unwrap().set_len((fixture.bytes.len() - 1) as u64).unwrap();
    let old = original(source, 0, 64).unwrap_err();
    let new = source.copy_resident_tensor(bank, 0, initialized(64)).unwrap_err();
    assert_eq!(old.to_string(), new.to_string());
    assert!(matches!(source.load_resident_tensor(0, 64), Err(ResidentLoadError::Source(_))));
    assert_eq!(source.file.stream_position().unwrap(), 9);
}

/// Real read failure after zero-span admission, no published partial bank or ID.
/// Test-only access substitutes a valid write-only FD for the same actual file;
/// neither a source token nor ModelBinding is fabricated.
fn check_read_failure_after_admission() {
    let fixture = Fixture::new();
    let mut source = fixture.open();
    source.file = std::fs::OpenOptions::new().write(true).open(&fixture.path).unwrap();
    let old = original(&mut source, 0, 64).unwrap_err();
    match source.load_resident_tensor(0, 64) {
        Err(ResidentLoadError::Source(new)) => assert_eq!(
            old.downcast_ref::<std::io::Error>().unwrap().kind(),
            new.downcast_ref::<std::io::Error>().unwrap().kind()
        ),
        _ => panic!("actual read failure must refuse resident publication"),
    }
    assert_eq!(source.resident_source_id, None);
    source.file = File::open(&fixture.path).unwrap();
    let old = original(&mut source, 0, 64).unwrap();
    let bank = source.load_resident_tensor(0, 64).unwrap();
    assert_eq!(&*bank.bytes, old);
    assert!(source.resident_source_id.is_some());
}

/// Pure metadata, no /proc access or multi-GiB allocation. Independent exact
/// capacity + 8 GiB boundary; malformed/missing snapshots must fail closed.
fn check_memory_admission() {
    let admit = crate::qwen4exp::test_resident_source_memory_admission;
    assert!(admit("MemTotal: 134217728 kB\nMemAvailable: 8388609 kB\n", 1024).is_ok());
    assert!(admit("MemTotal: 134217728 kB\nMemAvailable: 8388608 kB\n", 1024).is_err());
    let cap = usize::try_from(52u64 * 1024 * 1024 * 1024).unwrap();
    assert!(admit("MemTotal: 134217728 kB\nMemAvailable: 62914560 kB\n", cap).is_ok());
    assert!(admit("MemTotal: 134217728 kB\nMemAvailable: 134217728 kB\n", cap + 1).is_err());
    for malformed in [
        "",
        "MemTotal: 1 kB\n",
        "MemAvailable: 1 kB\n",
        "MemTotal: 0 kB\nMemAvailable: 0 kB\n",
        "MemTotal: 1 kB\nMemAvailable: 2 kB\n",
        "MemTotal: 2 kB\nMemAvailable: 1 MB\n",
        "MemTotal: 2 kB\nMemAvailable: -1 kB\n",
        "MemTotal: 2 kB\nMemAvailable: x kB\n",
        "MemTotal: 2 kB\nMemAvailable: 1 kB extra\n",
        "MemTotal: 2 kB\nMemAvailable: 1 kB\nMemAvailable: 1 kB\n",
        "MemTotal: 2 kB\nMemTotal: 2 kB\nMemAvailable: 1 kB\n",
    ] {
        assert!(admit(malformed, 0).is_err());
    }
    let overflow = format!("MemTotal: {} kB\nMemAvailable: 1 kB\n", usize::MAX);
    assert!(admit(&overflow, 0).is_err());
    assert!(admit("MemTotal: 134217728 kB\nMemAvailable: 134217728 kB\n", usize::MAX).is_err());
}
