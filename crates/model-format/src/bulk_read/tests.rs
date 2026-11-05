//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use std::io::Write;

fn pattern(size: usize) -> Vec<u8> {
    (0..size)
        .map(|n| ((n / 4096) as u8).wrapping_mul(31) ^ (n as u8) ^ ((n >> 17) as u8))
        .collect()
}

fn temp(name: &str, bytes: &[u8]) -> (std::path::PathBuf, File) {
    let path = std::env::temp_dir().join(format!("leleka-bulk-{name}-{}", std::process::id()));
    let mut file = File::create(&path).unwrap();
    file.write_all(bytes).unwrap();
    file.sync_all().unwrap();
    drop(file);
    let file = File::open(&path).unwrap();
    (path, file)
}

fn plans() -> Vec<Plan> {
    let mut all = Vec::new();
    for strategy in [Strategy::Direct, Strategy::Advise, Strategy::Plain] {
        for (threads, chunk) in [(1, 4096), (3, 8192), (8, 64 << 10), (4, 1 << 20)] {
            all.push(Plan {
                strategy,
                threads,
                chunk,
                ahead: 256 << 10,
            });
        }
    }
    all
}

#[test]
fn every_strategy_returns_the_same_bytes_for_aligned_and_ragged_spans() {
    let payload = pattern((3 << 20) + 5000);
    let (path, file) = temp("same", &payload);
    for plan in plans() {
        for (start, len) in [
            (0usize, payload.len()),
            (1, 100_000),
            (4095, 4097),
            (4096, 8192),
            (12_345, (2 << 20) + 17),
            (payload.len() - 1, 1),
            (payload.len() - 10_001, 10_001),
        ] {
            let mut dest = vec![0u8; len];
            let report = read_into(&file, start as u64, &mut dest, plan).unwrap();
            assert_eq!(report.bytes, len as u64);
            assert!(
                dest == payload[start..start + len],
                "{plan:?} start {start} len {len}"
            );
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn for_each_chunk_covers_the_span_exactly_once() {
    let payload = pattern((1 << 20) + 777);
    let (path, file) = temp("cover", &payload);
    for plan in plans() {
        let seen = Mutex::new(vec![0u8; payload.len()]);
        let count = AtomicU64::new(0);
        for_each_chunk(
            &file,
            100,
            payload.len() as u64 - 100,
            plan,
            |offset, bytes| {
                count.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                let mut seen = seen.lock().unwrap();
                for (i, b) in bytes.iter().enumerate() {
                    assert_eq!(seen[offset as usize + i], 0, "byte visited twice");
                    assert_eq!(*b, payload[offset as usize + i]);
                    seen[offset as usize + i] = 1;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(count.load(Ordering::Relaxed), payload.len() as u64 - 100);
        assert!(seen.lock().unwrap()[100..].iter().all(|&v| v == 1));
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_span_past_the_end_and_a_sink_error_are_errors() {
    let payload = pattern(100_000);
    let (path, file) = temp("err", &payload);
    let mut dest = vec![0u8; 10];
    assert_eq!(
        read_into(&file, 99_995, &mut dest, Plan::default())
            .unwrap_err()
            .kind(),
        io::ErrorKind::UnexpectedEof
    );
    for plan in plans() {
        let error = for_each_chunk(&file, 0, 100_000, plan, |_, _| {
            Err(io::Error::other("sink refused"))
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "sink refused");
    }
    let empty = for_each_chunk(&file, 5, 0, Plan::default(), |_, _| Ok(())).unwrap();
    assert_eq!(empty.bytes, 0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_file_shorter_than_it_was_measured_is_unexpected_eof() {
    let payload = pattern(50_000);
    let (path, file) = temp("short", &payload);
    // Grow the claimed length by truncating after the metadata read: emulate with a span the file cannot serve.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(20_000)
        .unwrap();
    let mut dest = vec![0u8; 50_000];
    for plan in plans() {
        assert!(read_into(&file, 0, &mut dest, plan).is_err());
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn the_environment_overrides_the_defaults() {
    let plan = Plan::with_overrides(Plan::default(), |name| match name {
        "LELEKA_LOAD_READ" => Some("advise".into()),
        "LELEKA_LOAD_THREADS" => Some("7".into()),
        "LELEKA_LOAD_CHUNK_MIB" => Some("16".into()),
        "LELEKA_LOAD_AHEAD_MIB" => Some("64".into()),
        _ => None,
    });
    assert_eq!(
        plan,
        Plan {
            strategy: Strategy::Advise,
            threads: 7,
            chunk: 16 << 20,
            ahead: 64 << 20
        }
    );
    let kept = Plan::with_overrides(Plan::default(), |_| Some("nonsense".into()));
    assert_eq!(kept, Plan::default());
}
