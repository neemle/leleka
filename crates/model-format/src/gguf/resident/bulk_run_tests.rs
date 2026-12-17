//! Pins the run read on synthetic GGUF files: every byte of a run lands in the tensor that keeps it, identical to
//! the tensor-by-tensor read and to the file; a run stops where the index names another tensor or where the ceiling
//! is reached and the layout is finished by the next run; and the memory a run commits is its banks plus the
//! bounded read blocks, never a second copy of what the banks hold.

use super::{ResidentLoadError, VerifiedGgufFile};
use crate::bulk_read::Plan;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const MIB: usize = 1 << 20;
/// The GGUF data-section alignment the fixture tiles its tensors with.
const ALIGN: usize = 32;
/// What the peak may be over the banks and the read blocks, on top of the drift measured beside the read: thread
/// stacks, the reader's own bookkeeping, and the allocator's rounding.
const SLACK: usize = 16 * MIB;
/// How often and for how long the machine's available memory is watched.
const SAMPLE_MS: u64 = 5;
const AMBIENT_SAMPLES: usize = 200;

/// A synthetic GGUF: one kind-24 tensor per entry of `sizes`, tiled over the data section with the alignment
/// padding between them, each a byte pattern of its own.
struct Bank {
    path: std::path::PathBuf,
    bytes: Vec<u8>,
    tensors: Vec<Vec<u8>>,
    /// The data-section offset of each tensor, in index order.
    starts: Vec<u64>,
}

impl Bank {
    fn write(tag: &str, sizes: &[usize]) -> Bank {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("leleka-run-{tag}-{}-{nonce}.gguf", std::process::id()));
        let tensors: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(number, &size)| (0..size).map(|at| ((at % 251) as u8).wrapping_add((number * 7) as u8)).collect())
            .collect();
        let (mut bytes, offset_fields) = Self::header(sizes);
        Self::tile(&mut bytes, sizes, &offset_fields);
        for tensor in &tensors {
            bytes.extend_from_slice(tensor);
            bytes.resize(bytes.len().div_ceil(ALIGN) * ALIGN, 0);
        }
        let starts = (0..sizes.len()).map(|number| Self::offset_of(&bytes, &offset_fields, number)).collect();
        std::fs::write(&path, &bytes).unwrap();
        // The peak is measured against the machine, so the fixture's own pages must be clean cache and not
        // modified ones by the time the read starts: read the file back once, the way a real shard arrives.
        Self::warm(&path, bytes.len());
        Bank { path, bytes, tensors, starts }
    }

    /// The GGUF header for `sizes`: one record per tensor, each with a placeholder data-section offset whose
    /// position is returned so `tile` can write the aligned offset into it.
    fn header(sizes: &[usize]) -> (Vec<u8>, Vec<usize>) {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((sizes.len() as u64).to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let mut offset_fields = Vec::new();
        for (number, &size) in sizes.iter().enumerate() {
            let name = format!("bank.{number}");
            bytes.extend((name.len() as u64).to_le_bytes());
            bytes.extend(name.bytes());
            bytes.extend(1u32.to_le_bytes());
            bytes.extend((size as u64).to_le_bytes());
            bytes.extend(24u32.to_le_bytes());
            offset_fields.push(bytes.len());
            bytes.extend(0u64.to_le_bytes());
        }
        (bytes, offset_fields)
    }

    /// Streams the whole file through a small buffer, leaving its pages clean.
    fn warm(path: &std::path::Path, length: usize) {
        let mut file = std::fs::File::open(path).unwrap();
        let mut buffer = vec![0u8; MIB];
        let mut read = 0usize;
        while read < length {
            let got = file.read(&mut buffer).unwrap();
            assert_ne!(got, 0, "the fixture ended early");
            read += got;
        }
    }

    /// Writes each tensor's data-section offset, aligned like a real GGUF writer leaves them.
    fn tile(bytes: &mut Vec<u8>, sizes: &[usize], offset_fields: &[usize]) {
        let mut place = 0u64;
        for (at, &size) in sizes.iter().enumerate() {
            let field = offset_fields[at];
            bytes[field..field + 8].copy_from_slice(&place.to_le_bytes());
            place = (place + size as u64).div_ceil(ALIGN as u64) * ALIGN as u64;
        }
        let data_start = offset_fields.last().map(|&field| field + 8).unwrap_or(0).div_ceil(ALIGN) * ALIGN;
        bytes.resize(data_start, 0);
    }

    fn offset_of(bytes: &[u8], offset_fields: &[usize], number: usize) -> u64 {
        let field = offset_fields[number];
        u64::from_le_bytes(bytes[field..field + 8].try_into().unwrap())
    }

    fn open(&self) -> VerifiedGgufFile {
        let hex = Sha256::digest(&self.bytes).iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        VerifiedGgufFile::open(&self.path, &format!("sha256:{hex}")).unwrap()
    }

    /// The bytes of file the run over `numbers` covers, padding included.
    fn span(&self, numbers: &[usize]) -> u64 {
        let last = *numbers.last().unwrap();
        self.starts[last] + self.tensors[last].len() as u64 - self.starts[numbers[0]]
    }
}

impl Drop for Bank {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[test]
fn a_run_of_neighbours_is_byte_identical_to_the_tensor_by_tensor_read() {
    let bank = Bank::write("same", &[33 * MIB + 5, 33 * MIB + 3]);
    let mut bulk = bank.open();
    let mut one_by_one = bank.open();
    let mut from = 0usize;
    let loaded = bulk.load_resident_run(&[0, 1], &mut from, usize::MAX).unwrap();
    assert_eq!(from, 2, "one read covers both neighbours");
    for (number, tensor) in loaded.iter().enumerate() {
        let expected = &bank.tensors[number];
        assert_eq!(tensor.retained_bytes(), expected.as_slice(), "tensor {number} differs from the file");
        assert_eq!(tensor.charged_bytes(), expected.len(), "tensor {number} charges more than it holds");
        let single = one_by_one.load_resident_tensor(number, usize::MAX).unwrap();
        assert_eq!(tensor.retained_bytes(), single.retained_bytes(), "the two reads differ");
    }
}

#[test]
fn a_run_stops_where_the_index_names_another_tensor() {
    let bank = Bank::write("split", &[4 * MIB + 1, 2 * MIB + 1, 4 * MIB + 1]);
    let mut source = bank.open();
    let mut from = 0usize;
    let first = source.load_resident_run(&[0, 2], &mut from, usize::MAX).unwrap();
    assert_eq!(from, 1, "the tensor the index names between two banks is not swallowed");
    let second = source.load_resident_run(&[0, 2], &mut from, usize::MAX).unwrap();
    assert_eq!(from, 2);
    assert_eq!(first[0].retained_bytes(), bank.tensors[0]);
    assert_eq!(second[0].retained_bytes(), bank.tensors[2]);
}

#[test]
fn a_ceiling_smaller_than_the_bank_reads_the_largest_piece_that_fits() {
    let bank = Bank::write("ceiling", &[33 * MIB + 1, 33 * MIB + 1, 33 * MIB + 1]);
    let mut source = bank.open();
    let mut from = 0usize;
    let ceiling = 67 * MIB;
    let first = source.load_resident_run(&[0, 1, 2], &mut from, ceiling).unwrap();
    assert_eq!(first.len(), 2, "the largest piece that fits is read first");
    assert_eq!(from, 2);
    let second = source.load_resident_run(&[0, 1, 2], &mut from, ceiling).unwrap();
    assert_eq!(second.len(), 1, "the layout is finished by the next run");
    assert_eq!(from, 3);
    for (number, tensor) in first.iter().chain(second.iter()).enumerate() {
        assert_eq!(tensor.retained_bytes(), bank.tensors[number], "tensor {number} differs from the file");
    }
}

/// A ceiling that holds the tensors of a run but not the blocks the reader holds over them: the run is shortened
/// until the reader fits, and the layout is finished by the next run. The ceiling is computed from the plan, so
/// the test says nothing about the machine it runs on.
#[test]
fn a_ceiling_that_fits_the_tensors_but_not_the_read_blocks_shortens_the_run() {
    let sizes = [64 * MIB + 1, 64 * MIB + 1];
    let bank = Bank::write("blocks", &sizes);
    // One tensor plus the blocks the reader holds over it: both tensors fit under this, both plus their blocks do
    // not, so the run is shortened rather than refused.
    let ceiling = sizes[0] + Plan::from_env().transient_bytes(sizes[0] as u64);
    let mut source = bank.open();
    let mut from = 0usize;
    let first = source.load_resident_run(&[0, 1], &mut from, ceiling).unwrap();
    assert_eq!(first.len(), 1, "the read blocks are charged, so the run is shortened to what fits");
    assert_eq!(from, 1);
    let second = source.load_resident_run(&[0, 1], &mut from, ceiling).unwrap();
    assert_eq!(second.len(), 1, "the layout is finished by the next run");
    assert_eq!(from, 2);
    for (number, tensor) in first.iter().chain(second.iter()).enumerate() {
        assert_eq!(tensor.retained_bytes(), bank.tensors[number], "tensor {number} differs from the file");
    }
}

#[test]
fn a_ceiling_below_one_tensor_refuses_and_loads_nothing() {
    let bank = Bank::write("refuse", &[8 * MIB + 1]);
    let mut source = bank.open();
    let mut from = 0usize;
    assert!(matches!(source.load_resident_run(&[0], &mut from, 8 * MIB), Err(ResidentLoadError::Budget)));
    assert_eq!(from, 0, "a refused run loads nothing");
    let mut one_by_one = bank.open();
    assert!(matches!(one_by_one.load_resident_tensor(0, 8 * MIB), Err(ResidentLoadError::Budget)));
}

/// Physical memory the OS can still hand out: the same figure the bank admission reads.
#[cfg(target_os = "linux")]
fn available() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        let mut parts = line.split_ascii_whitespace();
        if parts.next() != Some("MemAvailable:") {
            continue;
        }
        let kilo = parts.next()?.parse::<usize>().ok()?;
        return kilo.checked_mul(1024);
    }
    None
}

#[cfg(windows)]
fn available() -> Option<usize> {
    leleka_libc_shim::physical_memory().map(|(_, free)| free as usize)
}

/// The machine's own drift over a quiet window as long as the read. The suite runs this test beside the others,
/// and their allocations are not attributable to the read, so the bound below doubles what the machine shows on
/// its own before the read rather than pretending the window is empty.
fn drift(before: usize) -> usize {
    let mut lowest = before;
    for _ in 0..AMBIENT_SAMPLES {
        std::thread::sleep(std::time::Duration::from_millis(SAMPLE_MS));
        lowest = lowest.min(available().unwrap_or(before));
    }
    before - lowest
}

/// The memory a run commits is its banks plus the read blocks the reader holds, never its banks a second time.
/// The peak is measured against the machine, not against what the loader says it allocated.
#[cfg(any(target_os = "linux", windows))]
#[ignore = "the peak is measured against the machine, so the other tests of this crate running beside it on a shared CI machine are counted as if this run committed them; run it alone: cargo test -p leleka-model-format --lib the_memory_a_run_commits_is_its_banks_plus_its_read_blocks -- --ignored --test-threads=1"]
#[test]
fn the_memory_a_run_commits_is_its_banks_plus_its_read_blocks() {
    let sizes = [32 * MIB + 1, 32 * MIB + 1, 32 * MIB + 1];
    let bank = Bank::write("peak", &sizes);
    let payload = sizes.iter().sum::<usize>();
    let before = available().expect("the machine reports its available memory");
    let quiet = drift(before);
    let running = AtomicBool::new(true);
    let lowest = AtomicUsize::new(usize::MAX);
    std::thread::scope(|scope| {
        let (running, lowest) = (&running, &lowest);
        scope.spawn(move || {
            while running.load(Ordering::Relaxed) {
                lowest.fetch_min(available().unwrap_or(usize::MAX), Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(SAMPLE_MS));
            }
        });
        let mut source = bank.open();
        let mut from = 0usize;
        let loaded = source.load_resident_run(&[0, 1, 2], &mut from, usize::MAX).unwrap();
        let held = loaded.iter().map(|tensor| tensor.charged_bytes()).sum::<usize>();
        running.store(false, Ordering::Relaxed);
        let committed = before - lowest.load(Ordering::Relaxed).min(before);
        assert_eq!(held, payload, "the banks keep exactly the payload");
        assert!(committed >= payload, "the banks are not committed: {committed} < {payload}");
        check_committed(committed, payload, bank.span(&[0, 1, 2]), quiet);
    });
}

/// The peak a run may reach: its banks, the blocks the reader holds, and twice the drift the machine shows on its
/// own. A second copy of the payload would exceed it by the payload itself.
fn check_committed(committed: usize, payload: usize, span: u64, quiet: usize) {
    let blocks = Plan::from_env().transient_bytes(span);
    let bound = payload + blocks + 2 * quiet + SLACK;
    eprintln!("PEAK committed={committed} payload={payload} blocks={blocks} drift={quiet} bound={bound}");
    assert!(committed <= bound, "peak {committed} is over the banks and the read blocks ({bound})");
}
