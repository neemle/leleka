//! Independent literal full-M geometry proof. The device test is opt-in and
//! also requires a fresh original 13.0.88 oracle; preparation is not GPU proof.
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

const ROWS: usize = 248_320;
const COLUMNS: usize = 2_560;
const WEIGHT_BYTES: usize = 521_472_000;
const Q8_BYTES: usize = 2_880;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
const LOGIT_BYTES: usize = 993_280;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
const PTX_SHA: &str = "8c00d8c7fe1678fc8674d66d63022646600ec03931d06bbb69db7e015909cfa1";

fn evidence_root() -> PathBuf {
    let root = PathBuf::from(std::env::var_os("LELEKA_HEAD_EVIDENCE").expect("explicit private evidence path"));
    assert!(root.is_absolute());
    root
}

fn hash_file(path: &Path) -> String {
    let mut input = fs::File::open(path).unwrap();
    let mut digest = Sha256::new();
    let mut chunk = [0_u8; 65_536];
    loop {
        let count = input.read(&mut chunk).unwrap();
        if count == 0 {
            break;
        }
        digest.update(&chunk[..count]);
    }
    digest.finalize().iter().map(|v| format!("{v:02x}")).collect()
}

fn scale(row: usize) -> u8 {
    match row {
        0 => 2,
        124_160 => 3,
        248_319 => 4,
        _ => 1,
    }
}

fn expected_word(row: usize) -> u32 {
    match row {
        0 => 0x491e_c000,       // 650240 = 2560 * 127 * 2
        124_160 => 0x496e_2000, // 975360 = 2560 * 127 * 3
        248_319 => 0x499e_c000, // 1300480 = 2560 * 127 * 4
        _ => 0x489e_c000,       // 325120 = 2560 * 127
    }
}

fn packed_row(factor: u8) -> [u8; 2_100] {
    let mut row = [0; 2_100];
    for block in row.as_chunks_mut::<210>().0 {
        // Q6 unsigned code33 minus32 is signed1: low nibbles1, high2bits2.
        block[..128].fill(0x11);
        block[128..192].fill(0xaa);
        block[192..208].fill(factor);
        block[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes()); // half1
    }
    row
}

fn expected_q8() -> [u8; Q8_BYTES] {
    let mut q8 = [127; Q8_BYTES];
    for block in q8.as_chunks_mut::<36>().0 {
        block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // half d=1
        block[2..4].copy_from_slice(&0x6bf0_u16.to_le_bytes()); // half sum=4064
    }
    q8
}

fn expected_logits() -> Vec<u8> {
    (0..ROWS).flat_map(|row| expected_word(row).to_le_bytes()).collect()
}

#[test]
#[ignore = "CPU fixture preparation only; writes bounded synthetic 521MB private input, no GPU"]
fn prepare_independent_full_vocabulary_fixture() {
    let root = evidence_root();
    fs::create_dir_all(&root).unwrap();
    let input_path = root.join("full-vocabulary.input");
    let file = fs::OpenOptions::new().write(true).create_new(true).open(&input_path).unwrap();
    let mut input = std::io::BufWriter::with_capacity(1 << 20, file);
    for word in [0x3631_4b51, ROWS as u32, COLUMNS as u32] {
        input.write_all(&word.to_le_bytes()).unwrap();
    }
    let rows = [packed_row(1), packed_row(2), packed_row(3), packed_row(4)];
    for row in 0..ROWS {
        input.write_all(&rows[usize::from(scale(row) - 1)]).unwrap();
    }
    for _ in 0..COLUMNS {
        input.write_all(&0x42fe_0000_u32.to_le_bytes()).unwrap();
    } // F32 127
    input.flush().unwrap();
    drop(input);
    assert_eq!(fs::metadata(&input_path).unwrap().len(), (12 + WEIGHT_BYTES + COLUMNS * 4) as u64);
    fs::write(root.join("literal-q8.bin"), expected_q8()).unwrap();
    fs::write(root.join("literal-logits.bin"), expected_logits()).unwrap();
    let manifest = ["full-vocabulary.input", "literal-q8.bin", "literal-logits.bin"]
        .into_iter()
        .map(|name| format!("{}  {name}\n", hash_file(&root.join(name))))
        .collect::<String>();
    fs::write(root.join("literal-sha256.txt"), &manifest).unwrap();
    println!("FULL_VOCABULARY_CPU_PREP rows={ROWS} columns={COLUMNS} expected_argmax=248319\n{manifest}");
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod device {
    use super::*;
    use leleka_cuda_driver::{Context, DeviceBuffer, Driver, Q6KProjectionShape};
    use std::process::Command;

    pub(super) struct Oracle {
        pub(super) native: PathBuf,
        pub(super) ptx: PathBuf,
    }

    pub(super) struct Expected<'a> {
        pub(super) literal: &'a [u8],
        pub(super) native: &'a [u8],
    }

    struct Buffers<'c> {
        dw: DeviceBuffer<'c>,
        dx: DeviceBuffer<'c>,
        dy: DeviceBuffer<'c>,
    }

    pub(super) fn oracle_binaries() -> Oracle {
        let native = PathBuf::from(std::env::var_os("LELEKA_HEAD_NATIVE_ORACLE").unwrap());
        let ptx = PathBuf::from(std::env::var_os("LELEKA_Q6_TRUSTED_PTX").unwrap());
        assert!(native.is_absolute() && ptx.is_absolute());
        assert_eq!(hash_file(&ptx), PTX_SHA);
        assert_eq!(
            hash_file(&native),
            std::env::var("LELEKA_HEAD_NATIVE_SHA256").expect("independently retained build receipt")
        );
        Oracle { native, ptx }
    }

    pub(super) fn check_manifest(root: &Path) {
        let manifest = fs::read_to_string(root.join("literal-sha256.txt")).unwrap();
        for line in manifest.lines() {
            let (sha, name) = line.split_once("  ").unwrap();
            assert!(matches!(name, "full-vocabulary.input" | "literal-q8.bin" | "literal-logits.bin"));
            assert_eq!(hash_file(&root.join(name)), sha);
        }
    }

    fn header_bytes(magic: &[u32]) -> Vec<u8> {
        magic.iter().copied().flat_map(u32::to_le_bytes).collect::<Vec<_>>()
    }

    pub(super) fn read_input(input_path: &Path) -> (Vec<u8>, Vec<u8>) {
        let mut input = fs::File::open(input_path).unwrap();
        let mut header = [0; 12];
        input.read_exact(&mut header).unwrap();
        assert_eq!(header, header_bytes(&[0x3631_4b51_u32, ROWS as u32, COLUMNS as u32]).as_slice());
        let mut weights = vec![0; WEIGHT_BYTES];
        input.read_exact(&mut weights).unwrap();
        for (row, actual) in weights.as_chunks::<2100>().0.iter().enumerate() {
            assert_eq!(*actual, packed_row(scale(row)), "independent packed row {row}");
        }
        let activation = vec![0x42fe_0000_u32.to_le_bytes(); COLUMNS].into_iter().flatten().collect::<Vec<_>>();
        let mut actual_activation = vec![0; COLUMNS * 4];
        input.read_exact(&mut actual_activation).unwrap();
        assert_eq!(actual_activation, activation);
        assert_eq!(input.read(&mut [0]).unwrap(), 0);
        (weights, activation)
    }

    pub(super) fn run_native(root: &Path, input_path: &Path, oracle: &Oracle) -> Vec<u8> {
        // Finite full-M-only native harness preserves unchanged original kernel
        // and independently fresh original plus candidate quantizer scratch.
        let native_output = root.join("full-vocabulary.native");
        assert!(!native_output.exists());
        let process = Command::new("timeout")
            .args(["--signal=TERM", "--kill-after=5", "60"])
            .arg(&oracle.native)
            .arg(input_path)
            .arg(&native_output)
            .arg(&oracle.ptx)
            .output()
            .unwrap();
        fs::write(root.join("native.stdout"), &process.stdout).unwrap();
        fs::write(root.join("native.stderr"), &process.stderr).unwrap();
        assert!(process.status.success(), "{}", String::from_utf8_lossy(&process.stderr));
        let native_bytes = fs::read(&native_output).unwrap();
        assert_eq!(native_bytes.len(), 16 + 2 * Q8_BYTES + LOGIT_BYTES);
        native_bytes
    }

    pub(super) fn check_native_words(native_bytes: &[u8]) -> Vec<u8> {
        assert_eq!(&native_bytes[..16], header_bytes(&[0x3631_4f51_u32, ROWS as u32, COLUMNS as u32, 0]).as_slice());
        assert_eq!(&native_bytes[16..16 + Q8_BYTES], expected_q8());
        assert_eq!(&native_bytes[16 + Q8_BYTES..16 + 2 * Q8_BYTES], expected_q8());
        let literal = expected_logits();
        assert_eq!(&native_bytes[16 + 2 * Q8_BYTES..], literal);
        literal
    }

    fn upload<'c>(context: &'c Context<'_>, weights: Vec<u8>, activation: &[u8]) -> Buffers<'c> {
        let mut dw = context.allocate(WEIGHT_BYTES).unwrap();
        dw.copy_from(&weights).unwrap();
        drop(weights);
        let mut dx = context.allocate(COLUMNS * 4).unwrap();
        dx.copy_from(activation).unwrap();
        let mut dy = context.allocate(LOGIT_BYTES).unwrap();
        dy.copy_from(&vec![0xa5; LOGIT_BYTES]).unwrap();
        Buffers { dw, dx, dy }
    }

    /// Independent strict-greater scan; does not claim private production
    /// FiniteLogits/greedy publication or late nonfinite boundary execution.
    fn strict_greater_argmax(logits: &[u8]) -> usize {
        let (mut best_id, mut best_value) = (0, f32::NEG_INFINITY);
        for (id, bytes) in logits.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(*bytes);
            assert!(value.is_finite());
            if value > best_value {
                best_id = id;
                best_value = value;
            }
        }
        best_id
    }

    fn release_buffers(buffers: Buffers<'_>) {
        buffers.dy.release().unwrap();
        buffers.dx.release().unwrap();
        buffers.dw.release().unwrap();
    }

    pub(super) fn project_and_compare(root: &Path, weights: Vec<u8>, activation: &[u8], expected: &Expected<'_>) {
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(1 << 30).unwrap();
        let mut buffers = upload(&context, weights, activation);
        let resident = context.allocated_bytes();
        assert_eq!(resident, WEIGHT_BYTES + COLUMNS * 4 + LOGIT_BYTES);
        let shape = Q6KProjectionShape { rows: ROWS, columns: COLUMNS };
        context.q6_k_q8_1(&buffers.dw, &buffers.dx, &mut buffers.dy, shape).unwrap();
        assert_eq!(context.allocated_bytes(), resident, "quantizer scratch/status released");
        let mut logits = vec![0; LOGIT_BYTES];
        buffers.dy.copy_to(&mut logits).unwrap();
        assert_eq!(logits, expected.literal, "all 248320 exact independent F32 words");
        assert_eq!(logits, expected.native);
        assert_eq!(strict_greater_argmax(&logits), 248319);
        let mut unchanged_x = vec![0; COLUMNS * 4];
        buffers.dx.copy_to(&mut unchanged_x).unwrap();
        assert_eq!(unchanged_x, activation);
        fs::write(root.join("full-vocabulary.actual"), &logits).unwrap();
        release_buffers(buffers);
        assert_eq!(context.allocated_bytes(), 0);
        context.close().unwrap();
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[test]
#[ignore = "explicit serialized GPU slot and independently verified original CUDA13.0.88 full-M oracle required"]
fn installed_driver_full_vocabulary_matches_original_and_literal_words() {
    assert_eq!(std::env::var("LELEKA_CUDA_REAL_GPU").as_deref(), Ok("1"));
    let root = evidence_root();
    let oracle = device::oracle_binaries();
    device::check_manifest(&root);
    let input_path = root.join("full-vocabulary.input");
    let (weights, activation) = device::read_input(&input_path);
    let native_bytes = device::run_native(&root, &input_path, &oracle);
    let literal = device::check_native_words(&native_bytes);
    let expected = device::Expected { literal: &literal, native: &native_bytes[16 + 2 * Q8_BYTES..] };
    device::project_and_compare(&root, weights, &activation, &expected);
    println!(
        "FULL_VOCABULARY_DEVICE PASS rows={ROWS} columns={COLUMNS} logits={ROWS} exact_bits=true argmax=248319 \
         candidate_budget=522478404 native_budget=522484164 cleanup=0 scope=projection_geometry_only"
    );
}
