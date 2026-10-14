//! Ignored original-first MMQ proof. References are produced and pinned by ROOT.
use super::*;
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

const SOURCE_SHA: &str = "a0134e0ac281d743089c54b09a3c221e645cc09a0a7a19041822230c3951ed7d";
const UPSTREAM: &str = "3cf03257f219afbe7334045ff7c6a06ac68c627d";
const CASE_FILES: [&str; 7] = [
    "weights.bin",
    "input.f32",
    "reference_q8.bin",
    "reference_streamk.f32",
    "reference_fixed_j64_streamk.f32",
    "reference_tiling.f32",
    "metadata.json",
];
const BUDGET: usize = 32 * 1024 * 1024;

fn digest(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for byte in qwen_ffi::sha256(bytes) {
        write!(&mut out, "{byte:02x}").unwrap();
    }
    out
}
fn hex(value: &str) {
    assert_eq!(value.len(), 64, "SHA256 length");
    assert!(
        value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
        "SHA256 encoding"
    );
}
fn read_regular(path: &Path, limit: usize) -> Vec<u8> {
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .expect("open pinned regular file");
    let before = file.metadata().unwrap();
    assert!(
        before.is_file() && before.len() <= limit as u64,
        "bounded regular fixture"
    );
    let mut bytes = Vec::new();
    file.by_ref()
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    let after = file.metadata().unwrap();
    assert_eq!(
        (before.dev(), before.ino(), before.len()),
        (after.dev(), after.ino(), after.len())
    );
    assert_eq!(bytes.len() as u64, before.len(), "fixture changed length");
    bytes
}
struct Pin {
    bytes: usize,
    sha: String,
}
struct Receipt {
    root: PathBuf,
    files: BTreeMap<String, Pin>,
}
impl Receipt {
    fn load(root: PathBuf, expected: &str) -> Self {
        hex(expected);
        assert!(root.is_absolute());
        assert_eq!(
            root.canonicalize().unwrap(),
            root,
            "canonical fixture directory"
        );
        let bytes = read_regular(&root.join("ROOT-REFERENCE.tsv"), 64 * 1024);
        assert_eq!(digest(&bytes), expected, "ROOT manifest pin");
        let text = std::str::from_utf8(&bytes).unwrap();
        let mut headers = BTreeMap::new();
        let mut files = BTreeMap::new();
        for line in text.lines() {
            let fields: Vec<_> = line.split('\t').collect();
            match fields.as_slice() {
                ["file", name, length, sha] => {
                    assert!(
                        Path::new(name)
                            .components()
                            .all(|c| matches!(c, Component::Normal(_)))
                    );
                    hex(sha);
                    let bytes: usize = length.parse().unwrap();
                    assert!(bytes > 0 && bytes <= 64 * 1024 * 1024);
                    assert!(
                        files
                            .insert(
                                (*name).to_owned(),
                                Pin {
                                    bytes,
                                    sha: (*sha).to_owned()
                                }
                            )
                            .is_none(),
                        "duplicate file"
                    );
                }
                [key, value] => {
                    assert!(headers.insert(*key, *value).is_none(), "duplicate header");
                }
                _ => panic!("closed ROOT manifest record"),
            }
        }
        assert_eq!(headers.len(), 6);
        for (key, value) in [
            ("schema", "stra169-mmq-reference-v1"),
            ("upstream", UPSTREAM),
            ("source_sha", SOURCE_SHA),
            ("nvcc", "12.8.93"),
            ("profile", "sm120-fastmath-adaptive-original-first"),
            ("cases", "12"),
        ] {
            assert_eq!(
                headers.get(key).copied(),
                Some(value),
                "ROOT provenance {key}"
            );
        }
        let mut allowed = vec![
            "COMPLETE.json".to_owned(),
            "original_mmq_oracle".to_owned(),
            "ORACLE-SOURCE-MANIFEST.json".to_owned(),
        ];
        for kind in [18, 22, 20, 42] {
            for tokens in [4, 16, 64] {
                for name in CASE_FILES {
                    allowed.push(format!("type{kind}-t{tokens}/{name}"));
                }
            }
        }
        allowed.sort();
        assert_eq!(
            files.keys().cloned().collect::<Vec<_>>(),
            allowed,
            "exact 87 pinned files"
        );
        let receipt = Self { root, files };
        for name in receipt.files.keys() {
            let _ = receipt.read(name);
        }
        assert_eq!(
            digest(&receipt.read("ORACLE-SOURCE-MANIFEST.json")),
            SOURCE_SHA
        );
        assert!(receipt.read("original_mmq_oracle").starts_with(b"\x7fELF"));
        let complete = String::from_utf8(receipt.read("COMPLETE.json")).unwrap();
        for (key, value) in [
            ("schema", "1"),
            ("cases", "12"),
            ("original_first", "true"),
            ("sm_major", "12"),
            ("sm_minor", "0"),
            ("host_admission_guards", "5"),
        ] {
            assert_eq!(field(&complete, key), value);
        }
        assert!(complete.contains("\"original_adaptive_streamk_primary\""));
        assert!(complete.contains("\"fixed_j64_streamk\""));
        receipt
    }
    fn read(&self, name: &str) -> Vec<u8> {
        let pin = self.files.get(name).expect("closed pinned fixture");
        let bytes = read_regular(&self.root.join(name), pin.bytes);
        assert_eq!(bytes.len(), pin.bytes);
        assert_eq!(digest(&bytes), pin.sha, "fixture SHA {name}");
        bytes
    }
}
fn field<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":");
    assert_eq!(json.matches(&needle).count(), 1, "unique metadata key");
    json.split_once(&needle)
        .unwrap()
        .1
        .trim_start()
        .split([',', '}'])
        .next()
        .unwrap()
        .trim()
}
fn integer(json: &str, key: &str) -> usize {
    field(json, key).parse().unwrap()
}
fn finite(bytes: &[u8]) {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    assert!(
        words.iter().all(|v| f32::from_le_bytes(*v).is_finite()),
        "full finite reference"
    );
}
fn compare(values: &[f32], reference: &[u8], label: &str) {
    let (words, tail) = reference.as_chunks::<4>();
    assert!(tail.is_empty());
    assert_eq!(values.len(), words.len());
    for (index, (actual, expected)) in values.iter().zip(words).enumerate() {
        assert!(actual.is_finite());
        assert_eq!(
            actual.to_bits(),
            u32::from_le_bytes(*expected),
            "{label} word {index}"
        );
    }
}
struct Case {
    tokens: u32,
    input: Vec<u8>,
    q8: Vec<u8>,
    adaptive: Vec<u8>,
    fixed: Vec<u8>,
    metadata: String,
}
fn cases(
    receipt: &Receipt,
    kind: u32,
    rows: usize,
    columns: usize,
    raw: usize,
    tail: usize,
) -> (Vec<u8>, Vec<Case>) {
    let weights = receipt.read(&format!("type{kind}-t4/weights.bin"));
    assert_eq!(weights.len(), raw);
    let mut cases = Vec::new();
    for tokens in [4_u32, 16, 64] {
        let prefix = format!("type{kind}-t{tokens}");
        let read = |name| receipt.read(&format!("{prefix}/{name}"));
        assert_eq!(read("weights.bin"), weights, "same matrix once per format");
        let input = read("input.f32");
        let q8 = read("reference_q8.bin");
        let adaptive = read("reference_streamk.f32");
        let fixed = read("reference_fixed_j64_streamk.f32");
        let metadata = String::from_utf8(read("metadata.json")).unwrap();
        let padded = columns.div_ceil(512) * 512;
        let selected_j = (tokens as usize).max(8);
        let shared = 40992 + (selected_j - 8) * 132 + usize::from(kind == 22) * 4096;
        for (key, expected) in [
            ("type", kind as usize),
            ("k", columns),
            ("m", rows),
            ("tokens", tokens as usize),
            ("weight_bytes", raw),
            ("weight_zero_tail", tail),
            ("q8_bytes", padded / 128 * tokens as usize * 144 + 9216),
            ("q8_payload_bytes", padded / 128 * tokens as usize * 144),
            ("q8_zero_tail", 9216),
            ("original_selected_j", selected_j),
            ("original_i", 128),
            ("original_nthreads", 256),
            ("shared", shared),
            ("fixed_j64_shared", 48384 + usize::from(kind == 22) * 4096),
        ] {
            assert_eq!(integer(&metadata, key), expected, "metadata {key}");
        }
        let sms = integer(&metadata, "nsm");
        assert!((1..=256).contains(&sms));
        let tiles = rows / 128;
        let grid = if 100 * tiles / (sms * tiles.div_ceil(sms)) >= 90 {
            tiles
        } else {
            sms
        };
        for key in ["original_streamk_grid", "fixed_j64_streamk_grid"] {
            assert_eq!(integer(&metadata, key), grid);
        }
        for key in ["original_streamk_fixup", "fixed_j64_streamk_fixup"] {
            assert_eq!(
                field(&metadata, key),
                if tiles.is_multiple_of(grid) {
                    "false"
                } else {
                    "true"
                }
            );
        }
        assert_eq!(integer(&metadata, "auxiliary_tiling_grid"), tiles);
        for key in [
            "original_first",
            "input_column_major",
            "inputs_weights_unchanged",
            "model_free",
        ] {
            assert_eq!(field(&metadata, key), "true");
        }
        assert_eq!(input.len(), columns * tokens as usize * 4);
        finite(&input);
        assert_eq!(adaptive.len(), rows * tokens as usize * 4);
        finite(&adaptive);
        assert_eq!(fixed.len(), adaptive.len());
        finite(&fixed);
        finite(&read("reference_tiling.f32"));
        assert_eq!(q8.len(), padded / 128 * tokens as usize * 144 + 9216);
        assert!(q8[q8.len() - 9216..].iter().all(|b| *b == 0));
        for block in q8[..q8.len() - 9216].as_chunks::<144>().0 {
            finite(&block[..16]);
        }
        cases.push(Case {
            tokens,
            input,
            q8,
            adaptive,
            fixed,
            metadata,
        });
    }
    (weights, cases)
}

#[test]
#[ignore = "ROOT-only original-first pinned reference; actual CUDA, never automatic suite"]
fn original_first_mmq_adaptive_and_distinct_fixed_profiles_exact() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_MMQ_NUMERIC").as_deref(),
        Ok("yes"),
        "explicit GPU opt-in"
    );
    let root = PathBuf::from(
        std::env::var_os("LELEKA_STRA169_MMQ_REFERENCE_DIR").expect("ROOT reference directory"),
    );
    let pin =
        std::env::var("LELEKA_STRA169_MMQ_REFERENCE_MANIFEST_SHA").expect("ROOT reference pin");
    let receipt = Receipt::load(root, &pin);
    let inputs: Vec<_> = [
        (18, MmqFormat::Iq3XxsGateUp, 640, 2560, 627200, 0),
        (22, MmqFormat::Iq2SGateUp, 640, 2560, 524800, 0),
        (20, MmqFormat::Iq4NlDown, 2560, 640, 921600, 216),
        (42, MmqFormat::Q2Down, 2560, 640, 460800, 108),
    ]
    .map(|(kind, format, rows, columns, raw, tail)| {
        (format, cases(&receipt, kind, rows, columns, raw, tail))
    })
    .into();
    let driver = Driver::load().unwrap();
    let context = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let experiment = context.mmq_experiment().unwrap();
    assert!(
        (1..=256).contains(&experiment.sms),
        "closed fixture SM budget"
    );
    let mut words = 0_usize;
    let mut packed_bytes = 0_usize;
    let mut launches = 0_usize;
    for (format, (raw, cases)) in inputs {
        let weights = experiment.weights(format, &raw).unwrap();
        let wb = weights.buffer.as_ref().unwrap();
        let mut before = vec![0; wb.bytes];
        wb.copy_to(&mut before).unwrap();
        assert_eq!(&before[..raw.len()], raw);
        assert!(before[raw.len()..].iter().all(|b| *b == 0));
        for case in cases {
            assert_eq!(integer(&case.metadata, "nsm"), experiment.sms as usize);
            let mut input = context.allocate(case.input.len()).unwrap();
            input.copy_from(&case.input).unwrap();
            let mut output = context.allocate(case.adaptive.len()).unwrap();
            for (profile, reference) in [
                (MmqProfile::OriginalAdaptive, &case.adaptive),
                (MmqProfile::OriginalStreamK, &case.fixed),
            ] {
                if profile == MmqProfile::OriginalStreamK && case.tokens == 64 {
                    continue;
                }
                output.copy_from(&vec![0xff; reference.len()]).unwrap();
                let charge = context.allocated_bytes();
                let (values, q8) = experiment
                    .project_observed(profile, &weights, &input, case.tokens, &mut output)
                    .unwrap();
                assert_eq!(&*q8, case.q8.as_slice(), "complete original D4Q8 bytes");
                compare(&values, reference, "MMQ exact original profile");
                let mut actual = vec![0; reference.len()];
                output.copy_to(&mut actual).unwrap();
                assert_eq!(&actual, reference);
                assert_eq!(
                    context.allocated_bytes(),
                    charge,
                    "all projection scratch freed"
                );
                let mut source_after = vec![0; case.input.len()];
                input.copy_to(&mut source_after).unwrap();
                assert_eq!(source_after, case.input);
                let mut weights_after = vec![0; before.len()];
                wb.copy_to(&mut weights_after).unwrap();
                assert_eq!(weights_after, before);
                packed_bytes += q8.len();
                words += values.len();
                launches += 1;
            }
            let mut actual = vec![0; case.input.len()];
            input.copy_to(&mut actual).unwrap();
            assert_eq!(actual, case.input);
            let mut after = vec![0; before.len()];
            wb.copy_to(&mut after).unwrap();
            assert_eq!(after, before);
            output.release().unwrap();
            input.release().unwrap();
        }
        weights.close().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
    }
    experiment.close().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    assert!(!context.is_poisoned());
    context.close().unwrap();
    assert_eq!((launches, words, packed_bytes), (20, 665600, 1022976));
    println!(
        "MMQ original-first exact: 12adaptive+8distinct-fixed profiles, {words}F32words/{packed_bytes}Q8bytes, allocated0"
    );
}
