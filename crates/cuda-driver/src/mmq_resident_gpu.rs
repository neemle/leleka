//! New resident/dual-owner transport proof, reusing genuine original-first pins.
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

const ROOT_REFERENCE_SHA: &str = "752d9c2c2c77df57455384dedbfb191b524c6c1c5155d7cacf354fa51297e404";
fn upload<'a>(c: &'a Context<'a>, data: &[u8]) -> DeviceBuffer<'a> {
    let mut b = c.allocate(data.len()).unwrap();
    b.copy_from(data).unwrap();
    b
}
fn download(b: &DeviceBuffer<'_>, size: usize) -> Vec<u8> {
    assert!(size <= b.bytes);
    let mut out = vec![0; b.bytes];
    b.copy_to(&mut out).unwrap();
    out.truncate(size);
    out
}
fn floats(data: &[u8]) -> Vec<f32> {
    assert!(data.len().is_multiple_of(4));
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}
fn encoded(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn file(r: &Receipt, kind: u32, t: u32, name: &str) -> Vec<u8> {
    r.read(&format!("type{kind}-t{t}/{name}"))
}
fn same(actual: &[u8], expected: &[u8], label: &str) {
    assert_eq!(actual, expected, "{label}");
}
fn raw_format(format: MmqFormat) -> RoutedFormat {
    match format {
        MmqFormat::Iq3XxsGateUp => RoutedFormat::IQ3_XXS,
        MmqFormat::Iq2SGateUp => RoutedFormat::IQ2_S,
        MmqFormat::Iq4NlDown => RoutedFormat::IQ4_NL,
        MmqFormat::Q2Down => RoutedFormat::Q2_0,
        MmqFormat::Iq3SGateUp => RoutedFormat::IQ3_S,
        MmqFormat::Iq4XsGateUp => RoutedFormat::IQ4_XS,
        MmqFormat::Iq4NlGateUp => RoutedFormat::IQ4_NL,
    }
}
fn native_owner(c: &Context<'_>, dual: &MmqWeights<'_>, raw: &[u8], data: &[u8]) {
    let spec = dual.native_spec();
    let raw_weight = upload(c, raw);
    let input = upload(c, &data[..spec.columns * 4]);
    let mut old = c.allocate(spec.rows * 4).unwrap();
    let mut new = c.allocate(spec.rows * 4).unwrap();
    // Genuine unchanged native projection runs FIRST, then padded-owner consumer.
    c.project_q8_1(&raw_weight, &input, &mut old, spec).unwrap();
    let reference = download(&old, spec.rows * 4);
    finite(&reference);
    let charge = c.allocated_bytes();
    dual.native_q8_1(&input, &mut new).unwrap();
    same(
        &download(&new, spec.rows * 4),
        &reference,
        "raw vs dual native",
    );
    assert_eq!(c.allocated_bytes(), charge);
    same(
        &download(&input, spec.columns * 4),
        &data[..spec.columns * 4],
        "native input immutable",
    );
    if spec.rows == 640 {
        let prepared = c.prepare_routed_gate_up_q8(&input).unwrap();
        c.project_routed_gate_up_prepared(
            &raw_weight,
            &prepared,
            &mut old,
            raw_format(dual.format),
        )
        .unwrap();
        dual.native_gate_up_prepared(&prepared, &mut new).unwrap();
        same(
            &download(&new, 2560),
            &download(&old, 2560),
            "dual prepared",
        );
        c.project_routed_gate_up_columns(
            &raw_weight,
            &[&prepared],
            &mut old,
            raw_format(dual.format),
        )
        .unwrap();
        dual.native_gate_up_columns(&[&prepared], &mut new).unwrap();
        same(
            &download(&new, 2560),
            &download(&old, 2560),
            "dual grouped GU",
        );
        prepared.close().unwrap();
    } else {
        c.project_routed_down_columns(&raw_weight, &input, &mut old, 1, raw_format(dual.format))
            .unwrap();
        dual.native_down_columns(&input, 1, &mut new).unwrap();
        same(
            &download(&new, 10240),
            &download(&old, 10240),
            "dual grouped Down",
        );
    }
    new.release().unwrap();
    old.release().unwrap();
    input.release().unwrap();
    raw_weight.release().unwrap();
}
fn direct(
    r: &Receipt,
    w: &mut MmqWorkspace<'_>,
    kind: u32,
    t: u32,
    weights: &MmqWeights<'_>,
) -> (usize, usize) {
    let data = file(r, kind, t, "input.f32");
    let expected_q8 = file(r, kind, t, "reference_q8.bin");
    let expected_output = file(r, kind, t, "reference_streamk.f32");
    let metadata = String::from_utf8(file(r, kind, t, "metadata.json")).unwrap();
    assert_eq!(
        integer(&metadata, "nsm"),
        w.experiment.as_ref().unwrap().sms as usize
    );
    let l = weights.format.layout(t).unwrap();
    assert_eq!(data.len(), l.input);
    assert_eq!(expected_q8.len(), l.packed);
    assert_eq!(expected_output.len(), l.output);
    finite(&data);
    finite(&expected_output);
    let charge = w.context.allocated_bytes();
    // Numeric child calls SAME actual resident producers. No finite-owner constructor.
    w.buffers[INPUT]
        .as_mut()
        .unwrap()
        .copy_from_range(0, &data)
        .unwrap();
    w.quantize(INPUT, CHUNK, l).unwrap();
    let out = if kind == 18 || kind == 22 { GATE } else { DOWN };
    w.project(weights, CHUNK, out, t).unwrap();
    same(
        &download(w.buffer(CHUNK).unwrap(), l.packed),
        &expected_q8,
        "resident original D4",
    );
    same(
        &download(w.buffer(out).unwrap(), l.output),
        &expected_output,
        "resident sameT original adaptive",
    );
    same(
        &download(w.buffer(INPUT).unwrap(), l.input),
        &data,
        "resident original source immutable",
    );
    assert_eq!(w.context.allocated_bytes(), charge);
    (l.output / 4, l.packed)
}
fn gather(r: &Receipt, w: &mut MmqWorkspace<'_>) -> usize {
    let input = floats(&file(r, 18, 64, "input.f32"));
    let original = file(r, 18, 64, "reference_q8.bin");
    let mut source = w.prepare_gate_up_chunk(&input, 64).unwrap();
    same(
        &download(source.workspace.buffer(CHUNK).unwrap(), original.len()),
        &original,
        "gather source original",
    );
    for bad in [vec![], vec![0; 65], vec![64], vec![0, 0], vec![2, 1]] {
        assert!(matches!(
            source.gather_gate_up(&bad),
            Err(Error::InvalidProjectionShape)
        ));
        same(
            &download(source.workspace.buffer(CHUNK).unwrap(), original.len()),
            &original,
            "rejected gather source immutable",
        );
    }
    let mut checked = 0;
    for ids in [
        (0..64).collect::<Vec<u32>>(),
        vec![0, 7, 32, 63],
        (0..16).map(|i| i * 4).collect(),
    ] {
        let group = source.gather_gate_up(&ids).unwrap();
        let mut expected = vec![0; 20 * ids.len() * 144 + 9216];
        for block in 0..20 {
            for (col, row) in ids.iter().enumerate() {
                let src = (block * 64 + *row as usize) * 144;
                let dst = (block * ids.len() + col) * 144;
                expected[dst..dst + 144].copy_from_slice(&original[src..src + 144]);
            }
        }
        same(
            &download(group.workspace.buffer(GROUP).unwrap(), expected.len()),
            &expected,
            "entire gathered D4/tail",
        );
        same(
            &download(group.workspace.buffer(CHUNK).unwrap(), original.len()),
            &original,
            "successful gather source immutable",
        );
        checked += expected.len();
        // Lease ends naturally; actual workspace remains unique and borrowed.
    }
    checked
}
fn chain(
    r: &Receipt,
    w: &mut MmqWorkspace<'_>,
    kind: u32,
    t: u32,
    gu: &MmqWeights<'_>,
    down: &MmqWeights<'_>,
) -> usize {
    let c = w.context;
    let old = c.mmq_experiment().unwrap();
    let input_bytes = file(r, kind, t, "input.f32");
    let input = upload(c, &input_bytes);
    let mut gate = c.allocate(t as usize * 2560).unwrap();
    let mut up = c.allocate(t as usize * 2560).unwrap();
    // Immutable qualified modules + original native SwiGLU baseline FIRST.
    let (gate_values, q8) = old
        .project_observed(MmqProfile::OriginalAdaptive, gu, &input, t, &mut gate)
        .unwrap();
    let (up_values, _) = old
        .project_observed(MmqProfile::OriginalAdaptive, gu, &input, t, &mut up)
        .unwrap();
    compare(
        &gate_values,
        &file(r, kind, t, "reference_streamk.f32"),
        "baseline GU original",
    );
    same(
        &q8,
        &file(r, kind, t, "reference_q8.bin"),
        "baseline original Q8",
    );
    let mut hidden = c.allocate(t as usize * 2560).unwrap();
    c.moe_swiglu_columns(&gate, &up, &mut hidden, t as usize)
        .unwrap();
    let hidden_values = download(&hidden, t as usize * 2560);
    finite(&hidden_values);
    let mut output = c.allocate(t as usize * 10240).unwrap();
    let (down_values, _) = old
        .project_observed(MmqProfile::OriginalAdaptive, down, &hidden, t, &mut output)
        .unwrap();
    let down_bytes = download(&output, t as usize * 10240);
    finite(&down_bytes);
    compare(&down_values, &down_bytes, "baseline Down actual");
    output.release().unwrap();
    hidden.release().unwrap();
    up.release().unwrap();
    gate.release().unwrap();
    input.release().unwrap();
    old.close().unwrap();
    let charge = c.allocated_bytes();
    let mut prepared = w.prepare_gate_up_chunk(&floats(&input_bytes), t).unwrap();
    let ids: Vec<_> = (0..t).collect();
    let group = prepared.gather_gate_up(&ids).unwrap();
    let actual_hidden = group.gate_up(gu, gu).unwrap();
    same(
        &download(
            actual_hidden.workspace.buffer(GATE).unwrap(),
            t as usize * 2560,
        ),
        &encoded(&gate_values),
        "resident Gate",
    );
    same(
        &download(
            actual_hidden.workspace.buffer(UP).unwrap(),
            t as usize * 2560,
        ),
        &encoded(&up_values),
        "resident Up",
    );
    same(
        &download(
            actual_hidden.workspace.buffer(HIDDEN).unwrap(),
            t as usize * 2560,
        ),
        &hidden_values,
        "resident original SwiGLU",
    );
    let actual = actual_hidden.down(down).unwrap();
    same(
        &download(actual.workspace.buffer(DOWN).unwrap(), down_bytes.len()),
        &down_bytes,
        "resident actual Down",
    );
    let mut packet = upload(c, &vec![0xa5; 102400]);
    let before = download(&packet, 102400);
    for (column, slot) in [(0, 0), (t / 2, 4), (t - 1, 9)] {
        actual
            .copy_down_column_to_slot(column, &mut packet, slot)
            .unwrap();
    }
    let mut expected = before.clone();
    for (column, slot) in [(0, 0), (t / 2, 4), (t - 1, 9)] {
        let s = column as usize * 10240;
        let d = slot as usize * 10240;
        expected[d..d + 10240].copy_from_slice(&down_bytes[s..s + 10240]);
    }
    same(
        &download(&packet, 102400),
        &expected,
        "full slotpacket + untouched slots",
    );
    for (column, slot) in [(t, 0), (u32::MAX, 0), (0, 10), (0, u32::MAX)] {
        assert!(matches!(
            actual.copy_down_column_to_slot(column, &mut packet, slot),
            Err(Error::InvalidProjectionShape)
        ));
        same(
            &download(&packet, 102400),
            &expected,
            "refused slot immutable",
        );
    }
    let mut short = upload(c, &[0xa5; 4]);
    assert!(matches!(
        actual.copy_down_column_to_slot(0, &mut short, 0),
        Err(Error::InvalidProjectionShape)
    ));
    same(&download(&short, 4), &[0xa5; 4], "short packet immutable");
    short.release().unwrap();
    if t == 4 {
        let foreign = c.driver.device(0).unwrap().create_context(102400).unwrap();
        let mut destination = upload(&foreign, &before);
        assert!(matches!(
            actual.copy_down_column_to_slot(0, &mut destination, 0),
            Err(Error::ContextMismatch)
        ));
        same(
            &download(&destination, 102400),
            &before,
            "foreign slot destination immutable",
        );
        destination.release().unwrap();
        assert_eq!(foreign.allocated_bytes(), 0);
        foreign.close().unwrap();
    }
    // Source-only exclusive lifetime: no second mutable workspace use while actual exists.
    packet.release().unwrap();
    assert_eq!(c.allocated_bytes(), charge);
    t as usize * (640 * 3 + 2560)
}
fn witness(w: &mut MmqWorkspace<'_>, reference: &[u8]) -> usize {
    let mut checked = 0;
    let mut base = vec![0u8; 163840];
    for (i, b) in base.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *b = [0.0_f32, -0.0, f32::from_bits(1), -1.0][i % 4].to_le_bytes();
    }
    for bad in [
        None,
        Some(f32::NAN),
        Some(f32::INFINITY),
        Some(f32::NEG_INFINITY),
    ] {
        let mut data = base.clone();
        if let Some(v) = bad {
            let n = data.len();
            data[n - 4..].copy_from_slice(&v.to_le_bytes());
        }
        w.buffers[GATE].as_mut().unwrap().copy_from(&data).unwrap();
        let result = w.finite(GATE, data.len() / 4, false);
        if bad.is_none() {
            result.unwrap();
        } else {
            assert!(matches!(result, Err(Error::NonFiniteMmqOutput("Gate"))));
        }
        assert_eq!(
            download(w.buffer(STATUS).unwrap(), 4),
            u32::from(bad.is_some()).to_le_bytes()
        );
        assert!(!w.context.is_poisoned());
        checked += 1;
    }
    let amount = (reference.len() - 9216) / 144;
    let check = |w: &mut MmqWorkspace<'_>, data: &[u8], expected: u32| {
        w.buffers[GROUP]
            .as_mut()
            .unwrap()
            .copy_from_range(0, data)
            .unwrap();
        let r = w.finite(GROUP, amount, true);
        match expected {
            0 => r.unwrap(),
            1 | 3 => assert!(matches!(r, Err(Error::InvalidQ8Activation))),
            2 => assert!(matches!(
                r,
                Err(Error::InvalidDriverValue("MMQ dirty Q8 tail"))
            )),
            _ => unreachable!(),
        }
        assert_eq!(
            download(w.buffer(STATUS).unwrap(), 4),
            expected.to_le_bytes()
        );
        assert!(!w.context.is_poisoned());
    };
    check(w, reference, 0);
    checked += 1;
    for scale in 0..4 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut data = reference.to_vec();
            let at = (amount - 1) * 144 + scale * 4;
            data[at..at + 4].copy_from_slice(&bad.to_le_bytes());
            check(w, &data, 1);
            checked += 1;
        }
    }
    for at in [reference.len() - 9216, reference.len() - 1] {
        let mut data = reference.to_vec();
        data[at] = 1;
        check(w, &data, 2);
        checked += 1;
    }
    let mut data = reference.to_vec();
    data[(amount - 1) * 144 + 16..(amount - 1) * 144 + 20].copy_from_slice(&f32::NAN.to_le_bytes());
    check(w, &data, 0);
    checked += 1;
    data[(amount - 1) * 144..(amount - 1) * 144 + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    *data.last_mut().unwrap() = 1;
    check(w, &data, 3);
    checked += 1;
    w.buffers[GATE]
        .as_mut()
        .unwrap()
        .copy_from(&vec![0xa5; 163840])
        .unwrap();
    w.zero(GATE, 16).unwrap();
    let zeros = download(w.buffer(GATE).unwrap(), 163840);
    assert_eq!(&zeros[..16], &[0; 16]);
    assert!(zeros[16..].iter().all(|v| *v == 0xa5));
    checked
}
#[test]
#[ignore = "ROOT-only new resident memory transport; actual CUDA"]
fn original_references_resident_chain_gather_dual_native_and_guards_exact() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_MMQ_NUMERIC").as_deref(),
        Ok("yes")
    );
    let expected = std::env::var("LELEKA_STRA169_MMQ_REFERENCE_MANIFEST_SHA").unwrap();
    assert_eq!(expected, ROOT_REFERENCE_SHA);
    let receipt = Receipt::load(
        PathBuf::from(std::env::var_os("LELEKA_STRA169_MMQ_REFERENCE_DIR").unwrap()),
        &expected,
    );
    let driver = Driver::load().unwrap();
    let c = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let mut w = c.mmq_workspace().unwrap();
    let sms = w.experiment.as_ref().unwrap().sms;
    assert!((1..=256).contains(&sms));
    assert_eq!(w.allocated_bytes(), 2272516 + sms as usize * 32768);
    let baseline = c.allocated_bytes();
    let formats = [
        (18, MmqFormat::Iq3XxsGateUp, 4),
        (22, MmqFormat::Iq2SGateUp, 64),
        (20, MmqFormat::Iq4NlDown, 4),
        (42, MmqFormat::Q2Down, 64),
    ];
    let mut owners = Vec::new();
    let mut words = 0;
    let mut packed = 0;
    for (kind, format, t) in formats {
        let raw = file(&receipt, kind, 4, "weights.bin");
        let data = file(&receipt, kind, t, "input.f32");
        let owner = c.mmq_weights(format, &raw).unwrap();
        assert_eq!(
            owner.allocated_bytes(),
            raw.len()
                + match kind {
                    20 => 216,
                    42 => 108,
                    _ => 0,
                }
        );
        let before = download(owner.native_buffer().unwrap(), owner.allocated_bytes());
        same(&before[..raw.len()], &raw, "dual raw identity");
        assert!(before[raw.len()..].iter().all(|v| *v == 0));
        native_owner(&c, &owner, &raw, &data);
        let (n, q) = direct(&receipt, &mut w, kind, t, &owner);
        words += n;
        packed += q;
        same(
            &download(owner.native_buffer().unwrap(), owner.allocated_bytes()),
            &before,
            "dual entire allocation immutable",
        );
        owners.push(owner);
    }
    assert_eq!((words, packed), (217600, 311040));
    let gathered = gather(&receipt, &mut w);
    assert_eq!(gathered, 269568);
    let chain_words = chain(&receipt, &mut w, 18, 4, &owners[0], &owners[2])
        + chain(&receipt, &mut w, 22, 64, &owners[1], &owners[3]);
    assert_eq!(chain_words, 304640);
    // Abandon a completed group without publication, then next genuine invocation.
    {
        let input = floats(&file(&receipt, 18, 4, "input.f32"));
        let mut chunk = w.prepare_gate_up_chunk(&input, 4).unwrap();
        let _private = chunk.gather_gate_up(&[0, 3]).unwrap();
    }
    assert_eq!(direct(&receipt, &mut w, 18, 4, &owners[0]), (2560, 20736));
    assert_eq!(
        witness(&mut w, &file(&receipt, 18, 4, "reference_q8.bin")),
        21
    );
    let charge = c.allocated_bytes();
    for t in [0, 65, u32::MAX] {
        assert!(matches!(
            w.prepare_gate_up_chunk(&[0.0; 2560], t),
            Err(Error::InvalidProjectionShape)
        ));
    }
    let mut invalid = floats(&file(&receipt, 18, 4, "input.f32"));
    *invalid.last_mut().unwrap() = f32::NAN;
    assert!(matches!(
        w.prepare_gate_up_chunk(&invalid, 4),
        Err(Error::InvalidQ8Activation)
    ));
    assert_eq!(c.allocated_bytes(), charge);
    assert!(!c.is_poisoned());
    let foreign = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let foreign_weight = foreign
        .mmq_weights(
            MmqFormat::Iq3XxsGateUp,
            &file(&receipt, 18, 4, "weights.bin"),
        )
        .unwrap();
    assert!(matches!(
        w.project(&foreign_weight, CHUNK, GATE, 4),
        Err(Error::ContextMismatch)
    ));
    foreign_weight.close().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    for ((kind, _, _), owner) in formats.into_iter().zip(owners) {
        let raw = file(&receipt, kind, 4, "weights.bin");
        let all = download(owner.native_buffer().unwrap(), owner.allocated_bytes());
        same(
            &all[..raw.len()],
            &raw,
            "all operations weight immutability",
        );
        assert!(all[raw.len()..].iter().all(|v| *v == 0));
        owner.close().unwrap();
    }
    assert_eq!(c.allocated_bytes(), baseline);
    w.close().unwrap();
    assert_eq!(c.allocated_bytes(), 0);
    assert!(!c.is_poisoned());
    c.close().unwrap();
    let small = driver
        .device(0)
        .unwrap()
        .create_context(2272515 + sms as usize * 32768)
        .unwrap();
    assert!(matches!(small.mmq_workspace(), Err(Error::BudgetExceeded)));
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
    println!(
        "Resident new transport exact:220160direct+304640chainF32+51200packetwords+14080nativewords,331776direct+269568gatherQ8bytes,21finitechecks,allocated0"
    );
}

// Admission-only alias of two REAL live allocations; never launched or minted.
// Drop restores the second allocation handle even if the tested call panics.
struct LivePacketAlias<'borrow, 'ctx> {
    buffer: &'borrow mut DeviceBuffer<'ctx>,
    original: Option<crate::ffi::BufferHandle>,
}
impl<'borrow, 'ctx> LivePacketAlias<'borrow, 'ctx> {
    fn new(
        buffer: &'borrow mut DeviceBuffer<'ctx>,
        handle: Option<crate::ffi::BufferHandle>,
    ) -> Self {
        let original = std::mem::replace(&mut buffer.handle, handle);
        Self { buffer, original }
    }
    fn buffer(&mut self) -> &mut DeviceBuffer<'ctx> {
        self.buffer
    }
}
impl Drop for LivePacketAlias<'_, '_> {
    fn drop(&mut self) {
        self.buffer.handle = self.original;
    }
}

#[test]
#[ignore = "ROOT-only changed queued finite boundary and bulk Down copy; actual CUDA"]
fn queued_finite_chain_and_bulk_down_packets_exact() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_MMQ_NUMERIC").as_deref(),
        Ok("yes")
    );
    let expected = std::env::var("LELEKA_STRA169_MMQ_REFERENCE_MANIFEST_SHA").unwrap();
    assert_eq!(expected, ROOT_REFERENCE_SHA);
    let receipt = Receipt::load(
        PathBuf::from(std::env::var_os("LELEKA_STRA169_MMQ_REFERENCE_DIR").unwrap()),
        &expected,
    );
    const T: u32 = 4;
    const GU_BYTES: usize = 4 * 2560;
    const DOWN_BYTES: usize = 4 * 10240;
    const PACKET_BYTES: usize = 102400;
    let data = file(&receipt, 18, T, "input.f32");
    let gu_raw = file(&receipt, 18, T, "weights.bin");
    let down_raw = file(&receipt, 20, T, "weights.bin");
    finite(&data);
    let driver = Driver::load().unwrap();
    let c = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let foreign = driver
        .device(0)
        .unwrap()
        .create_context(PACKET_BYTES)
        .unwrap();
    let gu = c.mmq_weights(MmqFormat::Iq3XxsGateUp, &gu_raw).unwrap();
    let down = c.mmq_weights(MmqFormat::Iq4NlDown, &down_raw).unwrap();
    let weight_before = download(gu.native_buffer().unwrap(), gu.allocated_bytes());
    let down_weight_before = download(down.native_buffer().unwrap(), down.allocated_bytes());
    let mut w = c.mmq_workspace().unwrap();
    let sms = w.experiment.as_ref().unwrap().sms;
    assert!((1..=256).contains(&sms));
    let metadata = String::from_utf8(file(&receipt, 18, T, "metadata.json")).unwrap();
    assert_eq!(integer(&metadata, "nsm"), sms as usize);
    let persistent_charge = c.allocated_bytes();

    // Actual qualified nonresident baseline FIRST, with real original refs.
    let old = c.mmq_experiment().unwrap();
    let input = upload(&c, &data);
    let mut gate = c.allocate(GU_BYTES).unwrap();
    let mut up = c.allocate(GU_BYTES).unwrap();
    let (gate_values, q8) = old
        .project_observed(MmqProfile::OriginalAdaptive, &gu, &input, T, &mut gate)
        .unwrap();
    let (up_values, _) = old
        .project_observed(MmqProfile::OriginalAdaptive, &gu, &input, T, &mut up)
        .unwrap();
    compare(
        &gate_values,
        &file(&receipt, 18, T, "reference_streamk.f32"),
        "original GU",
    );
    same(
        &q8,
        &file(&receipt, 18, T, "reference_q8.bin"),
        "original D4",
    );
    let mut hidden = c.allocate(GU_BYTES).unwrap();
    c.moe_swiglu_columns(&gate, &up, &mut hidden, T as usize)
        .unwrap();
    let hidden_bytes = download(&hidden, GU_BYTES);
    finite(&hidden_bytes);
    let mut old_output = c.allocate(DOWN_BYTES).unwrap();
    let (down_values, down_q8) = old
        .project_observed(
            MmqProfile::OriginalAdaptive,
            &down,
            &hidden,
            T,
            &mut old_output,
        )
        .unwrap();
    let down_bytes = download(&old_output, DOWN_BYTES);
    compare(&down_values, &down_bytes, "qualified actual Down");
    same(
        &download(&input, data.len()),
        &data,
        "baseline source immutable",
    );
    old_output.release().unwrap();
    hidden.release().unwrap();
    up.release().unwrap();
    gate.release().unwrap();
    input.release().unwrap();
    old.close().unwrap();
    assert_eq!(c.allocated_bytes(), persistent_charge);

    let mut a = upload(&c, &vec![0xa5; PACKET_BYTES]);
    let mut b = upload(&c, &vec![0x5a; PACKET_BYTES]);
    let mut d = upload(&c, &vec![0x3c; PACKET_BYTES]);
    let mut short = upload(&c, &[0x7e; 4]);
    let charge = c.allocated_bytes();
    let before = [
        download(&a, PACKET_BYTES),
        download(&b, PACKET_BYTES),
        download(&d, PACKET_BYTES),
    ];
    let mut expected_packets = before.clone();
    {
        let mut prepared = w.prepare_gate_up_chunk(&floats(&data), T).unwrap();
        same(
            &download(prepared.workspace.buffer(INPUT).unwrap(), data.len()),
            &data,
            "queued source immutable",
        );
        same(
            &download(prepared.workspace.buffer(CHUNK).unwrap(), q8.len()),
            &q8,
            "queued chunk Q8",
        );
        let group = prepared.gather_gate_up(&[0, 1, 2, 3]).unwrap();
        same(
            &download(group.workspace.buffer(GROUP).unwrap(), q8.len()),
            &q8,
            "queued identity group Q8+tail",
        );
        let actual_hidden = group.gate_up(&gu, &gu).unwrap();
        same(
            &download(actual_hidden.workspace.buffer(GATE).unwrap(), GU_BYTES),
            &encoded(&gate_values),
            "queued finite Gate",
        );
        same(
            &download(actual_hidden.workspace.buffer(UP).unwrap(), GU_BYTES),
            &encoded(&up_values),
            "queued finite Up",
        );
        same(
            &download(actual_hidden.workspace.buffer(HIDDEN).unwrap(), GU_BYTES),
            &hidden_bytes,
            "queued finite hidden",
        );
        let actual = actual_hidden.down(&down).unwrap();
        same(
            &download(actual.workspace.buffer(DOWN_Q8).unwrap(), down_q8.len()),
            &down_q8,
            "queued Down Q8",
        );
        same(
            &download(actual.workspace.buffer(DOWN).unwrap(), DOWN_BYTES),
            &down_bytes,
            "queued finite Down",
        );
        assert_eq!(c.allocated_bytes(), charge);

        // All full packets, including untouched slots, compared after each bulk copy.
        actual
            .copy_down_columns_to_slots(&mut [(0, &mut a, 1), (3, &mut b, 8)])
            .unwrap();
        for (column, packet, slot) in [(0usize, 0usize, 1usize), (3, 1, 8)] {
            expected_packets[packet][slot * 10240..(slot + 1) * 10240]
                .copy_from_slice(&down_bytes[column * 10240..(column + 1) * 10240]);
        }
        for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
            same(
                &download(packet, PACKET_BYTES),
                expected,
                "two-packet copy+sentinels",
            );
        }
        actual
            .copy_down_columns_to_slots(&mut [(0, &mut a, 9), (1, &mut b, 0), (2, &mut d, 4)])
            .unwrap();
        for (column, packet, slot) in [(0usize, 0usize, 9usize), (1, 1, 0), (2, 2, 4)] {
            expected_packets[packet][slot * 10240..(slot + 1) * 10240]
                .copy_from_slice(&down_bytes[column * 10240..(column + 1) * 10240]);
        }
        for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
            same(
                &download(packet, PACKET_BYTES),
                expected,
                "three-packet copy+sentinels",
            );
        }
        assert_eq!(c.allocated_bytes(), charge);

        // Late-invalid entries must refuse before the earlier valid entry is copied.
        for (columns, slots) in [
            ([0, 0], [2, 2]),
            ([1, 0], [2, 2]),
            ([0, T], [2, 2]),
            ([0, u32::MAX], [2, 2]),
            ([0, 1], [2, 10]),
            ([0, 1], [2, u32::MAX]),
        ] {
            assert!(matches!(
                actual.copy_down_columns_to_slots(&mut [
                    (columns[0], &mut a, slots[0]),
                    (columns[1], &mut b, slots[1])
                ]),
                Err(Error::InvalidProjectionShape)
            ));
            for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
                same(
                    &download(packet, PACKET_BYTES),
                    expected,
                    "all-before-copy refusal",
                );
            }
            assert_eq!(c.allocated_bytes(), charge);
        }
        assert!(matches!(
            actual.copy_down_columns_to_slots(&mut []),
            Err(Error::InvalidProjectionShape)
        ));
        assert!(matches!(
            actual.copy_down_columns_to_slots(&mut [(0, &mut a, 2), (1, &mut short, 1)]),
            Err(Error::InvalidProjectionShape)
        ));
        same(&download(&short, 4), &[0x7e; 4], "short target unchanged");
        // RAII restoration runs on both the ordinary refusal and unwind path.
        let handle = a.handle;
        let mut alias = LivePacketAlias::new(&mut b, handle);
        let alias_result =
            actual.copy_down_columns_to_slots(&mut [(0, &mut a, 2), (1, alias.buffer(), 2)]);
        drop(alias);
        assert!(matches!(alias_result, Err(Error::OutputAliasesInput)));
        for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
            same(
                &download(packet, PACKET_BYTES),
                expected,
                "alias refusal and restored real owner",
            );
        }
        let mut foreign_packet = upload(&foreign, &before[0]);
        assert!(matches!(
            actual.copy_down_columns_to_slots(&mut [(0, &mut a, 2), (1, &mut foreign_packet, 2)]),
            Err(Error::ContextMismatch)
        ));
        same(
            &download(&foreign_packet, PACKET_BYTES),
            &before[0],
            "foreign destination unchanged",
        );
        foreign_packet.release().unwrap();
        assert_eq!(foreign.allocated_bytes(), 0);
        for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
            same(
                &download(packet, PACKET_BYTES),
                expected,
                "foreign/short refusal no partial write",
            );
        }
        same(
            &download(actual.workspace.buffer(DOWN).unwrap(), DOWN_BYTES),
            &down_bytes,
            "copy source immutable",
        );
        assert!(!c.is_poisoned());
        assert_eq!(c.allocated_bytes(), charge);
        // Test-only actual status observation, not a forged finite producer: last
        // output word NaN must be visible after the queued compact witness completes.
        actual.workspace.buffers[DOWN]
            .as_mut()
            .unwrap()
            .copy_from_range(DOWN_BYTES - 4, &f32::NAN.to_le_bytes())
            .unwrap();
        assert!(matches!(
            actual.workspace.finite(DOWN, DOWN_BYTES / 4, false),
            Err(Error::NonFiniteMmqOutput("Down"))
        ));
        actual.workspace.buffers[DOWN]
            .as_mut()
            .unwrap()
            .copy_from_range(0, &down_bytes)
            .unwrap();
        actual
            .workspace
            .finite(DOWN, DOWN_BYTES / 4, false)
            .unwrap();
        assert!(!c.is_poisoned());
        assert_eq!(c.allocated_bytes(), charge);
        short.release().unwrap();
        d.release().unwrap();
        b.release().unwrap();
        a.release().unwrap();
    } // End exclusive actual lease before observing next immutable source/weights.
    assert_eq!(c.allocated_bytes(), persistent_charge);
    same(
        &download(gu.native_buffer().unwrap(), gu.allocated_bytes()),
        &weight_before,
        "GU full weight owner unchanged",
    );
    same(
        &download(down.native_buffer().unwrap(), down.allocated_bytes()),
        &down_weight_before,
        "Down full weight owner unchanged",
    );
    w.close().unwrap();
    down.close().unwrap();
    gu.close().unwrap();
    assert_eq!(c.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    c.close().unwrap();
    println!(
        "Queued changed seam exact:7680GUhidden+10240Down+153600packetwords;fullQ8;10bulkguards;lateNaNstatus;allocated0"
    );
}
