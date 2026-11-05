//! Moved out of the parent module by STRA-338: fn digest, fn hex, fn read_regular, impl Receipt, fn field, fn integer ....

#[allow(unused_imports)]
use super::*;


pub(super) fn digest(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for byte in qwen_ffi::sha256(bytes) {
        write!(&mut out, "{byte:02x}").unwrap();
    }
    out
}
pub(super) fn hex(value: &str) {
    assert_eq!(value.len(), 64, "SHA256 length");
    assert!(
        value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
        "SHA256 encoding"
    );
}
pub(super) fn read_regular(path: &Path, limit: usize) -> Vec<u8> {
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
impl Receipt {
    pub(super) fn load(root: PathBuf, expected: &str) -> Self {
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
    pub(super) fn read(&self, name: &str) -> Vec<u8> {
        let pin = self.files.get(name).expect("closed pinned fixture");
        let bytes = read_regular(&self.root.join(name), pin.bytes);
        assert_eq!(bytes.len(), pin.bytes);
        assert_eq!(digest(&bytes), pin.sha, "fixture SHA {name}");
        bytes
    }
}
pub(super) fn field<'a>(json: &'a str, key: &str) -> &'a str {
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
pub(super) fn integer(json: &str, key: &str) -> usize {
    field(json, key).parse().unwrap()
}
pub(super) fn finite(bytes: &[u8]) {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    assert!(
        words.iter().all(|v| f32::from_le_bytes(*v).is_finite()),
        "full finite reference"
    );
}
pub(super) fn compare(values: &[f32], reference: &[u8], label: &str) {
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
pub(super) fn upload<'a>(c: &'a Context<'a>, data: &[u8]) -> DeviceBuffer<'a> {
    let mut b = c.allocate(data.len()).unwrap();
    b.copy_from(data).unwrap();
    b
}
pub(super) fn download(b: &DeviceBuffer<'_>, size: usize) -> Vec<u8> {
    assert!(size <= b.bytes);
    let mut out = vec![0; b.bytes];
    b.copy_to(&mut out).unwrap();
    out.truncate(size);
    out
}
pub(super) fn floats(data: &[u8]) -> Vec<f32> {
    assert!(data.len().is_multiple_of(4));
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}
pub(super) fn encoded(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn file(r: &Receipt, kind: u32, t: u32, name: &str) -> Vec<u8> {
    r.read(&format!("type{kind}-t{t}/{name}"))
}
pub(super) fn same(actual: &[u8], expected: &[u8], label: &str) {
    assert_eq!(actual, expected, "{label}");
}
pub(super) fn raw_format(format: MmqFormat) -> RoutedFormat {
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
