//! Moved out of the parent module by STRA-338: fn digest, fn read, fn fixture, fn upload, fn download, fn half_bits ....

#[allow(unused_imports)]
use super::*;

pub(super) fn digest(b: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for v in crate::qwen_ffi::sha256(b) {
        write!(&mut s, "{v:02x}").unwrap();
    }
    s
}
pub(super) fn read(path: &Path, max: usize) -> Vec<u8> {
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .unwrap();
    let before = f.metadata().unwrap();
    assert!(before.is_file() && before.len() <= max as u64);
    let mut b = Vec::new();
    std::io::Read::by_ref(&mut f)
        .take(max as u64 + 1)
        .read_to_end(&mut b)
        .unwrap();
    let after = f.metadata().unwrap();
    assert_eq!(
        (
            before.dev(),
            before.ino(),
            before.len(),
            before.mtime(),
            before.mtime_nsec(),
            before.ctime(),
            before.ctime_nsec()
        ),
        (
            after.dev(),
            after.ino(),
            after.len(),
            after.mtime(),
            after.mtime_nsec(),
            after.ctime(),
            after.ctime_nsec()
        )
    );
    assert_eq!(b.len() as u64, before.len());
    b
}
pub(super) fn fixture() -> [Vec<u8>; 4] {
    let root = PathBuf::from(std::env::var("LELEKA_REAL_GU_DIR").unwrap());
    assert!(root.is_absolute());
    assert_eq!(root.canonicalize().unwrap(), root);
    let manifest = read(&root.join("ROOT-GU-DOWN.tsv"), 8192);
    assert_eq!(
        digest(&manifest),
        std::env::var("LELEKA_REAL_GU_MANIFEST_SHA").unwrap()
    );
    assert_eq!(
        digest(&manifest),
        "6f3b0df514a1228340377fb3566d135ce3e7a8a4055d602db13d7250e98b89b5"
    );
    let text = std::str::from_utf8(&manifest).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("schema\tstra169-real-gu-v1"));
    let mut pins = BTreeMap::new();
    for line in lines {
        let p: Vec<_> = line.split('\t').collect();
        assert_eq!(p.len(), 4);
        assert_eq!(p[0], "file");
        assert!(matches!(
            p[1],
            "EXTRACTION.json" | "input.f32" | "gate.raw" | "up.raw" | "down.raw"
        ));
        assert!(
            pins.insert(p[1], (p[2].parse::<usize>().unwrap(), p[3]))
                .is_none()
        );
    }
    assert_eq!(pins.len(), 5);
    let mut values = BTreeMap::new();
    for (name, (size, sha)) in pins {
        let limit = match name {
            "EXTRACTION.json" => 65536,
            "input.f32" => 20480,
            "down.raw" => 921600,
            _ => 627200,
        };
        if name != "EXTRACTION.json" {
            assert_eq!(size, limit);
        } else {
            assert!((1..=limit).contains(&size));
        }
        assert_eq!(sha.len(), 64);
        let b = read(&root.join(name), limit);
        assert_eq!(b.len(), size);
        assert_eq!(digest(&b), sha);
        values.insert(name, b);
    }
    let input = values.remove("input.f32").unwrap();
    assert_eq!(
        digest(&input),
        "db757265bb72da9435ef26bf0158b77ec661ad95e635fcb94d0025d378c0d267"
    );
    assert_eq!(
        digest(&input[..10240]),
        "76a3b4c4db8e86b89c4966a4db6068fc46cac2648c6356811ac167e13e8fc8ea"
    );
    assert_eq!(
        digest(&input[10240..]),
        "bdca56ede51d8ff62b3af41ad9bf04ffed09707b4c7e4037f39e7363c18a708c"
    );
    assert!(finite_f32(&input));
    // ROOT pins EXTRACTION.json only after actual GGUF topology/offset and matrix-byte checks.
    [
        input,
        values.remove("gate.raw").unwrap(),
        values.remove("up.raw").unwrap(),
        values.remove("down.raw").unwrap(),
    ]
}
pub(super) fn upload<'c>(c: &'c Context<'c>, b: &[u8]) -> DeviceBuffer<'c> {
    let mut d = c.allocate(b.len()).unwrap();
    d.copy_from(b).unwrap();
    d
}
pub(super) fn download(b: &DeviceBuffer<'_>) -> Vec<u8> {
    let mut out = vec![0; b.bytes];
    b.copy_to(&mut out).unwrap();
    out
}
pub(super) fn half_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let e = u32::from(h >> 10 & 31);
    let mut m = u32::from(h & 1023);
    if e == 0 {
        if m == 0 {
            return sign;
        }
        let mut exp = 113;
        while m & 1024 == 0 {
            m <<= 1;
            exp -= 1;
        }
        return sign | exp << 23 | (m & 1023) << 13;
    }
    assert_ne!(e, 31);
    sign | (e + 112) << 23 | m << 13
}
// Independent literal mapping: native rows are contiguous; D4 is block-major, row-minor.
pub(super) fn associate(native: &[u8], d4: &[u8], columns: usize) {
    let native_blocks = columns / 32;
    let padded_blocks = columns.div_ceil(512) * 4;
    assert_eq!(native.len(), 2 * native_blocks * 36);
    let payload = 2 * padded_blocks * 144;
    assert_eq!(d4.len(), payload + 9216);
    for row in 0..2 {
        for block in 0..padded_blocks {
            let out = &d4[(block * 2 + row) * 144..(block * 2 + row + 1) * 144];
            for sub in 0..4 {
                let nb = block * 4 + sub;
                if nb < native_blocks {
                    let n = &native
                        [(row * native_blocks + nb) * 36..(row * native_blocks + nb + 1) * 36];
                    let scale = half_bits(u16::from_le_bytes([n[0], n[1]]));
                    assert_ne!(u16::from_le_bytes([n[2], n[3]]) & 0x7c00, 0x7c00);
                    assert_eq!(&out[sub * 4..sub * 4 + 4], &scale.to_le_bytes());
                    assert_eq!(&out[16 + sub * 32..16 + (sub + 1) * 32], &n[4..]);
                } else {
                    assert!(out[sub * 4..sub * 4 + 4].iter().all(|v| *v == 0));
                    assert!(
                        out[16 + sub * 32..16 + (sub + 1) * 32]
                            .iter()
                            .all(|v| *v == 0)
                    );
                }
            }
        }
    }
    assert!(d4[payload..].iter().all(|v| *v == 0));
}
pub(super) fn write_file(root: &Path, name: &str, b: &[u8]) {
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(root.join(name))
        .unwrap();
    f.write_all(b).unwrap();
}
pub(super) fn ordered(v: f32) -> u32 {
    let b = v.to_bits();
    if b >> 31 != 0 { !b } else { b | 0x80000000 }
}
pub(super) fn measure(row: usize, role: &str, arm: &str, a: &[u8], b: &[u8]) -> String {
    assert_eq!(a.len(), b.len());
    assert!(finite_f32(a) && finite_f32(b));
    let mut diff = 0;
    let mut first = None;
    let mut abs = 0.0f64;
    let mut ulp = 0u32;
    for (i, (x, y)) in a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .enumerate()
    {
        let x = f32::from_le_bytes(*x);
        let y = f32::from_le_bytes(*y);
        if x.to_bits() != y.to_bits() {
            diff += 1;
            first.get_or_insert(i);
        }
        abs = abs.max((f64::from(x) - f64::from(y)).abs());
        ulp = ulp.max(ordered(x).abs_diff(ordered(y)));
    }
    format!(
        "{{\"row\":{row},\"role\":\"{role}\",\"arm\":\"{arm}\",\"words\":{},\"different\":{diff},\"first\":{},\"max_abs\":{abs},\"max_ulp\":{ulp},\"quality_pass\":false}}\n",
        a.len() / 4,
        first.map_or("null".to_owned(), |v| v.to_string())
    )
}
pub(super) fn prefix(b: &DeviceBuffer<'_>, amount: usize) -> Vec<u8> {
    download(b)[..amount].to_vec()
}
pub(super) fn floats(b: &[u8]) -> Vec<f32> {
    assert!(finite_f32(b));
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect()
}
