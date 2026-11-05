//! The port's invariants: one backing store, borrowed views only, one digest for the same bytes.
use super::*;
use crate::gguf::VerifiedGgufFile;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

/// A one-tensor GGUF (16 F32 words after the aligned header).
fn tiny_gguf() -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let name = b"public.weight.source";
    bytes.extend((name.len() as u64).to_le_bytes());
    bytes.extend(name);
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(16u64.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.resize(bytes.len().div_ceil(32) * 32, 0);
    for word in [0x8000_0000u32, 0, 0x3f80_0000, 0xbf80_0000]
        .into_iter()
        .cycle()
        .take(16)
    {
        bytes.extend(word.to_le_bytes());
    }
    bytes
}

fn temp_file(tag: &str, bytes: &[u8]) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "weight-source-{tag}-{}-{nonce}",
        std::process::id()
    ));
    fs::write(&path, bytes).unwrap();
    path
}

fn declared(bytes: &[u8]) -> String {
    let hex: String = Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("sha256:{hex}")
}

fn reference(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

#[test]
fn memory_source_returns_the_same_address_for_every_call_and_sub_range() {
    let source = MemWeightSource::from_vec((0..=255u8).collect());
    let whole = source.region(0..256).unwrap().as_slice().unwrap();
    let again = source.region(0..256).unwrap().as_slice().unwrap();
    let inner = source.region(40..80).unwrap().as_slice().unwrap();
    assert_eq!(whole.as_ptr(), again.as_ptr());
    assert_eq!(inner.as_ptr(), whole[40..].as_ptr());
    assert_eq!(inner, &whole[40..80]);
    let fixed = MemWeightSource::from_static(b"static bytes");
    let first = fixed.region(0..6).unwrap().as_slice().unwrap().as_ptr();
    assert_eq!(
        first,
        fixed.region(0..6).unwrap().as_slice().unwrap().as_ptr()
    );
}

#[cfg(any(target_os = "linux", windows))]
#[test]
fn mapped_tensor_source_returns_the_same_address_for_every_call() {
    let bytes = tiny_gguf();
    let path = temp_file("mapped", &bytes);
    let mut shard = VerifiedGgufFile::open(&path, &declared(&bytes)).unwrap();
    let source = shard.mapped_tensor_source(0).unwrap();
    assert_eq!(source.identity().backing, BackingKind::MappedFile);
    assert_eq!(source.len(), 64);
    let first = source.region(0..64).unwrap().as_slice().unwrap();
    let second = source.region(0..64).unwrap().as_slice().unwrap();
    assert_eq!(first.as_ptr(), second.as_ptr());
    assert_eq!(
        source.region(16..32).unwrap().as_slice().unwrap().as_ptr(),
        first[16..].as_ptr()
    );
    let tensor_start = bytes.len() - 64;
    assert_eq!(first, &bytes[tensor_start..]);
    drop(source);
    drop(shard);
    fs::remove_file(path).unwrap();
}

#[test]
fn retained_tensor_source_returns_the_same_address_for_every_call() {
    let bytes = tiny_gguf();
    let path = temp_file("retained", &bytes);
    let mut shard = VerifiedGgufFile::open(&path, &declared(&bytes)).unwrap();
    let source = shard.retained_tensor_source(0, 64).unwrap();
    let first = source.region(0..64).unwrap().as_slice().unwrap().as_ptr();
    assert_eq!(
        first,
        source.region(0..64).unwrap().as_slice().unwrap().as_ptr()
    );
    assert_eq!(source.identity().sha256, shard.identity().sha256);
    assert!(matches!(
        source.identity().backing,
        BackingKind::Memory | BackingKind::HugePages
    ));
    drop(source);
    drop(shard);
    fs::remove_file(path).unwrap();
}

#[test]
fn positional_sources_expose_no_address_and_fill_only_the_callers_buffer() {
    let bytes = tiny_gguf();
    let path = temp_file("positional", &bytes);
    let file = fs::File::open(&path).unwrap();
    let source = FileWeightSource::unverified(&file, BackingKind::File).unwrap();
    let region = source.region(8..40).unwrap();
    assert!(region.as_slice().is_none());
    let mut out = [0u8; 32];
    region.read_at(0, &mut out).unwrap();
    assert_eq!(&out[..], &bytes[8..40]);
    assert_eq!(region.read_at(1, &mut out), Err(WeightError::Range));
    assert_eq!(
        source.region(0..bytes.len() as u64 + 1).err(),
        Some(WeightError::Range)
    );
    let (start, end) = (9u64, 8u64);
    assert_eq!(source.region(start..end).err(), Some(WeightError::Range));
    drop(file);
    fs::remove_file(path).unwrap();
}

#[test]
fn every_adapter_reports_the_same_digest_for_the_same_bytes() {
    let bytes = tiny_gguf();
    let path = temp_file("digest", &bytes);
    let mem = MemWeightSource::from_vec(bytes.clone());
    let file = fs::File::open(&path).unwrap();
    let positional = FileWeightSource::hashed(&file, BackingKind::File, &mut [0u8; 7]).unwrap();
    let shard = VerifiedGgufFile::open(&path, &declared(&bytes)).unwrap();
    let want = reference(&bytes);
    assert_eq!(mem.identity().sha256, want);
    assert_eq!(positional.identity().sha256, want);
    assert_eq!(shard.identity().sha256, want);
    assert_eq!(sha256_of(&mem, &mut [0u8; 1]).unwrap(), want);
    assert_eq!(sha256_of(&positional, &mut [0u8; 4096]).unwrap(), want);
    assert_eq!(sha256_of(&shard, &mut [0u8; 33]).unwrap(), want);
    assert_eq!(mem.identity().bytes, shard.identity().bytes);
    drop(shard);
    drop(file);
    fs::remove_file(path).unwrap();
}

#[test]
fn a_positional_digest_needs_a_scratch_buffer_and_an_empty_source_does_not() {
    let path = temp_file("scratch", b"abcdef");
    let file = fs::File::open(&path).unwrap();
    let source = FileWeightSource::unverified(&file, BackingKind::File).unwrap();
    assert_eq!(sha256_of(&source, &mut []), Err(WeightError::Range));
    let empty = MemWeightSource::from_vec(Vec::new());
    assert_eq!(sha256_of(&empty, &mut []).unwrap(), reference(b""));
    drop(file);
    fs::remove_file(path).unwrap();
}

#[test]
fn live_length_follows_the_file_while_the_identity_keeps_the_length_it_was_opened_with() {
    let path = temp_file("live", b"0123456789");
    let file = fs::File::open(&path).unwrap();
    let source = FileWeightSource::unverified(&file, BackingKind::File).unwrap();
    assert_eq!(source.live_len().unwrap(), 10);
    fs::write(&path, b"0123456789abc").unwrap();
    assert_eq!(source.len(), 10);
    assert_eq!(source.live_len().unwrap(), 13);
    assert_eq!(MemWeightSource::from_static(b"xy").live_len().unwrap(), 2);
    drop(file);
    fs::remove_file(path).unwrap();
}

#[test]
fn kar_trust_maps_one_to_one() {
    use crate::kar::KarTrust;
    assert_eq!(
        Verification::from(KarTrust::FullPass),
        Verification::FullPass
    );
    assert_eq!(Verification::from(KarTrust::Stamp), Verification::Stamp);
    assert_eq!(
        Verification::from(KarTrust::AttestedMemfd),
        Verification::AttestedMemfd
    );
    assert_eq!(
        Verification::from(KarTrust::SparseExtents),
        Verification::SparseExtents
    );
}

const OWNERS: [&str; 8] = [
    "to_vec(",
    "to_owned(",
    "into_boxed_slice",
    "Vec<u8>",
    "Box<[u8]>",
    "Arc<[u8]>",
    "Rc<[u8]>",
    "Cow<",
];

/// The production files of the port never name an owner of model bytes: a copy has to be written next to the port,
/// where review sees it, instead of being one method call away.
#[test]
fn the_production_port_has_no_owning_copy_method() {
    let production = [
        ("weight_source.rs", include_str!("../weight_source.rs")),
        ("digest.rs", include_str!("digest.rs")),
        ("file.rs", include_str!("file.rs")),
        ("resident.rs", include_str!("resident.rs")),
        ("range.rs", include_str!("range.rs")),
        (
            "gguf/impl_verifiedgguffile/port.rs",
            include_str!("../gguf/impl_verifiedgguffile/port.rs"),
        ),
    ];
    for (name, text) in production {
        let code: String = text
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect();
        for owner in OWNERS {
            assert!(!code.contains(owner), "{name} names {owner}");
        }
    }
}
