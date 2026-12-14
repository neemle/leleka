//! A tensor served from a file of its own reads and maps as that file; its neighbours still come from the GGUF.

use super::{ExternalTensor, File, VerifiedGgufFile};
use std::fs::OpenOptions;
use std::path::PathBuf;

/// F32, the tensor type of the GGUF these tests write.
const F32: u32 = 0;
const TENSOR_BYTES: usize = 32;

/// A GGUF of two F32 vectors of eight values, "a" of ones bytes and "b" of twos bytes.
fn gguf() -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(2u64.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    for (name, offset) in [("a", 0u64), ("b", TENSOR_BYTES as u64)] {
        out.extend((name.len() as u64).to_le_bytes());
        out.extend(name.as_bytes());
        out.extend(1u32.to_le_bytes());
        out.extend(8u64.to_le_bytes());
        out.extend(F32.to_le_bytes());
        out.extend(offset.to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend([1u8; TENSOR_BYTES]);
    out.extend([2u8; TENSOR_BYTES]);
    out
}

/// A temporary file of `bytes`, removed when dropped.
struct Temporary(PathBuf);

impl Temporary {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!("leleka-external-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).expect("temporary file");
        Self(path)
    }

    fn open(&self) -> File {
        OpenOptions::new().read(true).write(true).open(&self.0).expect("temporary file")
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn served(base: &Temporary, external: &Temporary) -> VerifiedGgufFile {
    let base = VerifiedGgufFile::from_generated(base.open(), [7; 32]).expect("the GGUF");
    let tensor = ExternalTensor { tensor_number: 1, kind: F32, file: external.open() };
    base.with_external_tensors(vec![tensor], [9; 32]).expect("the served file")
}

fn read(file: &mut VerifiedGgufFile, tensor: usize, bytes: usize) -> Vec<u8> {
    file.read_tensor_owned(tensor, 0, vec![0u8; bytes].into_boxed_slice()).expect("read").into_vec()
}

#[test]
fn an_external_tensor_reads_as_its_whole_file_and_the_others_as_before() {
    let own: Vec<u8> = (0..100).collect();
    let (base, external) = (Temporary::new("read.gguf", &gguf()), Temporary::new("read.bin", &own));
    let mut file = served(&base, &external);
    assert!(file.has_external_tensors());
    assert_eq!((file.index().tensors[1].bytes, file.artifact_sha256()), (100, [9; 32]));
    assert_eq!(read(&mut file, 1, 100), own);
    assert_eq!(read(&mut file, 0, TENSOR_BYTES), [1u8; TENSOR_BYTES]);
}

#[cfg(any(target_os = "linux", windows))]
#[test]
fn an_external_tensor_maps_the_bytes_of_its_file() {
    let own: Vec<u8> = (0..100).rev().collect();
    let (base, external) = (Temporary::new("map.gguf", &gguf()), Temporary::new("map.bin", &own));
    let mut file = served(&base, &external);
    let resident = file.map_resident_tensor(1).expect("mapping");
    let copy = |offset: u64, bytes: usize| {
        let destination = vec![0u8; bytes].into_boxed_slice();
        file.copy_resident_tensor(&resident, offset, destination).expect("copy").into_vec()
    };
    assert_eq!(copy(0, 100), own);
    assert_eq!(copy(40, 20), own[40..60]);
}

#[test]
fn a_shortened_external_file_is_refused() {
    let (base, external) = (Temporary::new("short.gguf", &gguf()), Temporary::new("short.bin", &[5; 64]));
    let mut file = served(&base, &external);
    external.open().set_len(63).expect("truncate");
    assert!(file.read_tensor_owned(1, 0, vec![0u8; 8].into_boxed_slice()).is_err());
}
