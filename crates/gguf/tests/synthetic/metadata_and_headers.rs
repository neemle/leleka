//! Reading metadata, tensors and geometry; truncated headers; bad magic and versions.

#[allow(unused_imports)]
use super::*;

#[test]
fn reads_metadata_tensors_and_geometry() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "demo")
        .kv_u32("demo.block_count", 2)
        .kv_str_array("tokenizer.ggml.tokens", &["a", "bb", "ccc"])
        // Q8_0: 64 elements = 2 blocks of 34 bytes; F32: 8 elements = 32 bytes at offset 128
        .tensor("w.q8", &[64], 8, 0)
        .tensor("w.f32", &[4, 2], 0, 128)
        .data(160)
        .build();
    let g = read(&bytes).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.get_str("general.architecture"), Some("demo"));
    assert_eq!(g.get_u64("demo.block_count"), Some(2));
    assert_eq!(
        g.get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .map(|a| a.len()),
        Some(3)
    );
    assert_eq!(g.alignment, 32);
    assert_eq!(g.data_offset % 32, 0);
    let q8 = g.tensor("w.q8").unwrap();
    assert_eq!((q8.tensor_type, q8.elements, q8.bytes), (TensorType::Q8_0, 64, 68));
    let f32t = g.tensor("w.f32").unwrap();
    assert_eq!((f32t.elements, f32t.bytes), (8, 32));
    assert_eq!(g.absolute_offset(f32t), g.data_offset + 128);
    assert_eq!(bytes.len() as u64, g.file_size);
}

#[test]
fn mxfp4_geometry_is_17_bytes_per_32_elements() {
    let bytes = Builder::new().tensor("e", &[64, 4], 39, 0).data(512).build();
    let g = read(&bytes).unwrap();
    let t = g.tensor("e").unwrap();
    assert_eq!((t.tensor_type, t.elements, t.bytes), (TensorType::Mxfp4, 256, 8 * 17));
}

/// The length of the shortest prefix that parses; checks every other prefix on the way.
fn first_parsing_prefix(bytes: &[u8], full: &Gguf) -> Option<usize> {
    let mut first_ok = None;
    for cut in 0..=full.data_offset as usize {
        match Gguf::read(&bytes[..cut], bytes.len() as u64) {
            Ok(g) => {
                first_ok.get_or_insert(cut);
                assert_eq!(g.tensors, full.tensors);
                assert_eq!(g.metadata, full.metadata);
                assert_eq!(g.data_offset, full.data_offset);
            }
            Err(e) => {
                assert!(
                    first_ok.is_none(),
                    "prefix {cut} failed after a shorter one parsed: {e}"
                );
                assert!(matches!(e, GgufError::Truncated(_)), "prefix {cut}: {e}");
            }
        }
    }
    first_ok
}

#[test]
fn every_prefix_of_a_valid_header_is_rejected_without_panic() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "demo")
        .kv_str_array("t", &["x", "yy"])
        .tensor("a", &[32], 8, 0)
        .data(64)
        .build();
    let full = read(&bytes).unwrap();
    let data_offset = full.data_offset as usize;
    // The reader needs the header content but not its alignment padding, so the first prefix that
    // parses may be shorter than the data offset. Every shorter prefix must fail cleanly, and every
    // longer one must give exactly the full result.
    let first_ok = first_parsing_prefix(&bytes, &full).expect("the full header must parse");
    assert!(
        first_ok > 100 && first_ok <= data_offset,
        "header content ends at {first_ok}"
    );
}

#[test]
fn rejects_bad_magic_and_versions() {
    let mut bytes = Builder::new().build();
    bytes[0] = b'X';
    assert_eq!(read(&bytes).unwrap_err(), GgufError::BadMagic);
    let mut b = Builder::new();
    b.version = 1;
    assert_eq!(read(&b.build()).unwrap_err(), GgufError::UnsupportedVersion(1));
    let mut b = Builder::new();
    b.version = 4;
    assert_eq!(read(&b.build()).unwrap_err(), GgufError::UnsupportedVersion(4));
}
