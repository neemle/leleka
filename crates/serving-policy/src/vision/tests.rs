//! Tests of the host-side image path: M-RoPE positions for text and images, failure wording, image sources,
//! image markers after vision start only, native formats passing through, and lenient base64 decoding.

use super::*;
use serde_json::json;

fn record(n: i32, nx: i32, ny: i32, width: i32, seed: f32) -> Vec<u8> {
    let mut out = Vec::new();
    for v in [SVE1_MAGIC, n, nx, ny, width] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for i in 0..n * width {
        out.extend_from_slice(&(seed + i as f32 * 0.5).to_le_bytes());
    }
    out
}

#[test]
fn identity_positions_for_text() {
    let ids: Vec<i64> = vec![5, 6, 7];
    let positions = build_positions(&ids, 8, &Embeddings::default(), 4, IMAGE_PAD_ID).unwrap();
    assert_eq!(positions.table, identity_table(8));
    assert!(positions.images.is_empty());
}

#[test]
fn an_image_shares_t_and_text_continues_after_its_larger_side() {
    let file = record(6, 3, 2, 4, 1.0);
    let embeddings = parse_embeddings(&file, 4).unwrap();
    let p = IMAGE_PAD_ID;
    let ids = vec![1, p, p, p, p, p, p, 9];
    let positions = build_positions(&ids, 12, &embeddings, 4, p).unwrap();
    assert_eq!(positions.table[0], [0, 0, 0]);
    assert_eq!(positions.table[1], [1, 1, 1]);
    assert_eq!(positions.table[3], [1, 1, 3]);
    assert_eq!(positions.table[4], [1, 2, 1]);
    assert_eq!(positions.table[6], [1, 2, 3]);
    // the text after the image: p = 1 + max(3, 2) = 4
    assert_eq!(positions.table[7], [4, 4, 4]);
    assert_eq!(positions.table[8], [5, 5, 5]);
    assert_eq!(positions.row_offset[1], Some(0));
    assert_eq!(positions.row_offset[2], Some(4));
    assert_eq!(positions.row_offset[0], None);
}

#[test]
fn every_failure_has_the_engines_words() {
    let one = record(1, 1, 1, 4, 1.0);
    let embed = |bytes: &[u8]| parse_embeddings(bytes, 4);
    assert_eq!(
        embed(&one[..12]).unwrap_err(),
        "bad embeddings file (expected strata-vision records of width 4)"
    );
    assert_eq!(
        embed(&one[..one.len() - 3]).unwrap_err(),
        "short embeddings file"
    );
    assert!(embed(&record(1, 1, 1, 8, 1.0)).is_err());
    assert!(embed(&record(6, 3, 3, 4, 1.0)).is_err());
    assert_position_failures(&one);
}

fn assert_position_failures(one: &[u8]) {
    let p = IMAGE_PAD_ID;
    let embed = |bytes: &[u8]| parse_embeddings(bytes, 4);
    let embeddings = embed(one).unwrap();
    assert_eq!(
        build_positions(&[1, p, 2, p, 3], 16, &embeddings, 4, p).unwrap_err(),
        "the prompt has more images than the embeddings file"
    );
    assert_eq!(
        build_positions(&[1, 2], 16, &embeddings, 4, p).unwrap_err(),
        "the embeddings file has more images than the prompt"
    );
    assert_eq!(
        build_positions(&[1, p], 16, &embeddings, 4, p).unwrap_err(),
        "the prompt cannot end in an image"
    );
    let six = embed(&record(6, 3, 2, 4, 0.0)).unwrap();
    assert_eq!(
        build_positions(&[1, p, p, 2, 3], 16, &six, 4, p).unwrap_err(),
        "image 1 has 6 rows but fewer <|image_pad|> tokens"
    );
    assert_eq!(
        build_positions(&[1, 2, 3, 4, 5], 3, &Embeddings::default(), 4, p).unwrap_err(),
        "the prompt is longer than the position table"
    );
}

#[test]
fn sources_follow_the_frontends() {
    assert_eq!(
        image_source(&json!({"type": "image_url", "image_url": {"url": "https://x/y.png"}})),
        "https://x/y.png"
    );
    assert_eq!(
        image_source(&json!({"type": "image_url", "image_url": "data:abc"})),
        "data:abc"
    );
    assert_eq!(
        image_source(&json!({"type": "input_image", "image_url": "file:///a.png"})),
        "file:///a.png"
    );
    assert_eq!(
        image_source(
            &json!({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QQ=="}})
        ),
        "data:image/jpeg;base64,QQ=="
    );
    assert_eq!(
        image_source(&json!({"type": "image", "source": {"type": "base64", "data": "QQ=="}})),
        "data:image/png;base64,QQ=="
    );
    assert_image_sources();
    assert_image_part_detection();
}

fn assert_image_sources() {
    assert_eq!(
        image_source(&json!({"type": "image", "source": {"type": "url", "url": "http://u"}})),
        "http://u"
    );
    assert_eq!(
        image_source(&json!({"type": "image", "source": {"path": "/p.png"}})),
        "/p.png"
    );
    assert_eq!(image_source(&json!({"type": "image"})), "");
}

fn assert_image_part_detection() {
    assert!(is_image_part(&json!({"type": "input_image"})));
    assert!(!is_image_part(&json!({"type": "text"})));
}

#[test]
fn only_markers_after_vision_start_are_images() {
    let (pad, start) = (9, 8);
    let ids = [1, start, pad, 7, pad, 2, start, pad, 3];
    let out = expand_image_pads(&ids, pad, start, &[50, 51], &[3, 2]).unwrap();
    assert_eq!(out, vec![1, 8, 9, 9, 9, 7, 50, 51, 2, 8, 9, 9, 3]);
    // More markers than images: the surplus marker stays plain text (as in the Original).
    assert_eq!(
        expand_image_pads(&ids, pad, start, &[50], &[3]).unwrap(),
        vec![1, 8, 9, 9, 9, 7, 50, 2, 8, 50, 3]
    );
    // More images than markers is the error.
    assert_eq!(
        expand_image_pads(&ids, pad, start, &[50], &[1, 1, 1]).unwrap_err(),
        "the prompt and its images do not match"
    );
}

#[test]
fn native_formats_pass_through() {
    assert!(is_native_image_format(&[0xFF, 0xD8, 0xFF, 0xE0]));
    assert!(is_native_image_format(b"\x89PNG\r\n\x1a\nrest"));
    assert!(is_native_image_format(b"BM...."));
    assert!(is_native_image_format(b"GIF89a.."));
    assert!(!is_native_image_format(b"RIFF....WEBP"));
    assert!(!is_native_image_format(b""));
}

#[test]
fn base64_matches_pythons_lenient_decoder() {
    assert_eq!(b64decode("QQ==").unwrap(), b"A");
    assert_eq!(b64decode("QUI=").unwrap(), b"AB");
    assert_eq!(b64decode("QUJD").unwrap(), b"ABC");
    assert_eq!(b64decode("QU\nJD").unwrap(), b"ABC");
    assert_eq!(b64decode("").unwrap(), b"");
    assert_eq!(b64decode("QQ").unwrap_err(), "Incorrect padding");
    assert!(
        b64decode("Q")
            .unwrap_err()
            .contains("1 more than a multiple of 4")
    );
}
