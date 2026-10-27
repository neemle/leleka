//! The image path of the Original, host side: SVE1 embedding files, the M-RoPE position table, image
//! sources, and the `<|image_pad|>` expansion of a prompt (`Service.prepare` in `serve/server.py`,
//! `GENI` handling in `src/program/generate.cpp`, `serve/frontend.py` `_image_source`/`images_of`).
//!
//! * [`parse_embeddings`] and [`build_positions`] are transcriptions of the verbatim block of
//!   `generate.cpp` (`if (geni || !mrope_identity)`), golden-tested against that block compiled on
//!   the host (`oracle/gen_vision_fixtures.cpp`).
//! * Qwen's interleaved M-RoPE gives each rotated pair a position from one of three streams (time
//!   `t`, height `h`, width `w`): text has `t = h = w`, an image's tokens share `t = p` and differ in
//!   `h = p + y`, `w = p + x`, and the text after it continues at `p + max(nx, ny)`.

use serde_json::Value;

/// `'SVE1'` little-endian: the magic of a strata-vision record.
pub const SVE1_MAGIC: i32 = 0x3145_5653;

/// Token id of `<|image_pad|>` (`qwen4exp.ple.image_token_id`).
pub const IMAGE_PAD_ID: i64 = 248_056;

/// One image of an embeddings file: `n` rows of `n_embd` floats laid out on an `nx` x `ny` grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub n: i64,
    pub nx: i64,
    pub ny: i64,
    /// Offset of its first float in [`Embeddings::rows`].
    pub offset: usize,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Embeddings {
    pub images: Vec<Image>,
    pub rows: Vec<f32>,
}

/// Parse one or more strata-vision records: `int32 'SVE1', n, nx, ny, n_embd`, then `n x n_embd`
/// `f32`s. Records are in prompt order. Error text is the engine's.
pub fn parse_embeddings(bytes: &[u8], n_embd: i64) -> Result<Embeddings, String> {
    let bad = || format!("bad embeddings file (expected strata-vision records of width {n_embd})");
    let mut out = Embeddings::default();
    let mut at = 0usize;
    while at < bytes.len() {
        let Some(header) = bytes.get(at..at + 20) else {
            return Err(bad());
        };
        let word =
            |i: usize| i32::from_le_bytes(header[4 * i..4 * i + 4].try_into().expect("4 bytes"));
        let (magic, n, nx, ny, width) = (word(0), word(1), word(2), word(3), word(4));
        if magic != SVE1_MAGIC
            || n < 1
            || nx < 1
            || ny < 1
            || i64::from(nx) * i64::from(ny) != i64::from(n)
            || i64::from(width) != n_embd
        {
            return Err(bad());
        }
        at += 20;
        let count = usize::try_from(i64::from(n) * i64::from(width)).map_err(|_| bad())?;
        let Some(data) = bytes.get(at..at + count * 4) else {
            return Err("short embeddings file".to_owned());
        };
        let offset = out.rows.len();
        out.rows.extend(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
        at += count * 4;
        out.images.push(Image {
            n: i64::from(n),
            nx: i64::from(nx),
            ny: i64::from(ny),
            offset,
        });
    }
    Ok(out)
}

/// FNV-1a (`fnv1a` in generate.cpp), continuing from `h`.
pub fn fnv1a(data: &[u8], mut h: u64) -> u64 {
    for byte in data {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

const FNV_OFFSET: u64 = 1_469_598_103_934_665_603;

/// What the request's pictures look like to the conversation cache: where each starts and a hash of
/// its grid and embeddings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageKey {
    pub start: i64,
    pub hash: u64,
}

/// The `[cells][3]` `(t, h, w)` rotary position table, the embedding row each prompt token takes
/// (`None` for ordinary tokens) and the picture keys.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Positions {
    pub table: Vec<[i32; 3]>,
    /// Offset into [`Embeddings::rows`] of the row that replaces the token's embedding.
    pub row_offset: Vec<Option<usize>>,
    pub images: Vec<ImageKey>,
}

/// The identity table of a text request: every stream is the cell index.
pub fn identity_table(cells: usize) -> Vec<[i32; 3]> {
    (0..cells)
        .map(|c| {
            let c = c as i32;
            [c, c, c]
        })
        .collect()
}

/// Positions for every cell a request can reach. `ids` are the prompt token ids with one
/// `image_pad` per image row; `cells` is the table length (`max_context + 64`).
pub fn build_positions(
    ids: &[i64],
    cells: usize,
    embeddings: &Embeddings,
    n_embd: i64,
    image_pad: i64,
) -> Result<Positions, String> {
    let n = ids.len() as i64;
    let mut table = identity_table(cells);
    let mut row_offset: Vec<Option<usize>> = vec![None; ids.len()];
    let mut keys = Vec::new();
    let put = |table: &mut Vec<[i32; 3]>, c: i64, t: i64, h: i64, w: i64| -> Result<(), String> {
        let slot = usize::try_from(c)
            .ok()
            .and_then(|c| table.get_mut(c))
            .ok_or_else(|| "the prompt is longer than the position table".to_owned())?;
        *slot = [t as i32, h as i32, w as i32];
        Ok(())
    };
    let (mut p, mut i, mut k) = (0i64, 0i64, 0usize);
    while i < n {
        if ids[i as usize] != image_pad {
            put(&mut table, i, p, p, p)?;
            p += 1;
            i += 1;
            continue;
        }
        let Some(image) = embeddings.images.get(k) else {
            return Err("the prompt has more images than the embeddings file".into());
        };
        k += 1;
        let float_bytes = |from: usize, count: usize| -> Vec<u8> {
            embeddings.rows[from..from + count]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect()
        };
        let grid: Vec<u8> = [image.n, image.nx, image.ny]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut hash = fnv1a(&grid, FNV_OFFSET);
        let count = usize::try_from(image.n * n_embd).map_err(|_| "bad image size".to_owned())?;
        hash = fnv1a(&float_bytes(image.offset, count), hash);
        keys.push(ImageKey { start: i, hash });
        for j in 0..image.n {
            if i + j >= n || ids[(i + j) as usize] != image_pad {
                return Err(format!(
                    "image {k} has {} rows but fewer <|image_pad|> tokens",
                    image.n
                ));
            }
        }
        for j in 0..image.n {
            let (y, x) = (j / image.nx, j % image.nx);
            put(&mut table, i + j, p, p + y, p + x)?;
            row_offset[(i + j) as usize] = Some(image.offset + (j * n_embd) as usize);
        }
        i += image.n;
        p += image.nx.max(image.ny);
    }
    if k != embeddings.images.len() {
        return Err("the embeddings file has more images than the prompt".into());
    }
    if n > 0 && ids[(n - 1) as usize] == image_pad {
        return Err("the prompt cannot end in an image".into());
    }
    for c in n..cells as i64 {
        put(&mut table, c, p + (c - n), p + (c - n), p + (c - n))?;
    }
    Ok(Positions {
        table,
        row_offset,
        images: keys,
    })
}

// ------------------------------------------------------------------------------------------------ sources

/// Content-part types that carry an image (`IMAGE_PARTS`).
pub const IMAGE_PARTS: [&str; 3] = ["image_url", "input_image", "image"];

pub fn is_image_part(part: &Value) -> bool {
    part.get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| IMAGE_PARTS.contains(&kind))
}

/// `_image_source`: an image part's source as one string - a `data:` URL, an http(s) URL or a local
/// path. OpenAI `{"type": "image_url", "image_url": {"url": ...}}` (or `"image_url": "..."`),
/// Responses `{"type": "input_image", "image_url": ...}`, Anthropic `{"type": "image", "source":
/// {"type": "base64", ...}}` or `{"source": {"type": "url", "url": ...}}`.
pub fn image_source(part: &Value) -> String {
    let text = |value: Option<&Value>| value.and_then(Value::as_str).unwrap_or("").to_owned();
    if part.get("type").and_then(Value::as_str) == Some("image") {
        let source = part.get("source").filter(|v| v.is_object());
        let get = |key: &str| source.and_then(|s| s.get(key));
        if get("type").and_then(Value::as_str) == Some("base64") {
            let media = get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            return format!("data:{media};base64,{}", text(get("data")));
        }
        let url = text(get("url"));
        return if url.is_empty() {
            text(get("path"))
        } else {
            url
        };
    }
    match part.get("image_url") {
        Some(Value::Object(object)) => text(object.get("url")),
        other => text(other),
    }
}

/// Python's `base64.b64decode(s)` (non-strict `binascii.a2b_base64`): characters outside the alphabet
/// (and `\r`, `\n`, space) are skipped; a complete pad sequence ends the data; what is left over
/// is an error with CPython's wording.
pub fn b64decode(text: &str) -> Result<Vec<u8>, String> {
    let value = |c: u8| -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut quad, mut left, mut pads) = (0u8, 0u8, 0u8);
    for byte in text.bytes() {
        if byte > 0x7f || matches!(byte, b'\r' | b'\n' | b' ') {
            continue;
        }
        if byte == b'=' {
            pads += 1;
            if quad >= 2 && quad + pads >= 4 {
                return Ok(out); // a complete pad sequence: no more input is read
            }
            continue;
        }
        let Some(v) = value(byte) else { continue };
        pads = 0;
        match quad {
            0 => {
                quad = 1;
                left = v;
            }
            1 => {
                quad = 2;
                out.push((left << 2) | (v >> 4));
                left = v & 0x0f;
            }
            2 => {
                quad = 3;
                out.push((left << 4) | (v >> 2));
                left = v & 0x03;
            }
            _ => {
                quad = 0;
                out.push((left << 6) | v);
                left = 0;
            }
        }
    }
    match quad {
        0 => Ok(out),
        1 => Err(format!(
            "Invalid base64-encoded string: number of data characters ({}) cannot be 1 more than a multiple of 4",
            out.len() / 3 * 4 + 1
        )),
        _ => Err("Incorrect padding".into()),
    }
}

/// `Vision.normalize` for the formats `strata-vision`'s decoder reads directly (JPEG, PNG, BMP,
/// GIF). Anything else needs an image library to convert it to PNG first.
pub fn is_native_image_format(data: &[u8]) -> bool {
    data.starts_with(&[0xFF, 0xD8, 0xFF])
        || data.starts_with(b"\x89PNG\r\n\x1a\n")
        || data.starts_with(b"BM")
        || data.starts_with(b"GIF87a")
        || data.starts_with(b"GIF89a")
}

/// `Service.prepare`'s pad expansion: one `<|image_pad|>` per image becomes `counts[k]` of them. Only
/// the markers the template writes for an image (right after `<|vision_start|>`) are images; the
/// same text inside a message is kept as `literal` plain text (the ids of the pad text tokenized
/// without special parsing).
pub fn expand_image_pads(
    ids: &[u32],
    pad: u32,
    start: u32,
    literal: &[u32],
    counts: &[usize],
) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(ids.len());
    let mut k = 0usize;
    for (j, id) in ids.iter().enumerate() {
        if *id == pad && j > 0 && ids[j - 1] == start && k < counts.len() {
            out.extend(std::iter::repeat_n(pad, counts[k]));
            k += 1;
        } else if *id == pad {
            out.extend_from_slice(literal);
        } else {
            out.push(*id);
        }
    }
    if k != counts.len() {
        return Err("the prompt and its images do not match".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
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
        let p = IMAGE_PAD_ID;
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
        let embeddings = embed(&one).unwrap();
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
        assert_eq!(
            image_source(&json!({"type": "image", "source": {"type": "url", "url": "http://u"}})),
            "http://u"
        );
        assert_eq!(
            image_source(&json!({"type": "image", "source": {"path": "/p.png"}})),
            "/p.png"
        );
        assert_eq!(image_source(&json!({"type": "image"})), "");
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
}
