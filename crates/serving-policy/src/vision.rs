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
        let (n, nx, ny, width) = sve1_header(header, n_embd).ok_or_else(bad)?;
        at += 20;
        let count = usize::try_from(i64::from(n) * i64::from(width)).map_err(|_| bad())?;
        let Some(data) = bytes.get(at..at + count * 4) else {
            return Err("short embeddings file".to_owned());
        };
        let offset = out.rows.len();
        out.rows
            .extend(data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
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

/// `(n, nx, ny, width)` of a valid strata-vision record header.
fn sve1_header(header: &[u8], n_embd: i64) -> Option<(i32, i32, i32, i32)> {
    let word = |i: usize| i32::from_le_bytes(header[4 * i..4 * i + 4].try_into().expect("4 bytes"));
    let (magic, n, nx, ny, width) = (word(0), word(1), word(2), word(3), word(4));
    let valid = magic == SVE1_MAGIC
        && n >= 1
        && nx >= 1
        && ny >= 1
        && i64::from(nx) * i64::from(ny) == i64::from(n)
        && i64::from(width) == n_embd;
    valid.then_some((n, nx, ny, width))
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
    let mut walk = Walk {
        ids,
        embeddings,
        n_embd,
        image_pad,
        table: identity_table(cells),
        row_offset: vec![None; ids.len()],
        keys: Vec::new(),
        p: 0,
        i: 0,
        k: 0,
    };
    while walk.i < n {
        walk.step()?;
    }
    walk.finish(cells)
}

/// The walk over the prompt: the cell `i`, the next text position `p` and the number of images seen `k`.
struct Walk<'a> {
    ids: &'a [i64],
    embeddings: &'a Embeddings,
    n_embd: i64,
    image_pad: i64,
    table: Vec<[i32; 3]>,
    row_offset: Vec<Option<usize>>,
    keys: Vec<ImageKey>,
    p: i64,
    i: i64,
    k: usize,
}

impl Walk<'_> {
    /// The end checks, then the positions of the cells past the prompt.
    fn finish(mut self, cells: usize) -> Result<Positions, String> {
        let (ids, n, p) = (self.ids, self.ids.len() as i64, self.p);
        if self.k != self.embeddings.images.len() {
            return Err("the embeddings file has more images than the prompt".into());
        }
        if n > 0 && ids[(n - 1) as usize] == self.image_pad {
            return Err("the prompt cannot end in an image".into());
        }
        for c in n..cells as i64 {
            put_position(&mut self.table, c, p + (c - n), p + (c - n), p + (c - n))?;
        }
        Ok(Positions {
            table: self.table,
            row_offset: self.row_offset,
            images: self.keys,
        })
    }

    /// Places the text token or the whole image at the current cell.
    fn step(&mut self) -> Result<(), String> {
        let (i, p) = (self.i, self.p);
        if self.ids[i as usize] != self.image_pad {
            put_position(&mut self.table, i, p, p, p)?;
            self.p += 1;
            self.i += 1;
            return Ok(());
        }
        let Some(image) = self.embeddings.images.get(self.k) else {
            return Err("the prompt has more images than the embeddings file".into());
        };
        self.k += 1;
        self.keys.push(image_key(self.embeddings, image, i, self.n_embd)?);
        check_pad_rows(self.ids, image, i, self.k, self.image_pad)?;
        for j in 0..image.n {
            let (y, x) = (j / image.nx, j % image.nx);
            put_position(&mut self.table, i + j, p, p + y, p + x)?;
            self.row_offset[(i + j) as usize] = Some(image.offset + (j * self.n_embd) as usize);
        }
        self.i += image.n;
        self.p += image.nx.max(image.ny);
        Ok(())
    }
}

fn put_position(table: &mut [[i32; 3]], c: i64, t: i64, h: i64, w: i64) -> Result<(), String> {
    let slot = usize::try_from(c)
        .ok()
        .and_then(|c| table.get_mut(c))
        .ok_or_else(|| "the prompt is longer than the position table".to_owned())?;
    *slot = [t as i32, h as i32, w as i32];
    Ok(())
}

/// The key of the picture starting at prompt cell `start`: a hash of its grid and its embedding floats.
fn image_key(embeddings: &Embeddings, image: &Image, start: i64, n_embd: i64) -> Result<ImageKey, String> {
    let grid: Vec<u8> = [image.n, image.nx, image.ny]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut hash = fnv1a(&grid, FNV_OFFSET);
    let count = usize::try_from(image.n * n_embd).map_err(|_| "bad image size".to_owned())?;
    let floats: Vec<u8> = embeddings.rows[image.offset..image.offset + count]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    hash = fnv1a(&floats, hash);
    Ok(ImageKey { start, hash })
}

/// The `image.n` cells from `i` on must all be `<|image_pad|>`; `k` numbers the image in messages.
fn check_pad_rows(ids: &[i64], image: &Image, i: i64, k: usize, image_pad: i64) -> Result<(), String> {
    for j in 0..image.n {
        if i + j >= ids.len() as i64 || ids[(i + j) as usize] != image_pad {
            return Err(format!("image {k} has {} rows but fewer <|image_pad|> tokens", image.n));
        }
    }
    Ok(())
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
            let media = get("media_type").and_then(Value::as_str).unwrap_or("image/png");
            return format!("data:{media};base64,{}", text(get("data")));
        }
        let url = text(get("url"));
        return if url.is_empty() { text(get("path")) } else { url };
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
    let mut decoder = B64Decoder {
        out: Vec::with_capacity(text.len() / 4 * 3),
        quad: 0,
        left: 0,
    };
    let mut pads = 0u8;
    for byte in text.bytes() {
        if byte > 0x7f || matches!(byte, b'\r' | b'\n' | b' ') {
            continue;
        }
        if byte == b'=' {
            pads += 1;
            if decoder.quad >= 2 && decoder.quad + pads >= 4 {
                return Ok(decoder.out); // a complete pad sequence: no more input is read
            }
            continue;
        }
        let Some(v) = b64_value(byte) else { continue };
        pads = 0;
        decoder.push(v);
    }
    decoder.finish()
}

fn b64_value(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// The decoded bytes, the position in the current group of four characters and the carried bits.
struct B64Decoder {
    out: Vec<u8>,
    quad: u8,
    left: u8,
}

impl B64Decoder {
    fn push(&mut self, v: u8) {
        match self.quad {
            0 => {
                self.quad = 1;
                self.left = v;
            }
            1 => {
                self.quad = 2;
                self.out.push((self.left << 2) | (v >> 4));
                self.left = v & 0x0f;
            }
            2 => {
                self.quad = 3;
                self.out.push((self.left << 4) | (v >> 2));
                self.left = v & 0x03;
            }
            _ => {
                self.quad = 0;
                self.out.push((self.left << 6) | v);
                self.left = 0;
            }
        }
    }

    fn finish(self) -> Result<Vec<u8>, String> {
        match self.quad {
            0 => Ok(self.out),
            1 => Err(format!(
                "Invalid base64-encoded string: number of data characters ({}) cannot be 1 more than a multiple of 4",
                self.out.len() / 3 * 4 + 1
            )),
            _ => Err("Incorrect padding".into()),
        }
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
mod tests;
