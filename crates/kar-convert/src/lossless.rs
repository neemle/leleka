//! The lossless arm, measured: every expert's reference code plane coded on its own (static rANS), decoded again, and
//! the file rebuilt from the decoded planes compared with the reference file by SHA-256. The scales stay as they are.

use std::path::Path;

use leleka_kar_codec::expert_file::{Arm, ExpertShape};
use leleka_kar_codec::rans;
use leleka_obs::time::{Clock as _, SystemClock};
use serde_json::{Value, json};

use crate::output::sha256_hex;
use crate::parallel;

/// Experts decoded one after another on one core for the single-core figure.
const SINGLE_CORE_EXPERTS: usize = 4;

/// The layout of a reference file.
#[derive(Clone, Copy)]
pub struct Layout {
    pub expert_bytes: usize,
    pub code_plane: usize,
}

struct Timed {
    packed: Vec<Vec<u8>>,
    encode_seconds: f64,
    decode_seconds: f64,
    one_core_bytes_per_second: f64,
}

fn code_and_decode(planes: &[&[u8]]) -> Result<(Timed, Vec<Vec<u8>>), String> {
    let start = SystemClock.now();
    let packed = parallel::map(planes.len(), |e| rans::compress(planes[e]));
    let encode_seconds = start.elapsed().as_secs_f64();
    let start = SystemClock.now();
    let decoded = parallel::map(planes.len(), |e| rans::decompress(&packed[e]));
    let decode_seconds = start.elapsed().as_secs_f64();
    let decoded: Vec<Vec<u8>> = decoded.into_iter().collect::<Result<_, _>>()?;
    let start = SystemClock.now();
    let mut bytes = 0usize;
    for packed in packed.iter().take(SINGLE_CORE_EXPERTS) {
        bytes += rans::decompress(packed)?.len();
    }
    let one_core_bytes_per_second = bytes as f64 / start.elapsed().as_secs_f64();
    Ok((Timed { packed, encode_seconds, decode_seconds, one_core_bytes_per_second }, decoded))
}

/// The same proof for a reference file on disk, of experts of `rows` x `cols`: codes it, decodes it and reports the
/// bytes and the SHA-256 of the file and of the decoded bytes.
pub fn check(path: &Path, rows: usize, cols: usize) -> Result<Value, String> {
    let shape = ExpertShape::new(rows, cols)?;
    let file = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let layout =
        Layout { expert_bytes: shape.stored_bytes(Arm::Reference), code_plane: shape.code_plane_bytes(Arm::Reference) };
    if file.is_empty() || file.len() % layout.expert_bytes != 0 {
        return Err(format!("{}: not whole experts of {rows} x {cols}", path.display()));
    }
    let sha256 = sha256_hex(&file);
    let mut result = measure(&file, &sha256, layout)?;
    result["file_sha256"] = json!(sha256);
    Ok(result)
}

/// Codes `file` (a whole reference file, with SHA-256 `sha256`) and proves that decoding gives it back.
pub fn measure(file: &[u8], sha256: &str, layout: Layout) -> Result<Value, String> {
    let planes: Vec<&[u8]> = file.chunks_exact(layout.expert_bytes).map(|e| &e[..layout.code_plane]).collect();
    let (timed, decoded) = code_and_decode(&planes)?;
    let mut rebuilt = Vec::with_capacity(file.len());
    for (decoded, expert) in decoded.iter().zip(file.chunks_exact(layout.expert_bytes)) {
        rebuilt.extend_from_slice(decoded);
        rebuilt.extend_from_slice(&expert[layout.code_plane..]);
    }
    let rebuilt_sha = sha256_hex(&rebuilt);
    if rebuilt_sha != sha256 {
        return Err("lossless: the decoded file differs from the reference".into());
    }
    let coded_codes: usize = timed.packed.iter().map(Vec::len).sum();
    let code_bytes = planes.len() * layout.code_plane;
    Ok(json!({
        "raw_bytes": file.len(),
        "coded_bytes": file.len() - code_bytes + coded_codes,
        "code_plane_bytes": code_bytes,
        "coded_code_plane_bytes": coded_codes,
        "encode_seconds": timed.encode_seconds,
        "decode_seconds_all_cores": timed.decode_seconds,
        "decode_bytes_per_second_one_core": timed.one_core_bytes_per_second,
        "cores": parallel::threads(),
        "decoded_sha256": rebuilt_sha,
    }))
}
