//! The sealed module of the grouped multiply of Q8_0 routed experts (a bank built from expert weight files). A group
//! bank loads it only when its workspace was told to serve them, so a model served from its GGUF experts loads and
//! charges exactly what it did.

use super::{Error, Result};

const IMAGE: &[u8] = include_bytes!("../../../mmq_original_group_q8.ptx");
/// Length with the terminal NUL, and SHA-256 of the text, of the nvcc 13.2 sm_120 build.
const SEAL: (usize, &str) = (2072567, "b0254d1d5de6a13c7a360972d1229a36c99c054ea629c66445f8a4196d6798c1");

pub(super) fn image() -> Result<&'static [u8]> {
    let body = &IMAGE[..IMAGE.len().saturating_sub(1)];
    let digest: String = crate::qwen_ffi::sha256(body).iter().map(|b| format!("{b:02x}")).collect();
    if IMAGE.len() != SEAL.0 || IMAGE.last() != Some(&0) || digest != SEAL.1 {
        return Err(Error::InvalidDriverValue("Original MMQ Q8 group asset digest"));
    }
    Ok(IMAGE)
}
