//! The grouped multiply of Q8_0 routed experts (a bank built from expert weight files): its sealed module and the
//! process switch that makes the grouped bank load it. Off unless such a bank is attached, so a model served from its
//! GGUF experts loads and charges exactly what it did.

use super::{Error, Result};
use std::sync::atomic::{AtomicBool, Ordering};

const IMAGE: &[u8] = include_bytes!("../../../mmq_original_group_q8.ptx");
/// Length with the terminal NUL, and SHA-256 of the text, of the nvcc 13.2 sm_120 build.
const SEAL: (usize, &str) = (2072567, "b0254d1d5de6a13c7a360972d1229a36c99c054ea629c66445f8a4196d6798c1");

static SERVED: AtomicBool = AtomicBool::new(false);

/// Grouped banks built after this call also serve Q8_0 routed experts.
pub fn serve_q8_routed_experts() {
    SERVED.store(true, Ordering::Release);
}

pub(super) fn served() -> bool {
    SERVED.load(Ordering::Acquire)
}

pub(super) fn image() -> Result<&'static [u8]> {
    let body = &IMAGE[..IMAGE.len().saturating_sub(1)];
    let digest: String = crate::qwen_ffi::sha256(body).iter().map(|b| format!("{b:02x}")).collect();
    if IMAGE.len() != SEAL.0 || IMAGE.last() != Some(&0) || digest != SEAL.1 {
        return Err(Error::InvalidDriverValue("Original MMQ Q8 group asset digest"));
    }
    Ok(IMAGE)
}
