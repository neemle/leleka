//! The methods of `MtpDecoder` that run a window: the batched window (with its plan), the scalar window and the
//! draft warm-up. Separate from `mtp_decode`, which holds the decoder itself.

#[allow(unused_imports)]
use super::*;

mod batched_window_plan;
mod batched_window;
mod draft_warm_and_window;
mod scalar_window;
