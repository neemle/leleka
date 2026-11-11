//! Original native_fmt, quantization and env-selected grouped dispatch.
//! Fixed initialized owned activation bytes mirror the Original pool banks.
use super::rust_ggml::{Kind, NativeFormat};
use super::rust_kq::Q8One;
use super::rust_types::{Q8K, Q8Zero};
use super::{Error, Result};
// Bounds: NativeActivation is `repr(C, align(64))` with `bytes` at offset 0, so the Q8K/Q8Zero/Q8One/u16/f32 views of
// `raw()` are aligned; quantize() guarantees activation_bytes(n) <= BYTES and check(kind, n) pins `self.n == n` and the
// encoding class, so every `from_raw_parts(.., n/block)` stays inside the array. Weight extents come from
// NativeFormat::validate() (recomputed geometry) plus `blob.len() == f.bytes`, `r1 <= rows`, and `out[t].len() ==
// rows`. Gate: avx2_ok().
#[repr(C, align(64))]
pub struct NativeActivation<const BYTES: usize = 4096> {
    bytes: [u8; BYTES],
    pub(super) n: usize,
    kind: Kind,
}

#[cfg(test)]
mod tests;

mod native_activation_quantize;
#[allow(unused_imports)]
pub(super) use native_activation_quantize::group_dot;
#[allow(unused_imports)]
pub(super) use native_activation_quantize::group_dot_bytes;
#[allow(unused_imports)]
use native_activation_quantize::group_dot_policy;
#[allow(unused_imports)]
pub(super) use native_activation_quantize::gu_multi_route;
#[allow(unused_imports)]
pub use native_activation_quantize::native_down_rows;
#[allow(unused_imports)]
pub use native_activation_quantize::native_gu_rows;
mod group_dot_bytes_policy;
#[allow(unused_imports)]
use group_dot_bytes_policy::group_dot_bytes_policy;
#[allow(unused_imports)]
pub use group_dot_bytes_policy::iq_gu_rows;
#[allow(unused_imports)]
pub use group_dot_bytes_policy::iq_rows;
#[allow(unused_imports)]
pub use group_dot_bytes_policy::kq_rows;
#[allow(unused_imports)]
pub(super) use group_dot_bytes_policy::{DotPolicy, DotRoute, EncodedRow};
#[allow(unused_imports)]
pub use group_dot_bytes_policy::{EncodedRows, GateUpBlob};
#[allow(unused_imports)]
use group_dot_bytes_policy::{check_gu, check_rows, check_weights, kq_dot, store, typed};
mod iq4nl_rows;
#[allow(unused_imports)]
pub use iq4nl_rows::cpu_avx2_ok;
#[allow(unused_imports)]
pub use iq4nl_rows::cpu_avx512_ok;
#[allow(unused_imports)]
pub use iq4nl_rows::iq_supported;
#[allow(unused_imports)]
pub use iq4nl_rows::iq4nl_rows;
#[allow(unused_imports)]
pub use iq4nl_rows::kq_gu_rows;
#[allow(unused_imports)]
pub use iq4nl_rows::kq_supported;
#[allow(unused_imports)]
pub use iq4nl_rows::native_experts_available;
#[allow(unused_imports)]
pub use iq4nl_rows::q2_rows;
