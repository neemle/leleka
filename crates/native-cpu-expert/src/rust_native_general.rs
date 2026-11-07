//! Original native_fmt, quantization and env-selected grouped dispatch.
//! Fixed initialized owned activation bytes mirror the Original pool banks.
use super::rust_ggml::{Kind, NativeFormat};
use super::rust_kq::Q8One;
use super::rust_types::{Q8K, Q8Zero};
use super::{Error, Result};
// Bounds: NativeActivation is `repr(C, align(64))` with `bytes` at offset 0, so the Q8K/Q8Zero/Q8One/u16/f32 views of
// `raw()` are aligned; quantize() guarantees activation_bytes(n) <= BYTES and check(kind, n) pins `self.n == n` and
// the encoding class, so every `from_raw_parts(.., n/block)` stays inside the array. Weight extents come from
// NativeFormat::validate() (recomputed geometry) plus `blob.len() == f.bytes`, `r1 <= rows`, and
// `out[t].len() == rows`. Gate: avx2_ok().
#[repr(C, align(64))]
pub struct NativeActivation<const BYTES: usize = 4096> {
    bytes: [u8; BYTES],
    pub(super) n: usize,
    kind: Kind,
}

#[cfg(test)]
mod tests;

mod admission;
#[allow(unused_imports)]
use admission::{
    admit_activations, batch_shaped, down_shaped, gu_shaped, iq512_lacks_dq, q2_shaped, require_avx2, require_iq_cpu,
    require_q2_cpu, rows_fit,
};
mod typed_dots;
#[allow(unused_imports)]
use typed_dots::{
    dot_iq, dot_kq, gate_bytes, raw_views, store_column, store_silu_column, typed_blocks, typed_blocks_of, up_bytes,
};
mod impl_default_for_nativeactivation;
#[allow(unused_imports)]
pub(super) use impl_default_for_nativeactivation::group_dot;
#[allow(unused_imports)]
pub(super) use impl_default_for_nativeactivation::group_dot_bytes;
#[allow(unused_imports)]
use impl_default_for_nativeactivation::group_dot_policy;
#[allow(unused_imports)]
pub(super) use impl_default_for_nativeactivation::gu_multi_route;
#[allow(unused_imports)]
pub use impl_default_for_nativeactivation::native_down_rows;
#[allow(unused_imports)]
pub use impl_default_for_nativeactivation::native_gu_rows;
mod group_dot_bytes_policy_fn;
#[allow(unused_imports)]
use group_dot_bytes_policy_fn::group_dot_bytes_policy;
#[allow(unused_imports)]
pub use group_dot_bytes_policy_fn::iq_gu_rows;
#[allow(unused_imports)]
pub use group_dot_bytes_policy_fn::iq_rows;
#[allow(unused_imports)]
pub use group_dot_bytes_policy_fn::kq_rows;
mod iq4nl_rows_fn;
#[allow(unused_imports)]
pub use iq4nl_rows_fn::cpu_avx2_ok;
#[allow(unused_imports)]
pub use iq4nl_rows_fn::cpu_avx512_ok;
#[allow(unused_imports)]
pub use iq4nl_rows_fn::iq_supported;
#[allow(unused_imports)]
pub use iq4nl_rows_fn::iq4nl_rows;
#[allow(unused_imports)]
pub use iq4nl_rows_fn::kq_gu_rows;
#[allow(unused_imports)]
pub use iq4nl_rows_fn::kq_supported;
#[allow(unused_imports)]
pub use iq4nl_rows_fn::native_experts_available;
#[allow(unused_imports)]
pub use iq4nl_rows_fn::q2_rows;
