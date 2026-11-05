//! The server-wide Chat settings (`POST /settings`), the run config's `sampling` block, and how
//! both are merged under a request. Port of `serve/server.py` `clean_shared_defaults`,
//! `sampling_defaults_from_config`, `Service.with_shared`, `Service.run`'s default merge and
//! the `defaults` part of `GET /props`.
//!
//! Differences from the Original, all on the safe side:
//!
//! * integers wider than `u64` (a `seed`/`max_tokens`/`top_k` Python would keep as a big int)
//!   are rejected;
//! * config `temperature` above 2 is rejected here (the Original accepts any `>= 0` in the
//!   config but the request boundary of this port caps `temperature` at 2, so a larger default
//!   could never be applied);
//! * error text mirrors the Original's for the common cases and is golden-tested.

use leleka_sampler_ref::RequestSampling;
use leleka_sampler_ref::params::py_float_repr;
use serde_json::{Map, Number, Value};

/// The keys `POST /settings` accepts (`SHARED_KEYS`).
pub const SHARED_KEYS: [&str; 7] = [
    "reasoning_effort",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "max_tokens",
    "experimental_speed_projection",
];

/// `clean_shared_defaults` output: only the keys a client set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SharedDefaults {
    pub reasoning_effort: Option<String>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub seed: Option<u64>,
    pub max_tokens: Option<u64>,
    pub experimental_speed_projection: Option<bool>,
}

/// The run config's `sampling` block (`sampling_defaults_from_config`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConfigSampling {
    pub sampling: RequestSampling,
    pub experimental_speed_projection: Option<bool>,
    /// Keys the Original names at startup and ignores.
    pub ignored: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MergedDefaults {
    pub sampling: RequestSampling,
    pub experimental_speed_projection: Option<bool>,
}

#[cfg(test)]
mod tests;

mod impl_shareddefaults;
#[allow(unused_imports)]
pub use impl_shareddefaults::*;
mod sampling_defaults_from_config;
#[allow(unused_imports)]
pub use sampling_defaults_from_config::*;
