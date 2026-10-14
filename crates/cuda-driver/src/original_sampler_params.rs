//! `strata::kernels::SamplerParams` (include/strata/kernels/sampler.hpp): the 64-byte parameter
//! blob every Original sampler kernel takes by value, and the request-boundary clamps of
//! generate.cpp. Pure data and arithmetic; no CUDA.
use crate::{Error, Result};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerParams {
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub temperature: f32,
    pub min_keep: i32,
    pub penalty_last_n: i32,
    pub penalty_repeat: f32,
    pub penalty_freq: f32,
    pub penalty_present: f32,
    padding: u32,
    pub seed: u64,
    pub counter: u64,
    pub greedy: bool,
    tail: [u8; 7],
}
const _: () = assert!(
    std::mem::size_of::<SamplerParams>() == 64 && std::mem::align_of::<SamplerParams>() == 8
);
impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            temperature: 1.0,
            min_keep: 1,
            penalty_last_n: 0,
            penalty_repeat: 1.0,
            penalty_freq: 0.0,
            penalty_present: 0.0,
            padding: 0,
            seed: 0,
            counter: 0,
            greedy: false,
            tail: [0; 7],
        }
    }
}
impl SamplerParams {
    pub fn validate(&self) -> Result<()> {
        if ![
            self.top_p,
            self.min_p,
            self.temperature,
            self.penalty_repeat,
            self.penalty_freq,
            self.penalty_present,
        ]
        .iter()
        .all(|v| v.is_finite())
            || self.top_p < 0.0
            || self.top_p > 1.0
            || self.top_k < 0
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// Original serve clamps request fields before staging; no seed synthesis here.
    pub fn for_request(mut self) -> Result<Self> {
        self.validate()?;
        self.min_p = self.min_p.clamp(0.0, 1.0);
        self.penalty_last_n = self.penalty_last_n.max(0);
        self.greedy = self.temperature <= 0.0;
        Ok(self)
    }
    pub(crate) fn bytes(self) -> [u8; 64] {
        let mut b = [0; 64];
        b[0..4].copy_from_slice(&self.top_k.to_le_bytes());
        b[4..8].copy_from_slice(&self.top_p.to_le_bytes());
        b[8..12].copy_from_slice(&self.min_p.to_le_bytes());
        b[12..16].copy_from_slice(&self.temperature.to_le_bytes());
        b[16..20].copy_from_slice(&self.min_keep.to_le_bytes());
        b[20..24].copy_from_slice(&self.penalty_last_n.to_le_bytes());
        b[24..28].copy_from_slice(&self.penalty_repeat.to_le_bytes());
        b[28..32].copy_from_slice(&self.penalty_freq.to_le_bytes());
        b[32..36].copy_from_slice(&self.penalty_present.to_le_bytes());
        b[40..48].copy_from_slice(&self.seed.to_le_bytes());
        b[48..56].copy_from_slice(&self.counter.to_le_bytes());
        b[56] = u8::from(self.greedy);
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../../sampler-ref/tests/fixtures/sampler_oracle.json"))
            .expect("oracle fixture")
    }
    fn f(v: &Value, k: &str) -> f32 {
        f32::from_bits(v[k].as_u64().unwrap() as u32)
    }
    fn params(v: &Value) -> SamplerParams {
        SamplerParams {
            top_k: v["top_k"].as_i64().unwrap() as i32,
            top_p: f(v, "top_p"),
            min_p: f(v, "min_p"),
            temperature: f(v, "temperature"),
            min_keep: v["min_keep"].as_i64().unwrap() as i32,
            penalty_last_n: v["penalty_last_n"].as_i64().unwrap() as i32,
            penalty_repeat: f(v, "penalty_repeat"),
            penalty_freq: f(v, "penalty_freq"),
            penalty_present: f(v, "penalty_present"),
            seed: v["seed"].as_u64().unwrap(),
            counter: v["counter"].as_u64().unwrap(),
            greedy: v["greedy"].as_bool().unwrap(),
            ..SamplerParams::default()
        }
    }

    /// The bytes the Rust struct hands to cuLaunchKernel are the bytes the Original C++ struct
    /// has: same size, alignment, field offsets, zero padding (fixture from the Original header).
    #[test]
    fn parameter_blob_is_byte_identical_to_the_original_struct() {
        let abi = &fixture()["abi"];
        assert_eq!(abi["size"].as_u64(), Some(std::mem::size_of::<SamplerParams>() as u64));
        assert_eq!(abi["align"].as_u64(), Some(std::mem::align_of::<SamplerParams>() as u64));
        let samples = abi["samples"].as_array().unwrap();
        assert!(samples.len() >= 12);
        for sample in samples {
            let want: Vec<u8> = sample["bytes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(params(&sample["params"]).bytes().to_vec(), want);
        }
        let p = params(&samples[3]["params"]);
        let b = p.bytes();
        assert_eq!(u64::from_le_bytes(b[40..48].try_into().unwrap()), p.seed);
        assert_eq!(b[56], u8::from(p.greedy));
    }

    #[test]
    fn defaults_are_the_original_member_initialisers() {
        let d = SamplerParams::default();
        assert_eq!((d.top_k, d.top_p, d.min_p, d.temperature, d.min_keep), (20, 0.95, 0.0, 1.0, 1));
        assert_eq!((d.penalty_last_n, d.penalty_repeat, d.penalty_freq, d.penalty_present), (0, 1.0, 0.0, 0.0));
        assert_eq!((d.seed, d.counter, d.greedy), (0, 0, false));
        // the first fixture sample is the Original's default-constructed struct
        let first = &fixture()["abi"]["samples"][0]["params"];
        assert_eq!(params(first), SamplerParams { ..d });
    }

    #[test]
    fn request_boundary_clamps_follow_generate_cpp() {
        let mut p = SamplerParams::default();
        p.min_p = 7.0;
        p.penalty_last_n = -3;
        p.temperature = 0.0;
        let r = p.for_request().unwrap();
        assert_eq!((r.min_p, r.penalty_last_n, r.greedy), (1.0, 0, true));
        p.temperature = 0.5;
        assert!(!p.for_request().unwrap().greedy);
        // Python emits top_p=0.0 and the kernel keeps min_keep tokens: it is not an error
        p.top_p = 0.0;
        assert!(p.for_request().is_ok());
        p.top_p = f32::NAN;
        assert!(p.validate().is_err());
        p.top_p = 0.9;
        p.temperature = f32::INFINITY;
        assert!(p.validate().is_err());
    }
}
