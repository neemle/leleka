//! Moved out of the parent module by STRA-338: impl Rng, fn f16_bits, fn upload, fn download, fn f32s, fn open ....

#[allow(unused_imports)]
use super::*;

impl Rng {
    pub(super) fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    /// A standard-normal-ish value (sum of twelve uniforms).
    pub(super) fn normal(&mut self) -> f32 {
        (0..12)
            .map(|_| (self.next() >> 8) as f32 / 16_777_216.0)
            .sum::<f32>()
            - 6.0
    }
}

/// binary32 -> binary16 bits, round to nearest even (the smokes only use values well inside the normal range).
pub(super) fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    if exponent <= 0 {
        return sign;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let mut half = ((exponent as u32) << 10) | (mantissa >> 13);
    let round = mantissa & 0x1fff;
    if round > 0x1000 || (round == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

pub(super) fn upload<'c>(ctx: &'c Context<'c>, bytes: &[u8]) -> DeviceBuffer<'c> {
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().max(16), 0);
    let mut b = ctx.allocate(padded.len()).unwrap();
    b.copy_from(&padded).unwrap();
    b
}
pub(super) fn download(b: &DeviceBuffer<'_>, len: usize) -> Vec<u8> {
    let mut all = vec![0u8; b.len()];
    b.copy_to(&mut all).unwrap();
    all.truncate(len);
    all
}
pub(super) fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
pub(super) fn open<'c>(ctx: &'c Context<'c>, program: Program) -> ClosedKernels<'c> {
    ClosedKernels::open(ctx, program).unwrap_or_else(|e| {
        panic!(
            "{} open failed ({e}); TODO-ROOT: build PTX and freeze the pin",
            program.name()
        )
    })
}

pub(super) fn zero_kv<'c>(ctx: &'c Context<'c>) -> DeviceBuffer<'c> {
    upload(ctx, &vec![0u8; 256 * 1024])
}

pub(super) fn json_bytes(v: &serde_json::Value) -> Vec<u8> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u8)
        .collect()
}
pub(super) fn json_f32(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}
