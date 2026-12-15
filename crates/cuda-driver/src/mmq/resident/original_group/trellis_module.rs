//! The sealed module of the grouped multiply of trellis routed experts (weight files served as their codes).
//! A group bank loads it only when its workspace was told to serve them, so every other model loads and charges
//! exactly what it did. Source: `mmq_original_group_trellis.cu`.

use super::{Error, Result};

const IMAGE: &[u8] = include_bytes!("../../../mmq_original_group_trellis.ptx");
/// Length with the terminal NUL, and SHA-256 of the text, of the nvcc 13.2 sm_120 build.
const SEAL: (usize, &str) = (2779106, "57e7a7b7a0fb29c17ac832846c1f9afda480cd784182a9668ee83236ab3c6252");

pub(super) fn image() -> Result<&'static [u8]> {
    let body = &IMAGE[..IMAGE.len().saturating_sub(1)];
    let digest: String = crate::qwen_ffi::sha256(body).iter().map(|b| format!("{b:02x}")).collect();
    if IMAGE.len() != SEAL.0 || IMAGE.last() != Some(&0) || digest != SEAL.1 {
        return Err(Error::InvalidDriverValue("Original MMQ trellis group asset digest"));
    }
    Ok(IMAGE)
}

#[cfg(test)]
mod tests {
    use leleka_model_format::qwen4exp::trellis_levels;

    /// The device table of `trellis_decode.cuh` is the table of the CPU decoder, four levels to a little-endian word.
    #[test]
    fn the_device_table_is_the_table_of_the_cpu_decoder() {
        let source = include_str!("../../../trellis_decode.cuh");
        let table = source.split_once("trellis_level_words[TRELLIS_TABLE_WORDS] = {").expect("the table").1;
        let words = table.split_once("};").expect("the end of the table").0;
        let bytes: Vec<u8> = words
            .split(',')
            .filter_map(|word| word.trim().strip_prefix("0x")?.strip_suffix('u'))
            .flat_map(|hex| u32::from_str_radix(hex, 16).expect("a word").to_le_bytes())
            .collect();
        assert_eq!(bytes, trellis_levels().map(|level| level as u8));
    }
}
