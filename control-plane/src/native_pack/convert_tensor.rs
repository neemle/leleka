//! Moved out of the parent module by STRA-338: fn convert_tensor, fn native_ple_key.

#[allow(unused_imports)]
use super::*;

/// The pack form of one tensor the engine reads from `dense.bin` when it is stored otherwise. Mirrors
/// `tools/iq_pack.py::convert` for every source kind: same accept/reject decision, same bytes, same record.
#[allow(clippy::too_many_arguments)]
pub(super) fn convert_tensor(
    input: &mut File,
    shard: &Shard,
    tensor: &gguf::TensorInfo,
    target: u32,
    compat_bf16: bool,
    dense: &mut File,
) -> Result<Converted> {
    let src = tensor.kind;
    let src_lower = kind_name(src).to_ascii_lowercase();
    let float_source = matches!(src, 0 | 1 | 30);
    let need_compat = |what: &str| -> Result<()> {
        if compat_bf16 {
            Ok(())
        } else {
            Err(format!(
                "{}: stored as {what} but the engine reads {}; use --compat-bf16",
                tensor.name,
                kind_name(target)
            )
            .into())
        }
    };
    let mut digest = Sha256::new();
    let mut written = 0u64;
    let mut write = |dense: &mut File, bytes: &[u8]| -> std::result::Result<(), String> {
        dense.write_all(bytes).map_err(|e| e.to_string())?;
        written += bytes.len() as u64;
        Ok(())
    };
    let mut out = Vec::new();
    match target {
        30 => {
            // F32 whose values are all exactly BF16 (low 16 bits zero): the exact path, whole tensor or nothing.
            let all_bf16 = src == 0 && {
                let mut all = true;
                stream_f32(input, shard, tensor, |_, values| {
                    all &= values_of(values).all(|v| v.to_bits() & 0xffff == 0);
                    Ok(())
                })?;
                all
            };
            if all_bf16 {
                stream_f32(input, shard, tensor, |raw, values| {
                    digest.update(raw);
                    out.clear();
                    for v in values_of(values) {
                        if !v.is_finite() {
                            return Err(format!(
                                "{} is F32 with non-finite values; refused rather than converted",
                                tensor.name
                            ));
                        }
                        out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                    }
                    write(dense, &out)
                })?;
                return Ok(Converted {
                    index_kind: 4,
                    written,
                    dst: written,
                    record: Some((
                        "f32->bf16: the values are BF16's (low 16 bits zero)".to_owned(),
                        true,
                        0.0,
                    )),
                    source_sha256: hex::encode(digest.finalize()),
                });
            }
            need_compat(if src == 0 {
                "F32 with values that are not BF16"
            } else {
                kind_name(src)
            })?;
            let mut stats = Error64::new();
            stream_f32(input, shard, tensor, |raw, values| {
                digest.update(raw);
                out.clear();
                for v in values_of(values) {
                    if !v.is_finite() {
                        return Err(format!(
                            "{}: cannot convert non-finite weights to BF16",
                            tensor.name
                        ));
                    }
                    let bits = bf16_round_nearest_even(v);
                    let back = f32::from_bits(u32::from(bits) << 16);
                    if back.is_infinite() {
                        // iq_pack.py writes the infinity and records max_abs_err=inf; a pack must not carry it.
                        return Err(format!(
                            "{}: a value rounds beyond BF16's range, which the engine reads it as",
                            tensor.name
                        ));
                    }
                    stats.note(back, v);
                    out.extend_from_slice(&bits.to_le_bytes());
                }
                write(dense, &out)
            })?;
            let method = if float_source {
                format!("{src_lower}->bf16 round-to-nearest-even (--compat-bf16)")
            } else {
                "dequantize->bf16 round-to-nearest-even (--compat-bf16)".to_owned()
            };
            Ok(Converted {
                index_kind: 4,
                written,
                dst: written,
                record: Some((method, stats.exact, stats.max_abs_err)),
                source_sha256: hex::encode(digest.finalize()),
            })
        }
        1 => {
            // The PLE conv kernel reads F16. F32 goes in as index kind 3 (the loader narrows it); anything else
            // is narrowed here, which only --compat-bf16 allows.
            if src != 0 {
                need_compat(kind_name(src))?;
            }
            let mut stats = Error64::new();
            stream_f32(input, shard, tensor, |raw, values| {
                digest.update(raw);
                out.clear();
                for v in values_of(values) {
                    if !v.is_finite() {
                        return Err(format!(
                            "{}: cannot convert non-finite weights to F16",
                            tensor.name
                        ));
                    }
                    let half = kar_codec::f32_to_f16_bits(v);
                    let back = kar_codec::f16_bits_to_f32(half);
                    if !back.is_finite() {
                        return Err(format!(
                            "{}: a value is beyond F16's range, which the engine reads it as",
                            tensor.name
                        ));
                    }
                    stats.note(back, v);
                    if src == 0 {
                        // Index kind 3 stores F32; the existing loader narrows it.
                        out.extend_from_slice(&v.to_le_bytes());
                    } else {
                        out.extend_from_slice(&half.to_le_bytes());
                    }
                }
                write(dense, &out)
            })?;
            let (index_kind, dst, method) = if src == 0 {
                (
                    3,
                    written / 2,
                    "f32->f16 by the loader (index kind 3, round-to-nearest-even)".to_owned(),
                )
            } else {
                (
                    5,
                    written,
                    format!("{src_lower}->f16 round-to-nearest-even (--compat-bf16)"),
                )
            };
            Ok(Converted {
                index_kind,
                written,
                dst,
                record: Some((method, stats.exact, stats.max_abs_err)),
                source_sha256: hex::encode(digest.finalize()),
            })
        }
        0 => {
            if !float_source {
                need_compat(kind_name(src))?;
            }
            stream_f32(input, shard, tensor, |raw, values| {
                digest.update(raw);
                if src != 1 {
                    return write(dense, values);
                }
                // F16 -> F32 as numpy/IEEE conversion does it: a signaling NaN comes out quiet.
                out.clear();
                for v in values_of(values) {
                    let bits = v.to_bits();
                    out.extend_from_slice(
                        &(if v.is_nan() { bits | 0x0040_0000 } else { bits }).to_le_bytes(),
                    );
                }
                write(dense, &out)
            })?;
            Ok(Converted {
                index_kind: 2,
                written,
                dst: written,
                record: Some((format!("{src_lower}->f32 widening"), true, 0.0)),
                source_sha256: hex::encode(digest.finalize()),
            })
        }
        _ => Err("unsupported native pack conversion target".into()),
    }
}

/// `iq_pack.py` `NATIVE_PLE_KEY`: the PLE key encodings left in the GGUF for the engine's native PLE key (Q8_0, Q2_0, and since
/// Strata 0.1.50 IQ3_XXS and IQ4_XS, #381). Another quantized key takes the BF16 path (`--compat-bf16`).
pub(super) fn native_ple_key(kind: u32) -> bool {
    matches!(kind, 8 | 42 | 18 | 23)
}
