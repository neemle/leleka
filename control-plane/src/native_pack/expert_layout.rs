//! Moved out of the parent module by STRA-338: fn expert_layout, fn kind_name, fn bf16_round_nearest_even, impl Error64, fn values_of, fn stream_f32.

#[allow(unused_imports)]
use super::*;

pub(super) fn expert_layout(shards: &[Shard]) -> Result<Layout<'_>> {
    let mut tensors = BTreeMap::new();
    let mut layers = 0u64;
    for (shard, source) in shards.iter().enumerate() {
        for tensor in &source.index.tensors {
            tensors.insert(tensor.name.as_str(), (shard, tensor));
            if expert(&tensor.name) {
                let mut parts = tensor.name.split('.');
                parts.next();
                let layer = parts.next().ok_or("expert layer absent")?.parse::<u64>()?;
                if layer > 1023 {
                    return Err("unreasonable expert layer count".into());
                }
                layers = layers.max(layer + 1);
                if !["gate", "up", "down"]
                    .iter()
                    .any(|r| tensor.name == format!("blk.{layer}.ffn_{r}_exps.weight"))
                {
                    return Err("unsupported expert role".into());
                }
            }
        }
    }
    if layers == 0 {
        return Err("native pack requires expert tensors".into());
    }
    let (_, router) = tensors
        .get("blk.0.ffn_gate_inp.weight")
        .ok_or("missing expert router")?;
    if router.dimensions.len() != 2 {
        return Err("router must have two dimensions".into());
    }
    let experts = router.dimensions[1];
    let mut offset = 0u64;
    let mut lines = Vec::new();
    let mut split_roles = false;
    let mut layer_roles = Vec::new();
    for layer in 0..layers {
        let router_name = format!("blk.{layer}.ffn_gate_inp.weight");
        let (_, router) = tensors
            .get(router_name.as_str())
            .ok_or("missing layer router")?;
        if router.dimensions.len() != 2 || router.dimensions[1] != experts {
            return Err("routers disagree on expert count".into());
        }
        let mut roles = Vec::new();
        for role in ["gate", "up", "down"] {
            let name = format!("blk.{layer}.ffn_{role}_exps.weight");
            let (shard, tensor) = *tensors.get(name.as_str()).ok_or("missing expert role")?;
            if tensor.dimensions.len() != 3
                || tensor.dimensions[2] != experts
                || !tensor.bytes.is_multiple_of(experts)
            {
                return Err("invalid expert shape".into());
            }
            roles.push((shard, tensor));
        }
        layer_roles.push([roles[0], roles[1], roles[2]]);
        let gate = roles[0].1;
        let up = roles[1].1;
        let down = roles[2].1;
        // Strata 0.1.50 `expert_layout` gives an NVFP4 expert blob a 16-byte tail {s_gate, s_up, s_down, 0} read from the
        // `blk.N.ffn_*_exps.scale` tensors and forces `experts.bin`. This packer does not write the tails, and the runtime
        // here does not read them: a pack without them would be silently wrong, so it is refused.
        if [gate, up, down].iter().any(|t| t.kind == 40) {
            return Err(format!(
                "layer {layer}: NVFP4 experts need the scale tails of tools/iq_pack.py (Strata 0.1.50), which this packer does not write"
            )
            .into());
        }
        if gate.kind != up.kind
            || gate.dimensions != up.dimensions
            || gate.dimensions[0] != down.dimensions[1]
            || gate.dimensions[1] != down.dimensions[0]
            || router.dimensions[0] != gate.dimensions[0]
        {
            return Err("expert gate/up/down geometry mismatch".into());
        }
        let blob = gate
            .bytes
            .checked_add(up.bytes)
            .and_then(|n| n.checked_add(down.bytes))
            .ok_or("expert byte count overflow")?
            / experts;
        let absolute = roles
            .iter()
            .map(|(s, t)| shards[*s].index.summary.data_start + t.offset)
            .collect::<Vec<_>>();
        let filenames = roles
            .iter()
            .map(|(s, _)| {
                if *s == 0 {
                    String::new()
                } else {
                    shards[*s]
                        .path
                        .file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .to_owned()
                }
            })
            .collect::<Vec<_>>();
        let same = filenames.iter().all(|f| f == &filenames[0]);
        split_roles |= !same;
        let column = if same {
            filenames[0].clone()
        } else {
            filenames.join(",")
        };
        let column = if column.is_empty() {
            column
        } else {
            format!(" {column}")
        };
        lines.push(format!(
            "{layer} {} {} {offset} {blob} {} {} {}{column}\n",
            gate.kind, down.kind, absolute[0], absolute[1], absolute[2]
        ));
        offset = blob
            .checked_mul(experts)
            .and_then(|n| offset.checked_add(n))
            .ok_or("expert arena overflow")?;
    }
    let name = shards[0].path.file_name().unwrap().to_str().unwrap();
    let header = if split_roles {
        format!(
            "# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard | gate,up,down] (n_expert {experts}, total {offset}; absolute offsets in {name}, or in the named shard beside it - per role where the column is gate,up,down)\n"
        )
    } else {
        format!(
            "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert {experts}, total {offset}; absolute offsets in {name}, or in the named shard beside it)\n"
        )
    };
    Ok(Layout {
        text: header + &lines.concat(),
        n_expert: experts,
        total: offset,
        layers: layer_roles,
    })
}

/// GGML type names as `tools/gguf_reader.py` spells them (`GGML_TYPES`).
pub(crate) fn kind_name(kind: u32) -> &'static str {
    match kind {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        39 => "MXFP4",
        40 => "NVFP4",
        42 => "Q2_0",
        _ => "unsupported",
    }
}

/// ggml's `ggml_compute_fp32_to_bf16`, as `gguf.quants.BF16.quantize_blocks` spells it: NaN is quieted, everything
/// else rounds to nearest even in 64-bit arithmetic and truncates to 16 bits.
pub(crate) fn bf16_round_nearest_even(value: f32) -> u16 {
    let mut n = value.to_bits();
    if n & 0x7fff_ffff > 0x7f80_0000 {
        n = (n & 0xffff_0000) | (64 << 16);
    }
    ((u64::from(n) + 0x7fff + u64::from((n >> 16) & 1)) >> 16) as u16
}

impl Error64 {
    pub(super) fn new() -> Self {
        Self {
            exact: true,
            max_abs_err: 0.0,
        }
    }

    pub(super) fn note(&mut self, converted: f32, source: f32) {
        if converted != source {
            self.exact = false;
        }
        let err = (f64::from(converted) - f64::from(source)).abs();
        if err > self.max_abs_err {
            self.max_abs_err = err;
        }
    }
}

pub(super) fn values_of(bits: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bits.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
}

/// Stream one tensor's values as F32 (floats exactly, quantized kinds through the pinned dequantizers).
pub(super) fn stream_f32(
    input: &mut File,
    shard: &Shard,
    tensor: &gguf::TensorInfo,
    mut each: impl FnMut(&[u8], &[u8]) -> std::result::Result<(), String>,
) -> Result<()> {
    gguf_f32_stream::visit(
        input,
        shard.index.summary.data_start + tensor.offset,
        tensor.kind,
        tensor.bytes,
        &mut each,
    )?;
    Ok(())
}
