//! The expert table of the native pack (`native_experts.txt`): per layer, where the gate, up and down tensors of every
//! expert sit in the shards, with the shape and geometry checks. It also holds what the conversion files share: the
//! GGML type names, BF16 rounding, the running conversion error and the F32 stream of a tensor.

use super::{BTreeMap, Error64, File, Layout, Result, Shard, expert, gguf, gguf_f32_stream};

type Tensors<'a> = BTreeMap<&'a str, (usize, &'a gguf::TensorInfo)>;
type Roles<'a> = [(usize, &'a gguf::TensorInfo); 3];

pub(super) fn expert_layout(shards: &[Shard]) -> Result<Layout<'_>> {
    let (tensors, layers) = index_tensors(shards)?;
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
    let mut table = Table {
        offset: 0,
        lines: Vec::new(),
        split_roles: false,
        layers: Vec::new(),
    };
    for layer in 0..layers {
        table.push_layer(shards, &tensors, layer, experts)?;
    }
    let name = shards[0].path.file_name().unwrap().to_str().unwrap();
    let header = table_header(table.split_roles, experts, table.offset, name);
    Ok(Layout {
        text: header + &table.lines.concat(),
        n_expert: experts,
        total: table.offset,
        layers: table.layers,
    })
}

/// Every tensor by name with the shard holding it, and the number of expert layers (the highest index + 1).
fn index_tensors(shards: &[Shard]) -> Result<(Tensors<'_>, u64)> {
    let mut tensors = BTreeMap::new();
    let mut layers = 0u64;
    for (shard, source) in shards.iter().enumerate() {
        for tensor in &source.index.tensors {
            tensors.insert(tensor.name.as_str(), (shard, tensor));
            if expert(&tensor.name) {
                layers = layers.max(expert_layer(&tensor.name)? + 1);
            }
        }
    }
    Ok((tensors, layers))
}

/// The layer index of an expert tensor name `blk.<layer>.ffn_<gate|up|down>_exps.weight`.
fn expert_layer(name: &str) -> Result<u64> {
    let mut parts = name.split('.');
    parts.next();
    let layer = parts.next().ok_or("expert layer absent")?.parse::<u64>()?;
    if layer > 1023 {
        return Err("unreasonable expert layer count".into());
    }
    if !["gate", "up", "down"]
        .iter()
        .any(|r| name == format!("blk.{layer}.ffn_{r}_exps.weight"))
    {
        return Err("unsupported expert role".into());
    }
    Ok(layer)
}

/// The rows of `native_experts.txt` built so far.
struct Table<'a> {
    offset: u64,
    lines: Vec<String>,
    split_roles: bool,
    layers: Vec<Roles<'a>>,
}

impl<'a> Table<'a> {
    fn push_layer(
        &mut self,
        shards: &[Shard],
        tensors: &Tensors<'a>,
        layer: u64,
        experts: u64,
    ) -> Result<()> {
        let router = layer_router(tensors, layer, experts)?;
        let roles = layer_roles(tensors, layer, experts)?;
        self.layers.push(roles);
        let [gate, up, down] = roles.map(|(_, t)| t);
        check_geometry(layer, router, [gate, up, down])?;
        let blob = blob_bytes([gate, up, down], experts)?;
        let absolute = roles.map(|(s, t)| shards[s].index.summary.data_start + t.offset);
        let (same, column) = shard_column(shards, &roles);
        self.split_roles |= !same;
        self.lines.push(format!(
            "{layer} {} {} {} {blob} {} {} {}{column}\n",
            gate.kind, down.kind, self.offset, absolute[0], absolute[1], absolute[2]
        ));
        self.offset = blob
            .checked_mul(experts)
            .and_then(|n| self.offset.checked_add(n))
            .ok_or("expert arena overflow")?;
        Ok(())
    }
}

/// The bytes of one expert: its gate, up and down slices.
fn blob_bytes([gate, up, down]: [&gguf::TensorInfo; 3], experts: u64) -> Result<u64> {
    Ok(gate
        .bytes
        .checked_add(up.bytes)
        .and_then(|n| n.checked_add(down.bytes))
        .ok_or("expert byte count overflow")?
        / experts)
}

fn layer_router<'a>(
    tensors: &Tensors<'a>,
    layer: u64,
    experts: u64,
) -> Result<&'a gguf::TensorInfo> {
    let router_name = format!("blk.{layer}.ffn_gate_inp.weight");
    let (_, router) = tensors
        .get(router_name.as_str())
        .ok_or("missing layer router")?;
    if router.dimensions.len() != 2 || router.dimensions[1] != experts {
        return Err("routers disagree on expert count".into());
    }
    Ok(*router)
}

/// The gate, up and down tensors of one layer with their shards, shape-checked against the expert count.
fn layer_roles<'a>(tensors: &Tensors<'a>, layer: u64, experts: u64) -> Result<Roles<'a>> {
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
    Ok([roles[0], roles[1], roles[2]])
}

fn check_geometry(
    layer: u64,
    router: &gguf::TensorInfo,
    [gate, up, down]: [&gguf::TensorInfo; 3],
) -> Result<()> {
    // Strata 0.1.50 `expert_layout` gives an NVFP4 expert blob a 16-byte tail {s_gate, s_up, s_down, 0} read from the
    // `blk.N.ffn_*_exps.scale` tensors and forces `experts.bin`. This packer does not write the tails, and the runtime
    // here does not read them: a pack without them would be silently wrong, so it is refused.
    if [gate, up, down].iter().any(|t| t.kind == 40) {
        return Err(format!(
            concat!(
                "layer {}: NVFP4 experts need the scale tails of tools/iq_pack.py (Strata 0.1.50), ",
                "which this packer does not write"
            ),
            layer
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
    Ok(())
}

/// The shard column of one row: empty for shard 0, the shared file name, or `gate,up,down` names. The flag says
/// whether the three roles live in the same file.
fn shard_column(shards: &[Shard], roles: &Roles<'_>) -> (bool, String) {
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
    (same, column)
}

fn table_header(split_roles: bool, experts: u64, offset: u64, name: &str) -> String {
    if split_roles {
        format!(
            concat!(
                "# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off ",
                "[shard | gate,up,down] (n_expert {}, total {}; absolute offsets in {}, or in the named shard ",
                "beside it - per role where the column is gate,up,down)\n"
            ),
            experts, offset, name
        )
    } else {
        format!(
            concat!(
                "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off ",
                "[shard] (n_expert {}, total {}; absolute offsets in {}, or in the named shard beside it)\n"
            ),
            experts, offset, name
        )
    }
}

/// GGML type names as `tools/gguf_reader.py` spells them (`GGML_TYPES`).
const KIND_NAMES: &[(u32, &str)] = &[
    (0, "F32"),
    (1, "F16"),
    (2, "Q4_0"),
    (3, "Q4_1"),
    (6, "Q5_0"),
    (7, "Q5_1"),
    (8, "Q8_0"),
    (9, "Q8_1"),
    (10, "Q2_K"),
    (11, "Q3_K"),
    (12, "Q4_K"),
    (13, "Q5_K"),
    (14, "Q6_K"),
    (15, "Q8_K"),
    (16, "IQ2_XXS"),
    (17, "IQ2_XS"),
    (18, "IQ3_XXS"),
    (19, "IQ1_S"),
    (20, "IQ4_NL"),
    (21, "IQ3_S"),
    (22, "IQ2_S"),
    (23, "IQ4_XS"),
    (24, "I8"),
    (28, "F64"),
    (29, "IQ1_M"),
    (30, "BF16"),
    (39, "MXFP4"),
    (40, "NVFP4"),
    (42, "Q2_0"),
];

pub(crate) fn kind_name(kind: u32) -> &'static str {
    KIND_NAMES
        .iter()
        .find(|(k, _)| *k == kind)
        .map_or("unsupported", |(_, name)| name)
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
