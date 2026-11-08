//! The second-GPU expert tier (`core/remote_experts.{hpp,cpp}`, `--expert-cache-device<N>`): "a static,
//! profile-filled expert tier on another CUDA device. CUDA0 keeps all dense weights and state; results return
//! through the existing pinned CPU rows."
//!
//! What a single process can test, and is ported here with the Original's arithmetic:
//! * [`plan_open`] - which ranked experts the helper device takes (not already resident on the primary, not
//!   claimed by another tier), the device-memory admission (`needed + 512 MiB <= free`), the slot order the
//!   cache hands out, which layers the helper serves, and the fixed device buffers' sizes ([`device_buffer_bytes`]);
//! * [`dispatch`] - `begin`'s per-layer ownership decision and expert grouping (the CSR-like `start/dst/tok`
//!   arrays the grouped expert kernels read, the compact result row of every entry), and
//!   [`RemoteMeta::to_bytes`], the 1,608-byte device image of those arrays;
//! * [`scatter`] - `finish`'s copy of the compact rows back to the routed rows.
//!   What is *not* here: the second CUDA context, the zero-copy mapped staging and the launches of the existing
//!   grouped expert kernels (`moe_grouped_s2` / `native_expert_grouped`) - they need two devices and a GPU.
//!
//! EXPERIMENTAL and off by default (charter deferred multi-GPU, AMD/HIP out of scope): the tier only exists when
//! an operator names a second device and a slot count.

/// `cpu::H` (n_embd) and `cpu::FF` (expert intermediate width), `cpu::MAXT` (window tokens).
pub const H: usize = 2560;
pub const FF: usize = 640;
pub const MAXT: usize = 8;
/// Routed experts per token (`k != 10` is refused).
pub const ROUTES: usize = 10;
/// `CAP = MAXT * 10` entries per call.
pub const CAP: usize = MAXT * ROUTES;
/// Memory the helper must keep free for the CUDA context, staging and later driver allocations.
pub const RESERVE_BYTES: u64 = 512 << 20;
pub const SLOT_ALIGN: u64 = 256;
/// `sizeof(block_q8_1)` as used for the activation buffer.
pub const Q8_1_BLOCK_BYTES: u64 = 36;

/// `struct RemoteMeta`: device pointers, group starts, destinations, token indices and the group count in one
/// block, uploaded once per layer. 8-byte aligned (`unsigned long long` first).
pub const META_PTR_OFFSET: usize = 0;
pub const META_START_OFFSET: usize = CAP * 8;
pub const META_DST_OFFSET: usize = META_START_OFFSET + (CAP + 1) * 4;
pub const META_TOK_OFFSET: usize = META_DST_OFFSET + CAP * 4;
pub const META_COUNT_OFFSET: usize = META_TOK_OFFSET + CAP * 4;
pub const META_BYTES: usize = (META_COUNT_OFFSET + 4).div_ceil(8) * 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemoteError {
    /// `device < 1 || device >= count`, no ranked experts, non-positive slots/layers/experts, or a `claimed`
    /// table of the wrong size.
    BadArguments,
    DeviceNotVisible,
    /// Every ranked expert is already resident on the primary or claimed.
    NoUnclaimedExperts,
    /// The slots (plus the 512 MiB reserve) exceed the helper's free memory.
    SlotsLeaveLessThanReserve {
        needed: u64,
        free: u64,
    },
    /// `begin` was handed an invalid layer, routing width or window size.
    InvalidDispatch,
}

impl RemoteError {
    /// The Original's message for `device`.
    pub fn message(&self, device: i32) -> String {
        match self {
            Self::BadArguments => {
                format!("CUDA{device} experts: need the device, ranked experts and positive slot count")
            }
            Self::DeviceNotVisible => format!("CUDA{device} experts: CUDA device is not visible"),
            Self::NoUnclaimedExperts => format!("CUDA{device} experts: no unclaimed experts remain"),
            Self::SlotsLeaveLessThanReserve { .. } => {
                format!(
                    "CUDA{device} experts: slots leave less than 512 MiB free; reduce --expert-cache-device{device}"
                )
            }
            Self::InvalidDispatch => format!("CUDA{device} experts: invalid layer, routing width or window size"),
        }
    }
}
impl std::fmt::Display for RemoteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message(1))
    }
}
impl std::error::Error for RemoteError {}

/// The parts of `ExpertLayout` the helper tier needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertSizes {
    /// A native pack: per-layer blob sizes differ. Otherwise the canonical Q2_0 layout (`max_blob` everywhere).
    pub native: bool,
    pub max_blob: u64,
    /// Per layer (native packs only).
    pub blob_bytes: Vec<u64>,
}

impl ExpertSizes {
    pub fn blob(&self, layer: usize) -> u64 {
        if self.native { self.blob_bytes[layer] } else { self.max_blob }
    }
    /// What one slot of `layer` costs on the helper: native blobs are rounded up to 256 bytes, canonical ones use
    /// the maximum blob.
    pub fn slot_cost(&self, layer: usize) -> u64 {
        if self.native { self.blob(layer).div_ceil(SLOT_ALIGN) * SLOT_ALIGN } else { self.max_blob }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemotePlan {
    pub device: i32,
    pub n_expert: i64,
    /// Experts the helper holds, in admission order: slot `i` holds `selected[i]`.
    pub selected: Vec<(i32, i32)>,
    /// Slot sizes (native packs; empty for the uniform cache).
    pub slot_sizes: Vec<u64>,
    pub layers_present: Vec<u8>,
    pub needed_bytes: u64,
}

impl RemotePlan {
    /// `cache_.slot_of(layer, expert)`: the helper's slot or -1.
    pub fn slot_of(&self, layer: i64, expert: i64) -> i32 {
        if layer < 0 || expert < 0 {
            return -1;
        }
        self.selected
            .iter()
            .position(|&(l, e)| i64::from(l) == layer && i64::from(e) == expert)
            .map_or(-1, |s| s as i32)
    }
}

/// The remote device of `plan_open`: its index, the visible device count and its free memory.
#[derive(Clone, Copy, Debug)]
pub struct RemoteDevice {
    pub device: i32,
    pub device_count: i32,
    pub free_bytes: u64,
}

/// The size of the tier `plan_open` plans: the slot count and the `layers x experts` table.
#[derive(Clone, Copy, Debug)]
pub struct OpenShape {
    pub slots: i32,
    pub layers: i64,
    pub experts: i64,
}

/// What `plan_open` chooses from: the ranked experts, the primary's residency test (`primary_has(layer, expert)`
/// is `primary.slot_of(..) >= 0`) and the claim table of the other tiers.
pub struct Candidates<'a> {
    pub ranked: &'a [(i32, i32)],
    pub primary_has: &'a dyn Fn(i32, i32) -> bool,
    pub claimed: &'a mut [u8],
}

/// Everything `RemoteExperts::open` decides before it touches the helper device (`preflight` and the checks of
/// `open`). On success `claimed` marks the helper's experts (only then: a failed open leaves it untouched).
pub fn plan_open(
    helper: RemoteDevice,
    shape: OpenShape,
    candidates: Candidates,
    sizes: &ExpertSizes,
) -> Result<RemotePlan, RemoteError> {
    let RemoteDevice { device, device_count, free_bytes } = helper;
    let OpenShape { slots, layers, experts } = shape;
    let Candidates { ranked, primary_has, claimed } = candidates;
    if !valid_open_arguments((device, device_count), (slots, layers, experts), ranked.len(), claimed.len()) {
        return Err(RemoteError::BadArguments);
    }
    let selected = pick_unclaimed(ranked, (slots, layers, experts), primary_has, claimed);
    if selected.is_empty() {
        return Err(RemoteError::NoUnclaimedExperts);
    }
    let (slot_sizes, needed) = slot_budget(&selected, sizes, free_bytes)?;
    let mut layers_present = vec![0u8; layers as usize];
    for &(l, e) in &selected {
        layers_present[l as usize] = 1;
        claimed[l as usize * experts as usize + e as usize] = 1;
    }
    Ok(RemotePlan { device, n_expert: experts, selected, slot_sizes, layers_present, needed_bytes: needed })
}

/// Whether the arguments of `plan_open` describe a helper device and a claim table of the right size.
fn valid_open_arguments(
    (device, device_count): (i32, i32),
    (slots, layers, experts): (i32, i64, i64),
    ranked: usize,
    claimed: usize,
) -> bool {
    let sane_device = device >= 1 && device < device_count;
    if !sane_device || slots <= 0 || ranked == 0 || layers <= 0 || experts <= 0 {
        return false;
    }
    claimed == layers as usize * experts as usize
}

/// The blob size of every selected expert's slot (native packs only) and the bytes the slots need, which must
/// leave the reserve free.
fn slot_budget(selected: &[(i32, i32)], sizes: &ExpertSizes, free_bytes: u64) -> Result<(Vec<u64>, u64), RemoteError> {
    let slot_sizes: Vec<u64> =
        if sizes.native { selected.iter().map(|&(l, _)| sizes.blob(l as usize)).collect() } else { Vec::new() };
    let needed: u64 = selected.iter().map(|&(l, _)| sizes.slot_cost(l as usize)).sum();
    // Leave room for the CUDA context, staging and later driver allocations, especially under WDDM.
    if needed + RESERVE_BYTES > free_bytes {
        return Err(RemoteError::SlotsLeaveLessThanReserve { needed, free: free_bytes });
    }
    Ok((slot_sizes, needed))
}

fn align16(n: u64) -> u64 {
    (n + 15) & !15
}

/// `moe_hit_grouped_scratch_bytes(n_hits, n_embd, n_ff)` of `s2_expert_grouped.cu`.
pub fn moe_hit_grouped_scratch_bytes(n_hits: u64, n_embd: u64, n_ff: u64) -> u64 {
    if n_hits == 0 {
        return 0;
    }
    let gu = n_hits * (2 * n_ff) * 4;
    let q8 = n_hits * (n_ff / 32) * 34;
    let hs = n_hits * (n_ff / 32) * 4;
    let xh = (n_embd / 32) * 4;
    align16(gu) + align16(q8) + 2 * align16(hs) + align16(xh)
}

/// `native_expert_scratch_bytes(cap, n_ff)` of `iq_kernels.cu`.
pub fn native_expert_scratch_bytes(cap: u64, n_ff: u64) -> u64 {
    let a256 = |n: u64| (n + 255) & !255;
    let f = cap * n_ff * 4;
    3 * a256(f) + a256(cap * (n_ff / 32) * Q8_1_BLOCK_BYTES)
}

/// The helper's fixed device buffers of `open` (input, result, Q8_1 activation, scales, scratch, group
/// metadata), excluding the expert slots.
pub fn device_buffer_bytes() -> u64 {
    let cap = CAP as u64;
    let scratch =
        moe_hit_grouped_scratch_bytes(cap, H as u64, FF as u64).max(native_expert_scratch_bytes(cap, FF as u64));
    cap * H as u64 * 4          // d_x_
        + cap * H as u64 * 4    // d_out_
        + cap * (H as u64 / 32) * Q8_1_BLOCK_BYTES // d_q8_
        + cap * (H as u64 / 32) * 4                // d_scales_
        + scratch
        + META_BYTES as u64
}

// ------------------------------------------------------------------------------------------------ dispatch

/// One expert group of a layer: the helper slot and where its entries sit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub expert: i32,
    pub slot: i32,
}

/// The outcome of `begin` for one layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatch {
    /// `owned[i] = 1` when routed entry `i` is computed on the helper.
    pub owned: Vec<u8>,
    pub groups: Vec<Group>,
    /// Group boundaries into the entry arrays (`groups + 1` entries when non-empty).
    pub start: Vec<i32>,
    /// Compact output row of each entry (== its position).
    pub dst: Vec<i32>,
    /// Source token of each entry (`routed row / k`).
    pub tok: Vec<i32>,
    /// The routed row each compact row returns to (`finish` scatters through this).
    pub original_row: Vec<i32>,
    /// Entries newly owned (`computed_ += ...`).
    pub computed: u64,
}

impl Dispatch {
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
    /// Compact result bytes returned over the link (`dst.size() * H * 4`).
    pub fn returned_bytes(&self) -> u64 {
        self.dst.len() as u64 * H as u64 * 4
    }
    /// The bytes a full-row return would have cost (`n * H * 4`).
    pub fn full_row_bytes(&self) -> u64 {
        self.owned.len() as u64 * H as u64 * 4
    }
}

/// The number of routed entries (`n_tok * k`) of a legal dispatch for `layer`.
fn dispatch_entries(plan: &RemotePlan, layer: i64, (n_tok, k): (i64, i64)) -> Result<usize, RemoteError> {
    let n = n_tok * k;
    if n <= 0 || n > CAP as i64 || n_tok > MAXT as i64 || k != ROUTES as i64 || layer < 0 {
        return Err(RemoteError::InvalidDispatch);
    }
    if layer as usize >= plan.layers_present.len() {
        return Err(RemoteError::InvalidDispatch);
    }
    Ok(n as usize)
}

impl Dispatch {
    /// A dispatch of `n` entries, none owned.
    fn empty(n: usize) -> Self {
        Self {
            owned: vec![0; n],
            groups: Vec::new(),
            start: Vec::new(),
            dst: Vec::new(),
            tok: Vec::new(),
            original_row: Vec::new(),
            computed: 0,
        }
    }
}

/// The routing width of a dispatch: `n_tok` tokens of `k` routed experts each.
#[derive(Clone, Copy, Debug)]
pub struct RouteShape {
    pub token_count: i64,
    pub experts_per_token: i64,
}

/// What the primary verifier knows: `kind` is its classification (-1 = CPU candidate, null on the one-token
/// path), `res` its `layer x expert -> slot` table.
#[derive(Clone, Copy, Debug)]
pub struct PrimaryView<'a> {
    pub kind: Option<&'a [i32]>,
    pub res: Option<&'a [i32]>,
}

/// `RemoteExperts::begin` minus staging and launches. `ids` is `[n_tok][k]`.
pub fn dispatch(
    plan: &RemotePlan,
    layer: i64,
    ids: &[i32],
    route: RouteShape,
    primary: PrimaryView,
) -> Result<Dispatch, RemoteError> {
    let RouteShape { token_count: n_tok, experts_per_token: k } = route;
    let (kind, primary_res) = (primary.kind, primary.res);
    let n = dispatch_entries(plan, layer, (n_tok, k))?;
    let mut d = Dispatch::empty(n);
    if plan.layers_present[layer as usize] == 0 {
        return Ok(d);
    }
    let group_of = assign_groups(&mut d, plan, layer, ids, (kind, primary_res));
    if d.groups.is_empty() {
        return Ok(d);
    }
    pack_groups(&mut d, &group_of, k);
    Ok(d)
}

/// The device image of a dispatch (`struct RemoteMeta`): group device pointers (`device_slot(slot)`, supplied
/// by the cache), starts, destinations, token indices and the group count. Unused tails are zero.
pub struct RemoteMeta;

impl RemoteMeta {
    pub fn to_bytes(d: &Dispatch, device_slot: &dyn Fn(i32) -> u64) -> [u8; META_BYTES] {
        let mut b = [0u8; META_BYTES];
        for (g, grp) in d.groups.iter().enumerate() {
            b[META_PTR_OFFSET + g * 8..][..8].copy_from_slice(&device_slot(grp.slot).to_le_bytes());
        }
        for (i, s) in d.start.iter().enumerate() {
            b[META_START_OFFSET + i * 4..][..4].copy_from_slice(&s.to_le_bytes());
        }
        for (i, v) in d.dst.iter().enumerate() {
            b[META_DST_OFFSET + i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in d.tok.iter().enumerate() {
            b[META_TOK_OFFSET + i * 4..][..4].copy_from_slice(&v.to_le_bytes());
        }
        b[META_COUNT_OFFSET..][..4].copy_from_slice(&(d.groups.len() as i32).to_le_bytes());
        b
    }
}

/// `RemoteExperts::finish`'s copy: compact row `i` of `h_out` returns to routed row `original_row[i]` of `out`
/// (`row_len` floats each; `H` in the engine).
pub fn scatter(out: &mut [f32], h_out: &[f32], original_row: &[i32], row_len: usize) {
    for (i, &r) in original_row.iter().enumerate() {
        out[r as usize * row_len..][..row_len].copy_from_slice(&h_out[i * row_len..][..row_len]);
    }
}

/// Counters the engine reports per request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub computed: u64,
    pub launched_layers: u64,
    pub returned_bytes: u64,
    pub full_row_bytes: u64,
}

impl Totals {
    /// After a `begin` that launched (`groups` non-empty).
    pub fn record(&mut self, d: &Dispatch) {
        self.computed += d.computed;
        if !d.is_empty() {
            self.launched_layers += 1;
            self.returned_bytes += d.returned_bytes();
            self.full_row_bytes += d.full_row_bytes();
        }
    }
}

mod dispatch_groups;
use dispatch_groups::{assign_groups, pack_groups, pick_unclaimed};

#[cfg(test)]
mod tests;
