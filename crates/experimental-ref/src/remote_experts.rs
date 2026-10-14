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
    SlotsLeaveLessThanReserve { needed: u64, free: u64 },
    /// `begin` was handed an invalid layer, routing width or window size.
    InvalidDispatch,
}

impl RemoteError {
    /// The Original's message for `device`.
    pub fn message(&self, device: i32) -> String {
        match self {
            Self::BadArguments => format!("CUDA{device} experts: need the device, ranked experts and positive slot count"),
            Self::DeviceNotVisible => format!("CUDA{device} experts: CUDA device is not visible"),
            Self::NoUnclaimedExperts => format!("CUDA{device} experts: no unclaimed experts remain"),
            Self::SlotsLeaveLessThanReserve { .. } => {
                format!("CUDA{device} experts: slots leave less than 512 MiB free; reduce --expert-cache-device{device}")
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

/// Everything `RemoteExperts::open` decides before it touches the helper device (`preflight` and the checks of
/// `open`). `primary_has(layer, expert)` is `primary.slot_of(..) >= 0`. On success `claimed` marks the helper's
/// experts (only then: a failed open leaves it untouched).
#[allow(clippy::too_many_arguments)]
pub fn plan_open(
    device: i32,
    device_count: i32,
    free_bytes: u64,
    slots: i32,
    layers: i64,
    experts: i64,
    ranked: &[(i32, i32)],
    primary_has: &dyn Fn(i32, i32) -> bool,
    claimed: &mut [u8],
    sizes: &ExpertSizes,
) -> Result<RemotePlan, RemoteError> {
    if device < 1 || device >= device_count || slots <= 0 || ranked.is_empty() || layers <= 0 || experts <= 0 || claimed.len() != layers as usize * experts as usize {
        return Err(RemoteError::BadArguments);
    }
    let mut selected: Vec<(i32, i32)> = Vec::with_capacity(slots as usize);
    let mut picked = vec![0u8; claimed.len()];
    for &(layer, expert) in ranked {
        if layer < 0 || i64::from(layer) >= layers || expert < 0 || i64::from(expert) >= experts {
            continue;
        }
        let index = layer as usize * experts as usize + expert as usize;
        if !primary_has(layer, expert) && claimed[index] == 0 && picked[index] == 0 {
            selected.push((layer, expert));
            picked[index] = 1;
            if selected.len() as i32 >= slots {
                break;
            }
        }
    }
    if selected.is_empty() {
        return Err(RemoteError::NoUnclaimedExperts);
    }
    let slot_sizes: Vec<u64> = if sizes.native { selected.iter().map(|&(l, _)| sizes.blob(l as usize)).collect() } else { Vec::new() };
    let needed: u64 = selected.iter().map(|&(l, _)| sizes.slot_cost(l as usize)).sum();
    // Leave room for the CUDA context, staging and later driver allocations, especially under WDDM.
    if needed + RESERVE_BYTES > free_bytes {
        return Err(RemoteError::SlotsLeaveLessThanReserve { needed, free: free_bytes });
    }
    let mut layers_present = vec![0u8; layers as usize];
    for &(l, e) in &selected {
        layers_present[l as usize] = 1;
        claimed[l as usize * experts as usize + e as usize] = 1;
    }
    Ok(RemotePlan { device, n_expert: experts, selected, slot_sizes, layers_present, needed_bytes: needed })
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
    let scratch = moe_hit_grouped_scratch_bytes(cap, H as u64, FF as u64).max(native_expert_scratch_bytes(cap, FF as u64));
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

/// `RemoteExperts::begin` minus staging and launches. `ids` is `[n_tok][k]`, `kind` the primary verifier's
/// classification (-1 = CPU candidate, null on the one-token path), `primary_res` the primary's
/// `layer x expert -> slot` table.
#[allow(clippy::needless_range_loop)] // the loop indices are begin()'s entry numbers
pub fn dispatch(
    plan: &RemotePlan,
    layer: i64,
    ids: &[i32],
    n_tok: i64,
    k: i64,
    kind: Option<&[i32]>,
    primary_res: Option<&[i32]>,
) -> Result<Dispatch, RemoteError> {
    let n = n_tok * k;
    if n <= 0 || n > CAP as i64 || n_tok > MAXT as i64 || k != ROUTES as i64 || layer < 0 || layer as usize >= plan.layers_present.len() {
        return Err(RemoteError::InvalidDispatch);
    }
    let n = n as usize;
    let mut d = Dispatch { owned: vec![0; n], groups: Vec::new(), start: Vec::new(), dst: Vec::new(), tok: Vec::new(), original_row: Vec::new(), computed: 0 };
    if plan.layers_present[layer as usize] == 0 {
        return Ok(d);
    }
    let mut group_of = vec![-1i32; n];
    for i in 0..n {
        let e = ids[i];
        let skip = kind.is_some_and(|kd| kd[i] != -1)
            || e < 0
            || i64::from(e) >= plan.n_expert
            || primary_res.is_some_and(|pr| pr[layer as usize * plan.n_expert as usize + e as usize] >= 0);
        if skip {
            continue;
        }
        let slot = plan.slot_of(layer, i64::from(e));
        if slot < 0 {
            continue;
        }
        d.owned[i] = 1;
        let mut group = -1i32;
        for (g, grp) in d.groups.iter().enumerate() {
            if grp.expert == e {
                group = g as i32;
                break;
            }
        }
        if group < 0 {
            group = d.groups.len() as i32;
            d.groups.push(Group { expert: e, slot });
        }
        group_of[i] = group;
        d.computed += 1;
    }
    if d.groups.is_empty() {
        return Ok(d);
    }
    for g in 0..d.groups.len() {
        d.start.push(d.dst.len() as i32);
        for i in 0..n {
            if group_of[i] == g as i32 {
                // The grouped kernels read the activation from `tok`, so their output row can instead be
                // packed densely for the link back.
                d.original_row.push(i as i32);
                d.dst.push(d.dst.len() as i32);
                d.tok.push((i as i64 / k) as i32);
            }
        }
    }
    d.start.push(d.dst.len() as i32);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical() -> ExpertSizes {
        ExpertSizes { native: false, max_blob: 1_382_400, blob_bytes: Vec::new() }
    }

    #[test]
    fn meta_layout_is_the_c_struct() {
        assert_eq!(META_START_OFFSET, 640);
        assert_eq!(META_DST_OFFSET, 964);
        assert_eq!(META_TOK_OFFSET, 1284);
        assert_eq!(META_COUNT_OFFSET, 1604);
        assert_eq!(META_BYTES, 1608);
        assert_eq!(CAP, 80);
    }

    #[test]
    fn selection_skips_primary_claimed_duplicates_and_out_of_range() {
        let ranked = [(0, 1), (0, 1), (9, 0), (0, 99), (-1, 0), (1, 2), (2, 3), (1, 5), (3, 3)];
        let mut claimed = vec![0u8; 4 * 8];
        claimed[2 * 8 + 3] = 1; // (2,3) taken by another tier
        let primary = |l: i32, e: i32| (l, e) == (1, 2);
        let plan = plan_open(1, 2, 24 << 30, 3, 4, 8, &ranked, &primary, &mut claimed, &canonical()).unwrap();
        assert_eq!(plan.selected, [(0, 1), (1, 5), (3, 3)]);
        assert_eq!(plan.slot_of(1, 5), 1);
        assert_eq!(plan.slot_of(1, 2), -1);
        assert_eq!(plan.layers_present, [1, 1, 0, 1]);
        // claimed now marks the helper's experts, and nothing else new
        let marked: Vec<usize> = claimed.iter().enumerate().filter(|(_, v)| **v == 1).map(|(i, _)| i).collect();
        assert_eq!(marked, [1, 2 * 8 + 3, 8 + 5, 3 * 8 + 3].iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>());
        assert_eq!(plan.needed_bytes, 3 * 1_382_400);
    }

    #[test]
    fn open_failures_leave_claimed_untouched() {
        let mut claimed = vec![0u8; 32];
        let none = |_: i32, _: i32| false;
        let before = claimed.clone();
        let sizes = canonical();
        assert_eq!(plan_open(0, 2, 1 << 40, 2, 4, 8, &[(0, 0)], &none, &mut claimed, &sizes), Err(RemoteError::BadArguments));
        assert_eq!(plan_open(2, 2, 1 << 40, 2, 4, 8, &[(0, 0)], &none, &mut claimed, &sizes), Err(RemoteError::BadArguments));
        assert_eq!(plan_open(1, 2, 1 << 40, 0, 4, 8, &[(0, 0)], &none, &mut claimed, &sizes), Err(RemoteError::BadArguments));
        assert_eq!(plan_open(1, 2, 1 << 40, 2, 4, 8, &[], &none, &mut claimed, &sizes), Err(RemoteError::BadArguments));
        assert_eq!(plan_open(1, 2, 1 << 40, 2, 4, 7, &[(0, 0)], &none, &mut claimed, &sizes), Err(RemoteError::BadArguments));
        let all = |_: i32, _: i32| true;
        assert_eq!(plan_open(1, 2, 1 << 40, 2, 4, 8, &[(0, 0)], &all, &mut claimed, &sizes), Err(RemoteError::NoUnclaimedExperts));
        // 2 slots of 1.38 MB plus 512 MiB do not fit in 512 MiB
        let e = plan_open(1, 2, 512 << 20, 2, 4, 8, &[(0, 0), (0, 1)], &none, &mut claimed, &sizes).unwrap_err();
        assert!(matches!(e, RemoteError::SlotsLeaveLessThanReserve { .. }));
        assert_eq!(e.message(1), "CUDA1 experts: slots leave less than 512 MiB free; reduce --expert-cache-device1");
        assert_eq!(claimed, before);
        // the boundary is inclusive
        let need = 2 * 1_382_400 + RESERVE_BYTES;
        assert!(plan_open(1, 2, need, 2, 4, 8, &[(0, 0), (0, 1)], &none, &mut claimed, &sizes).is_ok());
    }

    #[test]
    fn native_packs_round_slots_up_to_256_and_keep_each_layers_size() {
        let sizes = ExpertSizes { native: true, max_blob: 2000, blob_bytes: vec![1000, 1025, 2000, 513] };
        assert_eq!(sizes.slot_cost(0), 1024);
        assert_eq!(sizes.slot_cost(1), 1280);
        let mut claimed = vec![0u8; 4 * 2];
        let none = |_: i32, _: i32| false;
        let plan = plan_open(1, 2, 1 << 30, 3, 4, 2, &[(1, 0), (3, 1), (0, 0)], &none, &mut claimed, &sizes).unwrap();
        assert_eq!(plan.slot_sizes, [1025, 513, 1000]);
        assert_eq!(plan.needed_bytes, 1280 + 768 + 1024);
    }

    fn plan_for_dispatch() -> RemotePlan {
        let mut claimed = vec![0u8; 3 * 16];
        let none = |_: i32, _: i32| false;
        // layer 1 holds experts 4, 9, 2 (slots 0, 1, 2); layer 0 holds expert 7 (slot 3)
        plan_open(1, 2, 1 << 40, 4, 3, 16, &[(1, 4), (1, 9), (1, 2), (0, 7)], &none, &mut claimed, &canonical()).unwrap()
    }

    #[test]
    fn dispatch_groups_by_expert_in_first_appearance_order() {
        let plan = plan_for_dispatch();
        // 2 tokens x 10 routes; layer 1
        let mut ids = vec![0i32; 20];
        ids[..10].copy_from_slice(&[4, 3, 9, 5, 6, 8, 10, 11, 12, 13]);
        ids[10..].copy_from_slice(&[9, 4, 1, 2, 0, 3, 5, 6, 7, 8]);
        let d = dispatch(&plan, 1, &ids, 2, 10, None, None).unwrap();
        assert_eq!(d.groups, [Group { expert: 4, slot: 0 }, Group { expert: 9, slot: 1 }, Group { expert: 2, slot: 2 }]);
        assert_eq!(d.start, [0, 2, 4, 5]);
        assert_eq!(d.original_row, [0, 11, 2, 10, 13]);
        assert_eq!(d.tok, [0, 1, 0, 1, 1]);
        assert_eq!(d.dst, [0, 1, 2, 3, 4]);
        assert_eq!(d.computed, 5);
        assert_eq!(d.owned.iter().filter(|o| **o == 1).count(), 5);
        assert_eq!(d.returned_bytes(), 5 * 2560 * 4);
        assert_eq!(d.full_row_bytes(), 20 * 2560 * 4);
    }

    #[test]
    fn dispatch_respects_kind_primary_residency_and_missing_layers() {
        let plan = plan_for_dispatch();
        let ids: Vec<i32> = vec![4, 9, 2, 0, 1, 3, 5, 6, 8, 10];
        let mut kind = vec![-1i32; 10];
        kind[1] = 2; // expert 9 was already served on the primary
        let d = dispatch(&plan, 1, &ids, 1, 10, Some(&kind), None).unwrap();
        assert_eq!(d.original_row, [0, 2]);
        // the primary holds expert 4 of layer 1
        let mut res = vec![-1i32; 3 * 16];
        res[16 + 4] = 5;
        let d = dispatch(&plan, 1, &ids, 1, 10, None, Some(&res)).unwrap();
        assert_eq!(d.original_row, [1, 2]);
        // a layer the helper holds nothing of
        let d = dispatch(&plan, 2, &ids, 1, 10, None, None).unwrap();
        assert!(d.is_empty() && d.owned.iter().all(|o| *o == 0));
        assert!(d.start.is_empty());
        // out-of-range experts are ignored
        let d = dispatch(&plan, 1, &[-3, 99, 4, 4, 4, 4, 4, 4, 4, 4], 1, 10, None, None).unwrap();
        assert_eq!(d.groups.len(), 1);
        assert_eq!(d.original_row.len(), 8);
    }

    #[test]
    fn dispatch_validation() {
        let plan = plan_for_dispatch();
        let ids = vec![0i32; 100];
        for (layer, n_tok, k) in [(1, 0, 10), (1, 9, 10), (1, 1, 9), (-1, 1, 10), (3, 1, 10)] {
            assert_eq!(dispatch(&plan, layer, &ids, n_tok, k, None, None), Err(RemoteError::InvalidDispatch), "{layer} {n_tok} {k}");
        }
        assert!(dispatch(&plan, 1, &ids, 8, 10, None, None).is_ok());
    }

    #[test]
    fn meta_image_and_scatter() {
        let plan = plan_for_dispatch();
        let ids: Vec<i32> = vec![4, 9, 4, 0, 1, 3, 5, 6, 8, 10];
        let d = dispatch(&plan, 1, &ids, 1, 10, None, None).unwrap();
        let img = RemoteMeta::to_bytes(&d, &|slot| 0x1000_0000 + slot as u64 * 0x10_0000);
        assert_eq!(u64::from_le_bytes(img[0..8].try_into().unwrap()), 0x1000_0000);
        assert_eq!(u64::from_le_bytes(img[8..16].try_into().unwrap()), 0x1010_0000);
        assert_eq!(i32::from_le_bytes(img[META_START_OFFSET + 4..][..4].try_into().unwrap()), 2);
        assert_eq!(i32::from_le_bytes(img[META_START_OFFSET + 8..][..4].try_into().unwrap()), 3);
        assert_eq!(i32::from_le_bytes(img[META_COUNT_OFFSET..][..4].try_into().unwrap()), 2);
        // scatter: compact rows of width 3 return to their routed rows
        let h_out = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0];
        let mut out = vec![0.0f32; 10 * 3];
        scatter(&mut out, &h_out, &d.original_row, 3);
        assert_eq!(&out[0..3], [1.0; 3]);
        assert_eq!(&out[2 * 3..2 * 3 + 3], [2.0; 3]);
        assert_eq!(&out[3..6], [3.0; 3]); // routed row 1 (expert 9) is the group after expert 4's
        assert_eq!(out.iter().filter(|v| **v != 0.0).count(), 9);
    }

    #[test]
    fn device_buffers_fit_a_small_budget() {
        // 80 entries x 2560 floats x 2, activation, scales, scratch, meta
        let b = device_buffer_bytes();
        assert!(b > 2_000_000 && b < 8_000_000, "{b}");
        assert_eq!(moe_hit_grouped_scratch_bytes(0, 2560, 640), 0);
        assert_eq!(native_expert_scratch_bytes(80, 640), 3 * 204_800 + ((80 * 20 * 36 + 255) & !255));
        let mut t = Totals::default();
        let d = dispatch(&plan_for_dispatch(), 1, &[4; 10], 1, 10, None, None).unwrap();
        t.record(&d);
        assert_eq!((t.computed, t.launched_layers), (10, 1));
    }
}
