//! The shape and the route flags of one replay arm: `mode@CAP[/BLOCK][!flag...]` (see `parse`).
use leleka_cuda_driver as driver;

/// The route flags of one arm; -1 leaves the environment and the card to decide.
pub(super) struct ArmFlags {
    down_override: i8,
    attn: i8,
    gus: i8,
    side: i8,
    tail: Option<u32>,
    gdn: i8,
    topk: i8,
    cluster: i8,
    nostore: i8,
    sized: i8,
    qpf: i8,
    gpool: i8,
    mspan: i8,
}
/// The mode, the prefill chunk and grid, the loan ladder and the route flags of one arm.
pub(super) struct ArmShape {
    pub(super) mode: String,
    pub(super) capacity: usize,
    pub(super) block: usize,
    pub(super) tiers: Option<bool>,
    pub(super) flags: ArmFlags,
}
/// 1 when `on` is set, 0 when `off` is, else -1.
fn tri(has: &impl Fn(&str) -> bool, on: &str, off: &str) -> i8 {
    if has(on) {
        1
    } else if has(off) {
        0
    } else {
        -1
    }
}
/// `tailN`: the experimental route tail skip (docs/upstream-port-plan.md 3.1) at rank N for this arm (`tail0` =
/// off); without it the environment decides.
fn tail_flag(flags: &str) -> Option<u32> {
    flags.split('!').find_map(|f| f.strip_prefix("tail")).map(|n| n.parse::<u32>().expect("arm flag !tailN"))
}
/// docs/upstream-port-plan.md rows 2.4 / 2.5: `kh` / `rec` / `orig` (the prompt GDN recurrence: the
/// three-value-heads kernel, the two-barrier kernel, the sealed Original one); `wide` / `fast` (the prompt top-k) and
/// `cluster` / `nocluster` (the decode window's top-k on a thread-block cluster) are plain on/off flags.
fn gdn_flag(has: &impl Fn(&str) -> bool) -> i8 {
    if has("kh") {
        1
    } else if has("rec") {
        2
    } else if has("orig") {
        0
    } else {
        -1
    }
}
impl ArmFlags {
    /// Every flag left to the environment.
    fn environment() -> ArmFlags {
        ArmFlags {
            down_override: -1,
            attn: -1,
            gus: -1,
            side: -1,
            tail: None,
            gdn: -1,
            topk: -1,
            cluster: -1,
            nostore: -1,
            sized: -1,
            qpf: -1,
            gpool: -1,
            mspan: -1,
        }
    }
    /// The flags after the shape, each introduced by `!`.
    fn parse(flags: &str) -> ArmFlags {
        let has = |name: &str| flags.split('!').any(|f| f == name);
        // claude/decode-sm120-switches: `attn` / `noattn` (ATTN_DAILY decode attention), `gus` / `nogus` (GU_SWIGLU
        // fused expert gate/up); without a flag the environment and the card decide
        ArmFlags {
            // `w8` (the previous 8-row x all-tokens hyper-connection down projection of the chain kernels instead
            // of the tiled one)
            down_override: if has("w8") { 0 } else { -1 },
            attn: tri(&has, "attn", "noattn"),
            gus: tri(&has, "gus", "nogus"),
            side: tri(&has, "side", "noside"),
            tail: tail_flag(flags),
            gdn: gdn_flag(&has),
            topk: tri(&has, "wide", "fast"),
            cluster: tri(&has, "cluster", "nocluster"),
            nostore: tri(&has, "nostore", "store"),
            sized: tri(&has, "sized", "uniform"),
            qpf: tri(&has, "qpf", "noqpf"),
            gpool: tri(&has, "gpool", "nogpool"),
            mspan: tri(&has, "mspan", "nomspan"),
        }
    }
    /// Sets the process-wide overrides of this arm.
    pub(super) fn apply(&self) {
        driver::set_chain_down_override(self.down_override);
        driver::set_sm120_overrides(self.attn, self.gus, self.side);
        driver::set_prefill_gdn_override(self.gdn);
        driver::set_qsa_topk_override(self.topk);
        driver::set_qsa_cluster_override(self.cluster);
        driver::set_prefill_gdn_nostore_override(self.nostore);
        crate::qwen_forward::original_cache_startup::set_sized_override(self.sized);
        driver::set_qsa_prefetch_override(self.qpf);
        crate::qwen_forward::gdn::set_pool_override(self.gpool);
        crate::qwen_forward::moe_weight_cache::set_span_cache_override(self.mspan);
        crate::qwen_forward::original_serve_residency::set_tail_skip_arm(self.tail);
    }
}
/// `mode@CAP[/BLOCK][!flag...]`: the mode may carry the arm's own prefill chunk and grid: `reply@8192` (chunk 8192,
/// grid = chunk) or `reply@8192/2048`. A bare mode takes `default_capacity()`.
pub(super) fn parse(arm: &str, default_capacity: &impl Fn() -> usize) -> ArmShape {
    let Some((mode, shape)) = arm.split_once('@') else {
        let flags = ArmFlags::environment();
        return ArmShape { mode: arm.to_owned(), capacity: default_capacity(), block: 0, tiers: None, flags };
    };
    // flags after the shape, each introduced by `!`: `tiers` / `notiers` (the prompt loan ladder on / off; default:
    // the stack's)
    let (shape, flags) = shape.split_once('!').map_or((shape, ""), |(s, f)| (s, f));
    let has = |name: &str| flags.split('!').any(|f| f == name);
    let tiers = if has("notiers") {
        Some(false)
    } else if has("tiers") {
        Some(true)
    } else {
        None
    };
    let flags = ArmFlags::parse(flags);
    let (cap, block) = shape.split_once('/').unwrap_or((shape, "0"));
    ArmShape {
        mode: mode.to_owned(),
        capacity: cap.parse::<usize>().expect("arm chunk: mode@CAP[/BLOCK]"),
        block: block.parse::<usize>().expect("arm grid: mode@CAP[/BLOCK]"),
        tiers,
        flags,
    }
}
