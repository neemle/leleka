//! claude/decode-sm120-switches: the bitwise decode switches that Strata 0.2.6 turns on by default on a compute
//! capability 12.0 card (`Strata 41cf05a0, include/strata/core/sm120_series.hpp`), as switches of the Original-literal
//! verify window.
//!
//! Each switch replaces kernels of the window by upstream's faster kernels that compute every output byte as the
//! replaced ones do (`tools/decode-sm120/sm120_probe.cpp` compares them byte for byte, model-free). One switch, one
//! sealed PTX asset, one commit:
//!
//! * `ATTN_DAILY` (`sm120_attn_daily.cu`): the decode attention chunk of upstream's `attn_chunk_kernel_pre75` (16
//!   shuffles per cell pair instead of 60, cell-major probabilities, four V loads in flight) and
//!   `attn_merge_v2_kernel` (bounded by the width, loads of 16 chunks in flight).
//!
//! * `GU_SWIGLU` (`sm120_gu_swiglu.cu`): the routed experts' gate/up, SwiGLU and q8_1 quantization in one launch of
//!   upstream's `native_gu_swiglu_kernel` (16-lane rows, a gate row and its up row at once) instead of
//!   `window_moe_gu_<T>` + `swiglu_entries_kernel` + `quantize_q8_1_kernel`.
//!
//! * `SIDE_MIXER` (`original_gpu_schedule.rs` side streams, ops in `original_verify_window_ops.rs`): upstream's
//!   `STRATA_SIDE_MIXER=2`, the GDN part: each GDN layer's alpha/beta gates and gate projection are issued on two
//!   side streams of the window's graph, beside the qkv projection and the conv, and joined before the recurrence. No
//!   new kernel; only the graph's dependency edges change. The QSA part of upstream's switch (the indexer chain and
//!   the queries chain) is not ported.
//!
//! Resolution, per window recording (`resolve`): a switch is on when its own variable says so (`LELEKA_SM120_<NAME>=1`
//! on, `=0` off; a card below compute capability 12.x never takes a switch: the PTX is sm_120 only), and otherwise when
//! the card is a 12.0 one, `LELEKA_SM120_PERF` is not `0`, and the switch is in the set that passed its gates
//! (`DEFAULT_ON`) or the served model's profile asks for it (`KernelSet::decode`, `resolve_for`: the side streams).
use super::kernels::AssetSpec;
use leleka_model_profile::DecodeSwitches;

mod absent_kernels;

pub(crate) const E_ATTN_CHUNK_DAILY: &str = "leleka_qsa_decode_chunk_daily";
pub(crate) const E_ATTN_MERGE_V2: &str = "leleka_qsa_decode_merge_v2";

/// `sm120_attn_daily.cu`, sealed by `scripts/gpu-bringup/seal_pins.py` (extra-seal-plan.json, group sm120-decode).
pub(crate) static ATTN_DAILY: AssetSpec = AssetSpec {
    name: "sm120_attn_daily.ptx",
    ptx: concat!(include_str!("../sm120_attn_daily.ptx"), "\0").as_bytes(),
    sha: [
        73, 254, 226, 193, 238, 114, 44, 253, 105, 185, 137, 63, 194, 92, 42, 62, 145, 177, 230, 181, 184, 134, 234,
        111, 57, 33, 127, 124, 167, 213, 98, 213,
    ],
    entries: &[E_ATTN_CHUNK_DAILY, E_ATTN_MERGE_V2],
    unsealed: "Original verifier asset unsealed: sm120_attn_daily.ptx (ATTN_DAILY decode attention chunk and merge)",
};

pub(crate) const E_GU_SWIGLU: [&str; 6] = [
    "sm120_moe_gu_swiglu_16",
    "sm120_moe_gu_swiglu_17",
    "sm120_moe_gu_swiglu_18",
    "sm120_moe_gu_swiglu_21",
    "sm120_moe_gu_swiglu_22",
    "sm120_moe_gu_swiglu_23",
];
/// The ggml gate/up types `E_GU_SWIGLU` covers, in the same order.
pub(crate) const GU_SWIGLU_TYPES: [u32; 6] = [16, 17, 18, 21, 22, 23];

/// `sm120_gu_swiglu.cu`, sealed by `scripts/gpu-bringup/seal_pins.py` (extra-seal-plan.json, group sm120-decode).
pub(crate) static GU_SWIGLU: AssetSpec = AssetSpec {
    name: "sm120_gu_swiglu.ptx",
    ptx: concat!(include_str!("../sm120_gu_swiglu.ptx"), "\0").as_bytes(),
    sha: [
        107, 0, 213, 80, 35, 131, 13, 91, 78, 112, 245, 194, 119, 44, 69, 22, 61, 118, 18, 91, 59, 9, 185, 31, 8, 119,
        145, 191, 64, 140, 101, 123,
    ],
    entries: &E_GU_SWIGLU,
    unsealed: "Original verifier asset unsealed: sm120_gu_swiglu.ptx (GU_SWIGLU fused expert gate/up + SwiGLU + q8_1)",
};

/// The entry of the fused kernel for gate/up type `ty`, when there is one.
pub(crate) fn gu_swiglu_entry(ty: u32) -> Option<&'static str> {
    GU_SWIGLU_TYPES.iter().position(|t| *t == ty).map(|i| E_GU_SWIGLU[i])
}

/// The switches that are on by default on a 12.0 card. ATTN_DAILY and GU_SWIGLU are opt-in
/// (`LELEKA_SM120_ATTN_DAILY=1`, `LELEKA_SM120_GU_SWIGLU=1`): bitwise identical in the replay test, but the paired e2e
/// A/B at 247k showed no measurable gain (switches on 127-131 tok/s, off 125-144), so they are not shipped on until a
/// paired run shows one.
pub(crate) const DEFAULT_ON_ATTN_DAILY: bool = false;
pub(crate) const DEFAULT_ON_GU_SWIGLU: bool = false;
pub(crate) const DEFAULT_ON_SIDE_MIXER: bool = false;
pub(crate) const DEFAULT_ON_SIDE_QSA: bool = false;
pub(crate) const DEFAULT_ON_SIDE_SHARED: bool = false;
/// ACCEPT_ON_DEVICE: the finite verdict of the head logits is decided in the verify graph and read from a mapped word
/// (vanilla's `logits_nonfinite_rows` flags), not by a scan launched, synchronised and copied back after the drain.
pub(crate) const DEFAULT_ON_ACCEPT_ON_DEVICE: bool = false;
/// The QSA prelude (K/V rows and indexer rows of a layer as one launch each, qsa/fused_prelude.rs).
pub(crate) const DEFAULT_ON_FUSED_QSA_PRELUDE: bool = false;
// claude/verify-gdn-fused-kernels (original_verify_window_gdn_fused.rs): both off until a paired A/B and identity
pub(crate) const DEFAULT_ON_FUSED_GDN: bool = false;
pub(crate) const DEFAULT_ON_GDN_AB_UNROLL: bool = false;
// claude/s11-s9-combine-headmix (original_verify_window_combine_head.rs): both off until identity and a paired A/B
pub(crate) const DEFAULT_ON_COMBINE_VEC4: bool = false;
pub(crate) const DEFAULT_ON_HEAD_MIX_MULTI: bool = false;
// claude/u5a-gr-down-fused (original_verify_window_gr/fused_down.rs): off until its identity run and a paired A/B
pub(crate) const DEFAULT_ON_GR_DOWN_FUSED: bool = false;
// claude/ffn-scaffold (original_verify_window_ffn.rs, the FFN phase options D1-D3): each off until its identity run
pub(crate) const DEFAULT_ON_DOWN_SUB16: bool = false;
pub(crate) const DEFAULT_ON_HITS_IN_COMBINE: bool = false;
pub(crate) const DEFAULT_ON_WAIT_M_ROWS: bool = false;
// claude/tail-fusion (original_verify_window_gr/head_chain.rs): off until its identity run and a paired A/B
pub(crate) const DEFAULT_ON_HEAD_CHAIN_BATCH: bool = false;

/// Which parts of the verify graph run on the two side streams: the GDN gates and gate projection, the QSA indexer and
/// query chains (upstream `STRATA_SIDE_MIXER=2`), and the shared expert beside the routed experts (upstream's shared
/// expert stream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SideBranches {
    pub gdn: bool,
    pub qsa: bool,
    pub shared_expert: bool,
}
impl SideBranches {
    pub const NONE: Self = Self { gdn: false, qsa: false, shared_expert: false };
    /// Some part needs the side streams.
    pub const fn any(self) -> bool {
        self.gdn || self.qsa || self.shared_expert
    }
    /// The parts either side takes.
    pub const fn union(self, other: Self) -> Self {
        Self {
            gdn: self.gdn || other.gdn,
            qsa: self.qsa || other.qsa,
            shared_expert: self.shared_expert || other.shared_expert,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sm120Switches {
    pub attn_daily: bool,
    pub gu_swiglu: bool,
    pub side_mixer: bool,
    /// The QSA part of upstream's `STRATA_SIDE_MIXER=2`: the indexer chain and the query chain on side streams.
    pub side_qsa: bool,
    /// The shared expert on a side stream, beside the routed experts.
    pub side_shared: bool,
    /// `LELEKA_SM120_ACCEPT_ON_DEVICE`: the finite verdict of the head logits in the verify graph.
    pub accept_on_device: bool,
    /// `LELEKA_SM120_FUSED_QSA_PRELUDE`: the K/V rows and the indexer rows of a QSA layer as one launch each.
    pub fused_qsa_prelude: bool,
    // ---- claude/verify-gdn-fused-kernels
    /// `LELEKA_SM120_FUSED_GDN`: a GDN layer's conv, a/b gates and step as one launch (`sm120_gdn_fused.cu`).
    pub fused_gdn: bool,
    /// `LELEKA_SM120_GDN_AB_UNROLL`: upstream `STRATA_SMALL_UNR` bit 1, the unrolled a/b projection kernel.
    pub gdn_ab_unroll: bool,
    // ---- claude/s11-s9-combine-headmix
    /// `LELEKA_SM120_COMBINE_VEC4`: the routed-expert combine as upstream's float4 `combine_k10_vec4`.
    pub combine_vec4: bool,
    /// `LELEKA_SM120_HEAD_MIX_MULTI`: the final mixer of the window's tokens as one multi-token hc read.
    pub head_mix_multi: bool,
    // ---- claude/u5a-gr-down-fused
    /// `LELEKA_SM120_GR_DOWN_FUSED`: the hc split and down projection as one launch (`sm120_gr_down_fused.cu`).
    pub gr_down_fused: bool,
    // ---- claude/ffn-scaffold (FFN phase options, see `ffn::FfnSwitches`)
    /// `LELEKA_SM120_DOWN_SUB16`: the routed experts' down projection as upstream's group-strided sub8/sub16 kernel.
    pub down_sub16: bool,
    /// `LELEKA_SM120_HITS_IN_COMBINE`: the CPU hit rows added inside the combine kernel (no `add_hits` launch).
    pub hits_in_combine: bool,
    /// `LELEKA_SM120_WAIT_M_ROWS`: the wait on flag M and the copy of the CPU rows as one launch.
    pub wait_m_rows: bool,
    // ---- claude/tail-fusion
    /// `LELEKA_SM120_HEAD_CHAIN_BATCH`: the residual write and the head mix of all window rows, 6 launches not `6 T`.
    pub head_chain_batch: bool,
}

fn one(get: &impl Fn(&str) -> Option<String>, var: &str, default: bool) -> bool {
    match get(var).as_deref().map(str::trim) {
        Some("0") | Some("off") | Some("no") | Some("false") => false,
        Some("1") | Some("on") | Some("yes") | Some("true") => true,
        _ => default,
    }
}

/// Per-arm overrides for paired A/B arms inside one process (replay arm flags `!attn` / `!noattn`, `!gus` / `!nogus`,
/// `!side` / `!noside`): -1 none, 0 off, 1 on. Read when a window graph is recorded (every request records its own).
static OVERRIDE_ATTN_DAILY: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
static OVERRIDE_GU_SWIGLU: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
static OVERRIDE_SIDE_MIXER: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub fn set_overrides(attn_daily: i8, gu_swiglu: i8, side_mixer: i8) {
    OVERRIDE_SIDE_MIXER.store(side_mixer, std::sync::atomic::Ordering::Relaxed);
    OVERRIDE_ATTN_DAILY.store(attn_daily, std::sync::atomic::Ordering::Relaxed);
    OVERRIDE_GU_SWIGLU.store(gu_swiglu, std::sync::atomic::Ordering::Relaxed);
}
fn overridden(over: &std::sync::atomic::AtomicI8, value: bool) -> bool {
    match over.load(std::sync::atomic::Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => value,
    }
}

impl Sm120Switches {
    /// The switches for a card of compute capability `major.minor`, from an environment lookup, with no model's
    /// decode defaults (`resolve_for` with every one off).
    pub fn resolve(major: i32, minor: i32, get: impl Fn(&str) -> Option<String>) -> Self {
        Self::resolve_for(major, minor, DecodeSwitches::OFF, get)
    }
    /// The switches for a card of compute capability `major.minor` serving a model whose profile asks for `decode`
    /// (`KernelSet::decode`): a variable that is set wins either way, an unset one takes the model's value on a 12.0
    /// card.
    pub fn resolve_for(major: i32, minor: i32, decode: DecodeSwitches, get: impl Fn(&str) -> Option<String>) -> Self {
        let sm120 = major == 12 && minor == 0 && get("LELEKA_SM120_PERF").as_deref().map(str::trim) != Some("0");
        // the kernels are sm_120 PTX (no sm_86 companion): a card below 12.x never takes a switch, whatever the
        // variable says
        let capable = major >= 12;
        let switch = |variable: &str, default_on: bool| capable && one(&get, variable, sm120 && default_on);
        let side = decode.side_streams;
        Self {
            attn_daily: switch("LELEKA_SM120_ATTN_DAILY", DEFAULT_ON_ATTN_DAILY),
            gu_swiglu: switch("LELEKA_SM120_GU_SWIGLU", DEFAULT_ON_GU_SWIGLU),
            side_mixer: switch("LELEKA_SM120_SIDE_MIXER", DEFAULT_ON_SIDE_MIXER || side),
            side_qsa: switch("LELEKA_SM120_SIDE_QSA", DEFAULT_ON_SIDE_QSA || side),
            side_shared: switch("LELEKA_SM120_SIDE_SHARED", DEFAULT_ON_SIDE_SHARED || side),
            accept_on_device: switch("LELEKA_SM120_ACCEPT_ON_DEVICE", DEFAULT_ON_ACCEPT_ON_DEVICE),
            fused_qsa_prelude: switch("LELEKA_SM120_FUSED_QSA_PRELUDE", DEFAULT_ON_FUSED_QSA_PRELUDE),
            fused_gdn: switch("LELEKA_SM120_FUSED_GDN", DEFAULT_ON_FUSED_GDN),
            gdn_ab_unroll: switch("LELEKA_SM120_GDN_AB_UNROLL", DEFAULT_ON_GDN_AB_UNROLL),
            combine_vec4: switch("LELEKA_SM120_COMBINE_VEC4", DEFAULT_ON_COMBINE_VEC4),
            head_mix_multi: switch("LELEKA_SM120_HEAD_MIX_MULTI", DEFAULT_ON_HEAD_MIX_MULTI),
            gr_down_fused: switch("LELEKA_SM120_GR_DOWN_FUSED", DEFAULT_ON_GR_DOWN_FUSED),
            down_sub16: switch("LELEKA_SM120_DOWN_SUB16", DEFAULT_ON_DOWN_SUB16),
            hits_in_combine: switch("LELEKA_SM120_HITS_IN_COMBINE", DEFAULT_ON_HITS_IN_COMBINE),
            wait_m_rows: switch("LELEKA_SM120_WAIT_M_ROWS", DEFAULT_ON_WAIT_M_ROWS),
            head_chain_batch: switch("LELEKA_SM120_HEAD_CHAIN_BATCH", DEFAULT_ON_HEAD_CHAIN_BATCH),
        }
    }
    /// The side-stream parts these switches ask for.
    pub const fn side_branches(self) -> SideBranches {
        SideBranches { gdn: self.side_mixer, qsa: self.side_qsa, shared_expert: self.side_shared }
    }
    pub fn from_env(major: i32, minor: i32) -> Self {
        let set = crate::arch_ptx::active_kernel_set();
        let s = Self::resolve_for(major, minor, set.decode, |k| crate::settings::var(k).ok());
        let wanted = Self {
            attn_daily: overridden(&OVERRIDE_ATTN_DAILY, s.attn_daily),
            gu_swiglu: overridden(&OVERRIDE_GU_SWIGLU, s.gu_swiglu),
            side_mixer: overridden(&OVERRIDE_SIDE_MIXER, s.side_mixer),
            side_qsa: s.side_qsa,
            side_shared: s.side_shared,
            accept_on_device: s.accept_on_device,
            fused_qsa_prelude: s.fused_qsa_prelude,
            fused_gdn: s.fused_gdn,
            gdn_ab_unroll: s.gdn_ab_unroll,
            combine_vec4: s.combine_vec4,
            head_mix_multi: s.head_mix_multi,
            gr_down_fused: s.gr_down_fused,
            down_sub16: s.down_sub16,
            hits_in_combine: s.hits_in_combine,
            wait_m_rows: s.wait_m_rows,
            head_chain_batch: s.head_chain_batch,
        };
        static SAID: std::sync::Once = std::sync::Once::new();
        let refusals = wanted.refusals(set);
        if !refusals.is_empty() {
            SAID.call_once(|| refusals.iter().for_each(|line| eprintln!("leleka-serve {line}")));
        }
        wanted.without(set.absent)
    }
}

/// The assets the switches need (the window preloads them before capture).
pub(crate) fn assets(s: &Sm120Switches) -> Vec<&'static AssetSpec> {
    let mut out = Vec::new();
    if s.attn_daily {
        out.push(&ATTN_DAILY);
    }
    if s.gu_swiglu {
        out.push(&GU_SWIGLU);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    #[test]
    fn a_switch_variable_wins_in_both_directions_on_any_card() {
        assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_ATTN_DAILY", "1")])).attn_daily);
        assert!(Sm120Switches::resolve(12, 1, env(&[("LELEKA_SM120_ATTN_DAILY", "1")])).attn_daily);
        // below 12.x there is no sm_86 companion of the sm_120 PTX: never taken
        assert!(!Sm120Switches::resolve(8, 6, env(&[("LELEKA_SM120_ATTN_DAILY", "1")])).attn_daily);
        assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_ATTN_DAILY", "0")])).attn_daily);
    }

    #[test]
    fn the_default_set_is_for_a_12_0_card_only_and_the_master_switch_turns_it_off() {
        let on = |maj, min, e| Sm120Switches::resolve(maj, min, e).attn_daily;
        assert_eq!(on(12, 0, env(&[])), DEFAULT_ON_ATTN_DAILY);
        assert!(!on(12, 1, env(&[])) && !on(10, 0, env(&[])) && !on(8, 6, env(&[])));
        assert!(!on(12, 0, env(&[("LELEKA_SM120_PERF", "0")])));
    }

    #[test]
    fn a_model_that_asks_for_side_streams_gets_them_on_a_12_0_card_unless_a_variable_says_otherwise() {
        let q4 = leleka_model_profile::QWEN4_35B.decode;
        let flash = leleka_model_profile::FLASH_NEXT.decode;
        let side = |s: Sm120Switches| (s.side_mixer, s.side_qsa, s.side_shared);
        assert_eq!(side(Sm120Switches::resolve_for(12, 0, q4, env(&[]))), (true, true, true));
        assert_eq!(side(Sm120Switches::resolve_for(12, 0, flash, env(&[]))), (false, false, false));
        assert_eq!(side(Sm120Switches::resolve_for(8, 6, q4, env(&[]))), (false, false, false));
        assert_eq!(side(Sm120Switches::resolve_for(12, 0, q4, env(&[("LELEKA_SM120_PERF", "0")]))), (false, false, false));
        let off = env(&[("LELEKA_SM120_SIDE_QSA", "0")]);
        assert_eq!(side(Sm120Switches::resolve_for(12, 0, q4, off)), (true, false, true));
        assert_eq!(Sm120Switches::resolve(12, 0, env(&[])), Sm120Switches::resolve_for(12, 0, flash, env(&[])));
    }

    #[test]
    fn gu_swiglu_follows_its_own_variable_and_the_master_switch() {
        assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_GU_SWIGLU", "1")])).gu_swiglu);
        assert!(!Sm120Switches::resolve(8, 9, env(&[("LELEKA_SM120_GU_SWIGLU", "1")])).gu_swiglu);
        assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_GU_SWIGLU", "0")])).gu_swiglu);
        assert_eq!(Sm120Switches::resolve(12, 0, env(&[])).gu_swiglu, DEFAULT_ON_GU_SWIGLU);
        assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_PERF", "0")])).gu_swiglu);
        assert_eq!(gu_swiglu_entry(22), Some("sm120_moe_gu_swiglu_22"));
        assert_eq!(gu_swiglu_entry(12), None);
    }

    #[test]
    fn side_mixer_is_off_by_default_and_follows_its_variable() {
        assert_eq!(Sm120Switches::resolve(12, 0, env(&[])).side_mixer, DEFAULT_ON_SIDE_MIXER);
        assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_MIXER", "1")])).side_mixer);
        assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_MIXER", "0")])).side_mixer);
        assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_PERF", "0")])).side_mixer);
    }

    #[test]
    fn side_qsa_follows_its_own_variable_and_the_master_switch() {
        assert_eq!(Sm120Switches::resolve(12, 0, env(&[])).side_qsa, DEFAULT_ON_SIDE_QSA);
        assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_QSA", "1")])).side_qsa);
        assert!(!Sm120Switches::resolve(8, 6, env(&[("LELEKA_SM120_SIDE_QSA", "1")])).side_qsa);
        assert!(!Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_QSA", "0")])).side_qsa);
    }

    #[test]
    fn side_shared_follows_its_own_variable_and_the_branches_union() {
        assert!(Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_SIDE_SHARED", "1")])).side_shared);
        assert!(!Sm120Switches::resolve(8, 6, env(&[("LELEKA_SM120_SIDE_SHARED", "1")])).side_shared);
        const PAIR: [(&str, &str); 2] = [("LELEKA_SM120_SIDE_SHARED", "1"), ("LELEKA_SM120_SIDE_QSA", "1")];
        let both = Sm120Switches::resolve(12, 0, env(&PAIR)).side_branches();
        assert_eq!(both, SideBranches { gdn: false, qsa: true, shared_expert: true });
        assert!(both.any() && !SideBranches::NONE.any());
        let gdn = SideBranches { gdn: true, ..SideBranches::NONE };
        assert_eq!(both.union(gdn), SideBranches { gdn: true, qsa: true, shared_expert: true });
    }

    #[test]
    fn accept_on_device_is_off_by_default_and_follows_its_own_variable() {
        const VAR: &str = "LELEKA_SM120_ACCEPT_ON_DEVICE";
        let accept = |major, minor, e| Sm120Switches::resolve(major, minor, e).accept_on_device;
        assert!(!DEFAULT_ON_ACCEPT_ON_DEVICE);
        assert!(!accept(12, 0, env(&[])));
        assert!(accept(12, 0, env(&[(VAR, "1")])));
        assert!(accept(12, 0, env(&[(VAR, "on")])));
        assert!(!accept(12, 0, env(&[(VAR, "0")])));
        // the master switch only turns the default set off; an explicit variable still wins, as for the others
        assert!(accept(12, 0, env(&[("LELEKA_SM120_PERF", "0"), (VAR, "1")])));
        // the kernels are in the common PTX, but the switch follows the rule of the others: below 12.x never taken
        assert!(!accept(8, 6, env(&[(VAR, "1")])));
        // it is not a side-stream part
        assert!(!Sm120Switches::resolve(12, 0, env(&[(VAR, "1")])).side_branches().any());
    }

    #[test]
    fn fused_qsa_prelude_is_off_by_default_and_follows_its_own_variable() {
        let on = |maj, min, e| Sm120Switches::resolve(maj, min, e).fused_qsa_prelude;
        assert_eq!(on(12, 0, env(&[])), DEFAULT_ON_FUSED_QSA_PRELUDE);
        assert!(!DEFAULT_ON_FUSED_QSA_PRELUDE && !on(12, 0, env(&[])));
        assert!(on(12, 0, env(&[("LELEKA_SM120_FUSED_QSA_PRELUDE", "1")])));
        assert!(!on(8, 6, env(&[("LELEKA_SM120_FUSED_QSA_PRELUDE", "1")])));
        assert!(!on(12, 0, env(&[("LELEKA_SM120_FUSED_QSA_PRELUDE", "0")])));
        // no other switch follows it
        let all = Sm120Switches::resolve(12, 0, env(&[("LELEKA_SM120_FUSED_QSA_PRELUDE", "1")]));
        assert_eq!(Sm120Switches { fused_qsa_prelude: false, ..all }, Sm120Switches::default());
    }

    #[test]
    fn the_ffn_options_are_off_by_default_and_follow_their_own_variables() {
        const VARS: [&str; 3] = ["LELEKA_SM120_DOWN_SUB16", "LELEKA_SM120_HITS_IN_COMBINE", "LELEKA_SM120_WAIT_M_ROWS"];
        let ffn = |major, minor, pairs: &[(&str, &str)]| {
            let get = |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
            let s = Sm120Switches::resolve(major, minor, get);
            [s.down_sub16, s.hits_in_combine, s.wait_m_rows]
        };
        assert!(!DEFAULT_ON_DOWN_SUB16 && !DEFAULT_ON_HITS_IN_COMBINE && !DEFAULT_ON_WAIT_M_ROWS);
        assert_eq!(ffn(12, 0, &[]), [false; 3]);
        for (i, var) in VARS.iter().enumerate() {
            let mut only_i = [false; 3];
            only_i[i] = true;
            assert_eq!(ffn(12, 0, &[(var, "1")]), only_i);
            assert_eq!(ffn(8, 6, &[(var, "1")]), [false; 3]);
            assert_eq!(ffn(12, 0, &[(var, "0")]), [false; 3]);
        }
    }

    #[test]
    fn the_gu_swiglu_asset_is_sealed_and_exports_every_entry() {
        GU_SWIGLU.assert_sealed_and_fail_closed();
        assert_eq!(GU_SWIGLU.entries.len(), GU_SWIGLU_TYPES.len());
    }

    #[test]
    fn the_attn_daily_asset_is_sealed_and_exports_both_entries() {
        ATTN_DAILY.assert_sealed_and_fail_closed();
        assert_eq!(ATTN_DAILY.entries.len(), 2);
    }
}
