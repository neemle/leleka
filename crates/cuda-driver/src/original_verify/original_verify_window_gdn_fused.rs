//! claude/verify-gdn-fused-kernels: the GDN layers of the verify window as fewer launches (`sm120_gdn_fused.cu`,
//! design note `docs/experiments/verify-gdn-fused-kernels.md`).
//!
//! Two independent opt-in switches (`original_verify_window_sm120.rs`, both off by default), one sealed sm_120-only
//! asset:
//!
//! * `LELEKA_SM120_FUSED_GDN`: a GDN layer's `verify_gdn_conv_l2_multi_kernel` + `verify_gdn_ab_multi_kernel` (or
//!   `chain_gdn_ab_multi_kernel`) + `verify_gdn_step_norm_multi_kernel` are recorded as ONE launch,
//!   `leleka_verify_gdn_fused_step`, at the place of the recurrence. With the side-stream GDN branch
//!   (`LELEKA_SM120_SIDE_MIXER`) only the conv is fused: the gates stay on side stream 0 and are read.
//! * `LELEKA_SM120_GDN_AB_UNROLL`: upstream `STRATA_SMALL_UNR` bit 1 (`gdn_ab_body`), the a/b projection with constant
//!   trip counts, as its own kernel (`leleka_gdn_ab_unrolled_t*`) wherever the a/b projection runs as a kernel of its
//!   own (no `FUSED_GDN`, or the side-stream branch).
//!
//! Both compute every output word with the operations of the kernels they replace, in the same order.
use super::kernels::{A, AssetSpec, Launch, LaunchExtent};
use super::sm120::Sm120Switches;
// `ptx` below is read from `../sm120_gdn_fused.ptx` (this file lives one directory below the sealed assets)
use crate::{Error, Result};

pub(crate) const E_FUSED_STEP: &str = "leleka_verify_gdn_fused_step";
/// Unrolled a/b kernels: constant token count for T = 1..=6, the run time count for T = 7 and 8 (upstream's split).
pub(crate) const E_AB_UNROLLED: [&str; 7] = [
    "leleka_gdn_ab_unrolled_t1",
    "leleka_gdn_ab_unrolled_t2",
    "leleka_gdn_ab_unrolled_t3",
    "leleka_gdn_ab_unrolled_t4",
    "leleka_gdn_ab_unrolled_t5",
    "leleka_gdn_ab_unrolled_t6",
    "leleka_gdn_ab_unrolled_t8",
];
const ENTRIES: [&str; 8] = [
    E_FUSED_STEP,
    E_AB_UNROLLED[0],
    E_AB_UNROLLED[1],
    E_AB_UNROLLED[2],
    E_AB_UNROLLED[3],
    E_AB_UNROLLED[4],
    E_AB_UNROLLED[5],
    E_AB_UNROLLED[6],
];

/// `sm120_gdn_fused.cu` (nvcc 13.2.86, `--fmad=true --ftz=false`), sealed by `scripts/gpu-bringup/seal_pins.py`
/// (extra-seal-plan.json, group sm120-decode).
pub(crate) static GDN_FUSED: AssetSpec = AssetSpec {
    name: "sm120_gdn_fused.ptx",
    ptx: concat!(include_str!("../sm120_gdn_fused.ptx"), "\0").as_bytes(),
    sha: [
        157, 163, 62, 130, 23, 193, 228, 218, 162, 210, 111, 151, 57, 135, 73, 120, 233, 194, 6, 235, 95, 48, 249, 65,
        127, 93, 248, 181, 38, 227, 127, 23,
    ],
    entries: &ENTRIES,
    unsealed: "Original verifier asset unsealed: sm120_gdn_fused.ptx (fused GDN layer step, unrolled GDN alpha/beta)",
};

/// The window's rows of the verify graph and the width of the a/b projection input.
pub(crate) const MAX_ROWS: usize = 8;
const N_EMBD: i32 = 2560;
const VALUE_HEADS: u32 = 48;

/// What one `WindowOps` call of a GDN layer records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GdnStep {
    /// Nothing: another call covers it.
    Skip,
    /// The Original's kernel of this stage (or the chain kernel when `LELEKA_CHAIN_AB` is on).
    Original,
    /// The unrolled a/b kernel of `LELEKA_SM120_GDN_AB_UNROLL`.
    AbUnrolled,
    /// The fused launch (conv, gates and step), with the gates computed inside or read.
    Fused(GateSource),
}

/// Where the fused launch gets gate and beta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GateSource {
    /// Computed by two warps of every block and written to `gate` / `beta`.
    InKernel,
    /// Already in `gate` / `beta` (the side-stream branch computed them and joined before the launch).
    Joined,
}

/// The three `WindowOps` calls of a GDN layer, in graph order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnStages {
    pub conv: GdnStep,
    pub alpha_beta: GdnStep,
    pub recurrence: GdnStep,
}
impl GdnStages {
    /// Kernel launches the layer records on the capture stream, without the side-stream branch.
    #[cfg(test)]
    pub(crate) fn launches(&self) -> usize {
        [self.conv, self.alpha_beta, self.recurrence].iter().filter(|s| **s != GdnStep::Skip).count()
    }
}

/// The resolved switches of one window recording.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GdnFusedPolicy {
    pub fused_step: bool,
    pub ab_unroll: bool,
}
impl GdnFusedPolicy {
    pub(crate) fn from_switches(s: &Sm120Switches) -> Self {
        Self { fused_step: s.fused_gdn, ab_unroll: s.gdn_ab_unroll }
    }
    /// The asset the window preloads before capture (none when both switches are off).
    pub(crate) fn assets(self) -> Vec<&'static AssetSpec> {
        if self.fused_step || self.ab_unroll { vec![&GDN_FUSED] } else { Vec::new() }
    }
    /// The a/b stage as a kernel of its own (a graph without `FUSED_GDN`, and the side-stream branch).
    pub(crate) fn separate_ab(self) -> GdnStep {
        if self.ab_unroll { GdnStep::AbUnrolled } else { GdnStep::Original }
    }
    /// What the three calls of a GDN layer record; `side_gdn`: the gates run on side stream 0.
    pub(crate) fn stages(self, side_gdn: bool) -> GdnStages {
        if self.fused_step {
            let gates = if side_gdn { GateSource::Joined } else { GateSource::InKernel };
            return GdnStages { conv: GdnStep::Skip, alpha_beta: GdnStep::Skip, recurrence: GdnStep::Fused(gates) };
        }
        let alpha_beta = if side_gdn { GdnStep::Skip } else { self.separate_ab() };
        GdnStages { conv: GdnStep::Original, alpha_beta, recurrence: GdnStep::Original }
    }
}

/// Resolves the switches for the card and loads the asset before capture (module loading is not capturable). A
/// requested switch whose asset is not sealed refuses the recording, so a paired A/B never runs the default path
/// under the name of the switch.
pub(crate) fn prepare(journal: &super::OriginalVerifyGdnJournal<'_, '_>) -> Result<GdnFusedPolicy> {
    let major = journal.window_device_attribute(super::gr::ATTR_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = journal.window_device_attribute(super::gr::ATTR_COMPUTE_CAPABILITY_MINOR)?;
    let policy = GdnFusedPolicy::from_switches(&Sm120Switches::from_env(major, minor));
    journal.ensure_window_assets(&policy.assets())?;
    if policy != GdnFusedPolicy::default() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| eprintln!("leleka-serve gdn kernels: {policy:?} (compute capability {major}.{minor})"));
    }
    Ok(policy)
}

/// Device addresses of the buffers of one GDN layer the fused launch reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FusedGdnBuffers {
    /// Canonical recurrence state of the layer (read only: the window never writes it).
    pub state: u64,
    /// Canonical conv history of the layer (read only).
    pub hist: u64,
    pub qkv: u64,
    pub conv_w: u64,
    /// Conv + L2 rows: written for the new tokens (q and k by the blocks of value heads 0..16, v by every block).
    pub h: u64,
    pub gate: u64,
    pub beta: u64,
    pub z: u64,
    pub gamma: u64,
    pub y: u64,
}

/// The a/b projection operands: the activation row of the first new token (0: gate and beta are already computed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnGateOperands {
    pub x: u64,
    pub alpha_w: u64,
    pub beta_w: u64,
    pub dt: u64,
    pub a: u64,
}
impl GdnGateOperands {
    pub(crate) const JOINED: Self = Self { x: 0, alpha_w: 0, beta_w: 0, dt: 0, a: 0 };
}

/// The rows a stage works on: the new tokens `begin..end`; the tokens before `begin` are replayed from the buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowSpan {
    pub begin: usize,
    pub end: usize,
}

/// One launch of `leleka_verify_gdn_fused_step`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FusedGdnStep {
    pub buffers: FusedGdnBuffers,
    pub gates: GdnGateOperands,
    pub rows: RowSpan,
    pub eps: f32,
}
impl FusedGdnStep {
    /// The by-value kernel argument `FusedGdnArgs` of `sm120_gdn_fused.cu`, in declaration order.
    pub(crate) fn words(&self) -> Vec<u64> {
        let (b, g) = (&self.buffers, &self.gates);
        vec![
            b.state,
            b.hist,
            b.qkv,
            b.conv_w,
            b.h,
            b.gate,
            b.beta,
            b.z,
            b.gamma,
            b.y,
            g.x,
            g.alpha_w,
            g.beta_w,
            g.dt,
            g.a,
            u64::from(self.eps.to_bits()),
            self.rows.begin as u64,
            self.rows.end as u64,
        ]
    }
    /// 48 blocks (one per value head) of 128 x 4 threads, as the Original's step kernel.
    pub(crate) fn launch(&self) -> Result<Launch> {
        if self.rows.begin >= self.rows.end || self.rows.end > MAX_ROWS {
            return Err(Error::InvalidQwenShape);
        }
        Launch::new(
            &GDN_FUSED,
            E_FUSED_STEP,
            LaunchExtent::new([VALUE_HEADS, 1, 1], [128, 4, 1], 0),
            vec![A::Words(self.words())],
        )
    }
}

/// One launch of the unrolled a/b projection: the Original's arguments, `rows` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AbUnrolledStep {
    pub gates: GdnGateOperands,
    /// `gate` and `beta` of the first token of the stage.
    pub gate: u64,
    pub beta: u64,
    pub rows: usize,
}
impl AbUnrolledStep {
    /// The entry for `rows` tokens: constant count up to 6, the run time count above (upstream's `kVerifyNarrowT`).
    pub(crate) fn entry(rows: usize) -> Result<&'static str> {
        match rows {
            1..=6 => Ok(E_AB_UNROLLED[rows - 1]),
            7 | 8 => Ok(E_AB_UNROLLED[6]),
            _ => Err(Error::InvalidQwenShape),
        }
    }
    /// One warp a row of the 96 (alpha, then beta): 96 blocks of 32 threads, the shape of `chain_gdn_ab_multi_kernel`
    /// (what `LELEKA_CHAIN=all` records), so the unrolled loop is the only difference to the shipped kernel. Upstream's
    /// own shape, 48 blocks of 64 threads, runs the same kernel.
    pub(crate) fn launch(&self) -> Result<Launch> {
        let g = &self.gates;
        let args = vec![
            A::P(g.x),
            A::P(g.alpha_w),
            A::P(g.beta_w),
            A::P(g.dt),
            A::P(g.a),
            A::P(self.gate),
            A::P(self.beta),
            A::I32(N_EMBD),
            A::I32(VALUE_HEADS as i32),
            A::I32(self.rows as i32),
        ];
        Launch::new(
            &GDN_FUSED,
            Self::entry(self.rows)?,
            LaunchExtent::new([2 * VALUE_HEADS, 1, 1], [32, 1, 1], 0),
            args,
        )
    }
}

#[cfg(test)]
#[path = "original_verify_window_gdn_fused/tests.rs"]
mod tests;
