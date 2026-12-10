//! The kernel sets of this binary. The shape here is a property of compiled kernels, not a setting. A set that is not
//! ready (no kernels for any generation, or a named blocker) is refused by every load.

use crate::decode::DecodeSwitches;
use crate::geometry::{Geometry, ShapeMismatch};
use crate::placement::{ExpertResidency, KvQuant, Placement};
use serde::Deserialize;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuGeneration {
    Sm86,
    Sm120,
}

impl GpuGeneration {
    /// The kernel generation a device of this compute capability runs: sm_86 images load from 8.6 up to 11.x,
    /// sm_120 images on 12.x.
    pub const fn of_compute_capability(major: i32, minor: i32) -> Option<Self> {
        match major {
            12 => Some(Self::Sm120),
            8 if minor >= 6 => Some(Self::Sm86),
            9..=11 => Some(Self::Sm86),
            _ => None,
        }
    }
}

/// A hand-specialised kernel that is written for particular widths, so not every set has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialisedKernel {
    AttnDaily,
    GuSwiglu,
    DownSub16,
    /// The `sm120_gdn_fused` module: the fused GDN step (`FUSED_GDN`) and the unrolled a/b (`GDN_AB_UNROLL`).
    GdnFused,
    GrDownFused,
    GdnPrefillTensorCore,
}

impl SpecialisedKernel {
    /// The widths the kernel is written for: why a set of another shape lacks it.
    pub const fn written_for(self) -> &'static str {
        match self {
            Self::AttnDaily => "12 query heads per KV head",
            Self::GuSwiglu => "80 dots a row (2560 wide)",
            Self::DownSub16 => "an expert feed-forward width of 640",
            Self::GdnFused => "2560-wide rows and 48 value heads (the host refuses any other width)",
            Self::GrDownFused => "2560-wide hyper-connection rows",
            Self::GdnPrefillTensorCore => "the Flash-Next GDN prefill widths",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct KernelSet {
    pub id: &'static str,
    pub geometry: Geometry,
    pub compiled_for: &'static [GpuGeneration],
    /// The specialised kernels this set lacks: their switches stay off whatever the environment says.
    pub absent: &'static [SpecialisedKernel],
    /// Whether the native CPU expert tier serves the routed experts the GPU tiers do not take. A set without it must
    /// stage every missed expert of a window over PCIe.
    pub cpu_expert_tier: bool,
    /// Where the routed experts live by default for this model: the compiled value of the profile's `placement`.
    pub placement: Placement,
    /// How a decode window is recorded by default for this model: the compiled value of the profile's `decode`.
    pub decode: DecodeSwitches,
    /// Why a set whose kernels exist still cannot serve a model.
    pub blocker: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelSetRefusal {
    /// The shape differs from every kernel set; the mismatch is against the nearest one.
    Shape {
        nearest: &'static str,
        mismatch: ShapeMismatch,
    },
    NotCompiled {
        id: &'static str,
    },
    Blocked {
        id: &'static str,
        reason: &'static str,
    },
    Device {
        id: &'static str,
        major: i32,
        minor: i32,
    },
}

impl fmt::Display for KernelSetRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape { nearest, mismatch } => {
                write!(f, "no kernel set for this shape: {mismatch} ({nearest})")
            }
            Self::NotCompiled { id } => {
                write!(f, "kernel set {id} has no compiled kernels in this build")
            }
            Self::Blocked { id, reason } => write!(f, "kernel set {id} cannot serve yet: {reason}"),
            Self::Device { id, major, minor } => {
                write!(f, "kernel set {id} has no kernels for compute capability {major}.{minor}")
            }
        }
    }
}

impl std::error::Error for KernelSetRefusal {}

pub const FLASH_NEXT: KernelSet = KernelSet {
    id: "flash-next",
    geometry: Geometry {
        trunk_layers: 48,
        mtp_layers: 0,
        full_attention_interval: 4,
        embedding_length: 2560,
        vocab_size: 248_320,
        context_length: 262_144,
        attention_heads: 24,
        attention_kv_heads: 2,
        attention_head_dim: 256,
        rope_dimensions: 64,
        indexer_heads: 4,
        indexer_key_length: 128,
        indexer_top_k: 2048,
        indexer_block: 4,
        expert_count: 512,
        experts_used: 10,
        expert_feed_forward: 640,
        shared_feed_forward: 640,
        hc_count: 4,
        hc_low_rank: 320,
        ssm_state_size: 128,
        ssm_group_count: 16,
        ssm_value_heads: 48,
        ssm_conv_kernel: 4,
        ple_row_width: 160,
    },
    compiled_for: &[GpuGeneration::Sm86, GpuGeneration::Sm120],
    absent: &[],
    cpu_expert_tier: true,
    // today's behaviour: the hot subset with staging, whatever the card
    placement: Placement {
        expert_residency: ExpertResidency::Subset,
        safety_margin_mib: 512,
        warm_rate_mib_s: 1024,
        kv_quant: KvQuant::Int8,
        context_tokens: 262_144,
    },
    decode: DecodeSwitches::OFF,
    blocker: None,
};

pub const QWEN4_35B: KernelSet = KernelSet {
    id: "qwen4-35b",
    geometry: Geometry {
        trunk_layers: 40,
        mtp_layers: 1,
        context_length: 1_048_576,
        embedding_length: 2048,
        attention_heads: 16,
        expert_count: 256,
        experts_used: 8,
        expert_feed_forward: 512,
        shared_feed_forward: 512,
        hc_low_rank: 256,
        ssm_value_heads: 32,
        ple_row_width: 128,
        ..FLASH_NEXT.geometry
    },
    compiled_for: &[GpuGeneration::Sm86, GpuGeneration::Sm120],
    absent: &[
        SpecialisedKernel::AttnDaily,
        SpecialisedKernel::GuSwiglu,
        SpecialisedKernel::DownSub16,
        SpecialisedKernel::GdnFused,
        SpecialisedKernel::GrDownFused,
        SpecialisedKernel::GdnPrefillTensorCore,
    ],
    cpu_expert_tier: false,
    // no CPU tier to catch a miss: every routed expert stays on the card when the fit check says it fits
    placement: Placement {
        expert_residency: ExpertResidency::Auto,
        safety_margin_mib: 512,
        warm_rate_mib_s: 1024,
        kv_quant: KvQuant::Int8,
        context_tokens: 262_144,
    },
    // side streams: paired A/B on the 5090 (STRA-409), identical tokens, see the profile's decode section
    decode: DecodeSwitches { side_streams: true },
    blocker: Some(
        "the host tables follow the model, but the native CPU expert tier, the fixed 512-expert routers and the \
         grouped MMQ launches are still Flash-Next only, and nothing has run on a device",
    ),
};

pub const KERNEL_SETS: [&KernelSet; 2] = [&FLASH_NEXT, &QWEN4_35B];

/// Capacity for per-layer tables that must hold any kernel set's model.
pub const MAX_LAYERS: u32 = {
    let (mut at, mut most) = (0, 0);
    while at < KERNEL_SETS.len() {
        if KERNEL_SETS[at].geometry.file_blocks() > most {
            most = KERNEL_SETS[at].geometry.file_blocks();
        }
        at += 1;
    }
    most
};

/// Capacity for per-expert tables that must hold any kernel set's model.
pub const MAX_EXPERTS: u32 = {
    let (mut at, mut most) = (0, 0);
    while at < KERNEL_SETS.len() {
        if KERNEL_SETS[at].geometry.expert_count > most {
            most = KERNEL_SETS[at].geometry.expert_count;
        }
        at += 1;
    }
    most
};

/// Capacity for per-token expert selections that must hold any kernel set's model.
pub const MAX_SELECTED: u32 = {
    let (mut at, mut most) = (0, 0);
    while at < KERNEL_SETS.len() {
        if KERNEL_SETS[at].geometry.experts_used > most {
            most = KERNEL_SETS[at].geometry.experts_used;
        }
        at += 1;
    }
    most
};

impl KernelSet {
    pub fn by_id(id: &str) -> Option<&'static Self> {
        KERNEL_SETS.into_iter().find(|set| set.id == id)
    }

    /// The set whose shape agrees with most of what a file states; the first one on a tie.
    pub fn nearest(lookup: impl Fn(&str) -> Option<u64>) -> &'static Self {
        let score = |set: &Self| set.geometry.matching_keys(&lookup);
        KERNEL_SETS.into_iter().fold(KERNEL_SETS[0], |best, set| if score(set) > score(best) { set } else { best })
    }

    pub fn for_shape(geometry: &Geometry) -> Result<&'static Self, KernelSetRefusal> {
        let nearest = Self::nearest(|key| geometry.value_of(key));
        match geometry.mismatch(&nearest.geometry) {
            Some(mismatch) => Err(KernelSetRefusal::Shape { nearest: nearest.id, mismatch }),
            None => Ok(nearest),
        }
    }

    /// Why no device can run this set, if none can.
    pub fn refusal(&self) -> Option<KernelSetRefusal> {
        if self.compiled_for.is_empty() {
            return Some(KernelSetRefusal::NotCompiled { id: self.id });
        }
        self.blocker.map(|reason| KernelSetRefusal::Blocked { id: self.id, reason })
    }

    pub fn require_device(&self, major: i32, minor: i32) -> Result<GpuGeneration, KernelSetRefusal> {
        if let Some(refusal) = self.refusal() {
            return Err(refusal);
        }
        GpuGeneration::of_compute_capability(major, minor)
            .filter(|generation| self.compiled_for.contains(generation))
            .ok_or(KernelSetRefusal::Device { id: self.id, major, minor })
    }
}
