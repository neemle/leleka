//! Original prefill.cpp1608..1855 on the real prompt arena: BF16 router,
//! native shared expert, ascending expert-ID grouping, grouped routed Down,
//! and the literal slot_dev weighted combine. Host grouping reads IDs only.
//! The affine layer retains the actual GR read and cannot publish a Block
//! until every routed expert and the complete final finite scan have drained.
use crate::ffi::BufferHandle;
use crate::original_prefill_arena::OriginalPromptSpan as S;
use crate::ple_batch_ffi::{BatchArg as A, GemmOperands, KernelArguments, KernelModule};
use crate::{
    Context, DeviceBuffer, Error, GdnNativeFormat, MappedExpertBank, MmqFormat, MmqWorkspace, NativeBatchWorkspace,
    OriginalDeviceBlock, OriginalDeviceGrRead, OriginalPromptRows, PrefillPhase, Result, combine,
};
use leleka_model_format::qwen4exp::ResidentExpertBankSpan;
use std::ffi::CStr;

const RESERVE: usize = 128 << 20;
const SCRATCH: usize = 2560 * 640 * 2;
const STATUS: usize = 9 * 4;
const MOE_ENTRIES: &[&CStr] = &[
    c"leleka_moe_prefill_zero",
    c"leleka_moe_prefill_finite_f32",
    c"leleka_moe_prefill_finite_f16",
    c"leleka_moe_prefill_mixed_pack",
    c"leleka_moe_prefill_route",
    c"leleka_moe_prefill_swiglu_pair",
    c"leleka_moe_prefill_combine",
];
const DQ_ENTRIES: &[&CStr] = &[
    c"leleka_native_dequant_f16_q8_0",
    c"leleka_native_dequant_f16_q4_k",
    c"leleka_native_dequant_f16_q5_k",
    c"leleka_native_dequant_f16_q6_k",
    c"leleka_native_dequant_f16_iq4_nl",
    c"leleka_native_dequant_f16_iq4_xs",
];
pub struct OriginalMoePromptDevice<'ctx> {
    context: &'ctx Context<'ctx>,
    capacity: usize,
    status: Option<DeviceBuffer<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    moe: Option<KernelModule>,
    dequant: Option<KernelModule>,
    failed: bool,
}
pub struct OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx> {
    program: &'program mut OriginalMoePromptDevice<'ctx>,
    read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
    order: Vec<u32>,
    counts: Vec<u32>,
    source_rows: Vec<u32>,
    slot_map: Vec<i32>,
    slot_uploaded: bool,
    completed_experts: usize,
}
enum Command {
    Kernel {
        dequant: bool,
        index: usize,
        grid: u32,
        args: KernelArguments,
    },
    Gemm {
        bf16: bool,
        input: BufferHandle,
        weight: BufferHandle,
        output: BufferHandle,
        t: i32,
        n: i32,
        k: i32,
        beta: f32,
    },
}

/// The expert sources of one layer's routed experts: the layer, the formats of the three matrices and one resident
/// source triple per routed expert, in order.
#[derive(Clone, Copy)]
pub struct OriginalLayerExpertSources<'a> {
    pub layer: usize,
    pub formats: [MmqFormat; 3],
    pub sources: &'a [[ResidentExpertBankSpan; 3]],
}

/// The shared expert's matrix formats (gate, up, down) and whether the prompt keeps a low half next to the high one.
#[derive(Clone, Copy)]
pub struct SharedExpertLayout {
    pub formats: [GdnNativeFormat; 3],
    pub has_low_half: bool,
}

/// The layer a stream-all pass covers, the formats of its three matrices and the host bytes it may stage.
#[derive(Clone, Copy)]
pub struct ExpertStreamLayer {
    pub layer: u8,
    pub formats: [MmqFormat; 3],
    pub host_allowance: usize,
}

/// A tensor the finite scan covers: its span, the element count and whether the elements are F16 (else F32).
#[derive(Clone, Copy)]
struct ScanTarget {
    source: BufferHandle,
    elements: usize,
    is_half: bool,
}
impl ScanTarget {
    /// A scan over `elements` F32 values at `source`.
    const fn float32(source: BufferHandle, elements: usize) -> Self {
        Self { source, elements, is_half: false }
    }
    /// A scan over `elements` F16 values at `source`.
    const fn float16(source: BufferHandle, elements: usize) -> Self {
        Self { source, elements, is_half: true }
    }
}

/// The host buffers of one status run: the zeroed words uploaded first and the readback that receives the result.
struct StatusStaging<'a> {
    zero: &'a [u8],
    readback: &'a mut [u8],
}

/// Rows, output columns and depth of one prompt GEMM `y[tokens][outputs] = x[tokens][depth] * w[outputs][depth]^T`.
#[derive(Clone, Copy)]
struct GemmSize {
    tokens: usize,
    outputs: usize,
    depth: usize,
}

mod blank_fn;
#[allow(unused_imports)]
use blank_fn::blank;
#[allow(unused_imports)]
use blank_fn::common;
#[allow(unused_imports)]
use blank_fn::dequant_index;
#[allow(unused_imports)]
use blank_fn::gemm;
#[allow(unused_imports)]
use blank_fn::kernel;
#[allow(unused_imports)]
use blank_fn::phase;
mod impl_drop_for_originalmoepromptdevice;
mod impl_originalmoepromptdevice;
