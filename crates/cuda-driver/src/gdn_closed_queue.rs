//! Closed GDN row stage queue. One ordered prefix of the fixed original GDN
//! kernels, each followed by a complete F32 finite scan, drained with ONE
//! completion fence. It replaces only the discarded host intermediates of the
//! scalar chain; arithmetic assets, operand geometry and the causal recurrence
//! are the existing ones. It is not a certificate of source, role or row.
use super::{
    Admission, Arguments, Context, DeviceBuffer, Error, Operation, Result, admission, combine, ffi, qwen_ffi,
    ranges_layout, registered,
};

const SLOTS: usize = 13;
const STATUS_BYTES: usize = SLOTS * 4;
const HISTORY_BYTES: usize = 122_880;
const STATE_BYTES: usize = 3_145_728;
const QK_BYTES: usize = 40_960;
const QKV_BYTES: usize = 40_960;
const MAX_COLUMN_ROWS: usize = 64;
const OPS: [Operation; 6] = [
    Operation::GdnConv,
    Operation::GdnQk,
    Operation::GdnBeta,
    Operation::GdnGate,
    Operation::GdnStep,
    Operation::GdnOutNorm,
];
const CONV: usize = 0;
const QK: usize = 1;
const BETA: usize = 2;
const GATE: usize = 3;
const STEP: usize = 4;
const OUT_NORM: usize = 5;

/// Full-buffer finite stage, in the fixed program order of one GDN chunk row.
/// A status slot index is the position of the stage in this order, so the
/// earliest set slot is the earliest refusal of the scalar chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnQueueStage {
    Qkv,
    Alpha,
    BetaRaw,
    ConvRaw,
    NextHistory,
    ConvH,
    Qk,
    Sigmoid,
    Gate,
    NextState,
    Readout,
    Z,
    Normalized,
}
const STAGES: [GdnQueueStage; SLOTS] = [
    GdnQueueStage::Qkv,
    GdnQueueStage::Alpha,
    GdnQueueStage::BetaRaw,
    GdnQueueStage::ConvRaw,
    GdnQueueStage::NextHistory,
    GdnQueueStage::ConvH,
    GdnQueueStage::Qk,
    GdnQueueStage::Sigmoid,
    GdnQueueStage::Gate,
    GdnQueueStage::NextState,
    GdnQueueStage::Readout,
    GdnQueueStage::Z,
    GdnQueueStage::Normalized,
];

/// Position of the next admissible call in the one closed row program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Alpha,
    BetaRaw,
    Conv,
    Qk,
    Sigmoid,
    Gate,
    Recurrence,
    Z,
    OutNorm,
    Done,
}

struct Kernels {
    qwen: [ffi::FunctionHandle; 6],
    zero: ffi::FunctionHandle,
    finite: ffi::FunctionHandle,
}

/// Persistent owner of one status allocation, the finite helper module and the
/// six fixed GDN kernel handles. Create and charge it before lazy cache growth.
pub struct GdnRowQueue<'ctx> {
    context: &'ctx Context<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    kernels: Option<Kernels>,
    failed: bool,
}

/// Fixed ordered prefix. No command is launched by construction or appending;
/// the whole prefix runs at `finish`, under one synchronization.
pub struct GdnRowPrefix<'lease, 'ctx> {
    queue: &'lease mut GdnRowQueue<'ctx>,
    held: Vec<&'lease DeviceBuffer<'lease>>,
    commands: Vec<Command>,
    step: Step,
    checks: usize,
    refusal: Option<Error>,
    columns: Option<(ffi::BufferHandle, usize, ffi::BufferHandle)>,
    alpha: Option<ffi::BufferHandle>,
    beta_raw: Option<ffi::BufferHandle>,
    next_history: Option<ffi::BufferHandle>,
    h: Option<ffi::BufferHandle>,
    qk: Option<ffi::BufferHandle>,
    sigmoid: Option<ffi::BufferHandle>,
    gate: Option<ffi::BufferHandle>,
    readout: Option<ffi::BufferHandle>,
    z: Option<ffi::BufferHandle>,
    fetch: Option<ffi::BufferHandle>,
}

/// The six owners of the original convolution: the history and the QKV input (for the retained-row form the whole
/// batched columns owner), the conv weights, the next history and the raw and H outputs.
#[derive(Clone, Copy)]
pub struct GdnConvBuffers<'lease> {
    pub history: &'lease DeviceBuffer<'lease>,
    pub qkv: &'lease DeviceBuffer<'lease>,
    pub weights: &'lease DeviceBuffer<'lease>,
    pub next_history: &'lease DeviceBuffer<'lease>,
    pub raw: &'lease DeviceBuffer<'lease>,
    pub h: &'lease DeviceBuffer<'lease>,
}

/// The seven owners of the recurrence: the current state, the Q/K and H producers, the gate and the beta sigmoid, the
/// next state and the readout.
#[derive(Clone, Copy)]
pub struct GdnRecurrenceBuffers<'lease> {
    pub state: &'lease DeviceBuffer<'lease>,
    pub qk: &'lease DeviceBuffer<'lease>,
    pub h: &'lease DeviceBuffer<'lease>,
    pub gate: &'lease DeviceBuffer<'lease>,
    pub beta: &'lease DeviceBuffer<'lease>,
    pub next_state: &'lease DeviceBuffer<'lease>,
    pub readout: &'lease DeviceBuffer<'lease>,
}

/// The four owners of the output norm: the readout and Z inputs, the gamma weights and the normalized output.
#[derive(Clone, Copy)]
pub struct GdnOutNormBuffers<'lease> {
    pub readout: &'lease DeviceBuffer<'lease>,
    pub z: &'lease DeviceBuffer<'lease>,
    pub gamma: &'lease DeviceBuffer<'lease>,
    pub normalized: &'lease DeviceBuffer<'lease>,
}

/// Completed drain. A numerical refusal withholds the canonical next history.
pub struct GdnRowCompletion {
    refusal: Option<GdnQueueStage>,
    next_history: Option<Box<[f32]>>,
}
struct Drained {
    refusal: Option<GdnQueueStage>,
    deferred: Option<Error>,
    next_history: Option<Box<[f32]>>,
}
enum Command {
    Guard(ffi::FunctionHandle, u32, ffi::MmqResidentArguments),
    Qwen(ffi::FunctionHandle, Operation, Box<Arguments>),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn stage_slots_follow_program_order_and_word_counts_match_roles() {
        for (index, stage) in STAGES.into_iter().enumerate() {
            assert_eq!(stage.slot(), index);
        }
        let total: usize = STAGES.into_iter().map(GdnQueueStage::words).sum();
        assert_eq!(total, 48 * 4 + 10_240 * 4 + 30_720 + 786_432 + 6_144 * 3);
        assert_eq!(GdnQueueStage::NextState.words() * 4, STATE_BYTES);
        assert_eq!(GdnQueueStage::NextHistory.words() * 4, HISTORY_BYTES);
        assert_eq!(GdnQueueStage::Qk.words() * 4, QK_BYTES);
    }

    #[test]
    fn column_rows_are_only_whole_batch_multiples_of_one_qkv_row() {
        assert_eq!(column_row_offset(QKV_BYTES, 0).unwrap(), 0);
        assert_eq!(column_row_offset(3 * QKV_BYTES, 2).unwrap(), 2 * QKV_BYTES);
        assert_eq!(column_row_offset(64 * QKV_BYTES, 63).unwrap(), 63 * QKV_BYTES);
        for (total, row) in [
            (0, 0),
            (QKV_BYTES - 4, 0),
            (QKV_BYTES + 4, 0),
            (3 * QKV_BYTES, 3),
            (65 * QKV_BYTES, 0),
            (QKV_BYTES, usize::MAX),
        ] {
            assert!(matches!(column_row_offset(total, row), Err(Error::InvalidQwenShape)));
        }
    }

    #[test]
    fn row_program_has_one_fixed_order_and_ends() {
        let mut step = Step::Alpha;
        let mut seen = Vec::new();
        while step != Step::Done {
            seen.push(step);
            step = step.next();
        }
        assert_eq!(
            seen,
            [
                Step::Alpha,
                Step::BetaRaw,
                Step::Conv,
                Step::Qk,
                Step::Sigmoid,
                Step::Gate,
                Step::Recurrence,
                Step::Z,
                Step::OutNorm
            ]
        );
        assert_eq!(Step::Done.next(), Step::Done);
    }

    #[test]
    fn earliest_status_in_program_order_is_the_refusal() {
        let mut words = [0u32; SLOTS];
        assert_eq!(decode_statuses(&bytes(&words), SLOTS).unwrap().1, None);
        words[GdnQueueStage::Gate.slot()] = 1;
        words[GdnQueueStage::NextState.slot()] = 1;
        assert_eq!(decode_statuses(&bytes(&words), SLOTS).unwrap().1, Some(GdnQueueStage::Gate));
        words[GdnQueueStage::Alpha.slot()] = 1;
        assert_eq!(decode_statuses(&bytes(&words), SLOTS).unwrap().1, Some(GdnQueueStage::Alpha));
    }

    #[test]
    fn unused_slots_and_non_boolean_words_are_driver_witness_errors() {
        let mut words = [0u32; SLOTS];
        words[GdnQueueStage::Z.slot()] = 1;
        // Only the first Z-1 stages were admitted: a set unused slot is invalid.
        assert!(matches!(decode_statuses(&bytes(&words), GdnQueueStage::Z.slot()), Err(Error::InvalidDriverValue(_))));
        words[GdnQueueStage::Z.slot()] = 2;
        assert!(matches!(decode_statuses(&bytes(&words), SLOTS), Err(Error::InvalidDriverValue(_))));
        assert!(matches!(decode_statuses(&bytes(&words)[..STATUS_BYTES - 4], SLOTS), Err(Error::InvalidQwenShape)));
        assert!(matches!(decode_statuses(&bytes(&[0; SLOTS]), SLOTS + 1), Err(Error::InvalidQwenShape)));
    }
}

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_closed_queue_gpu.rs"]
mod gpu;

#[path = "gdn_closed_queue/gdn_queue_stage.rs"]
mod gdn_queue_stage;
#[allow(unused_imports)]
use gdn_queue_stage::column_row_offset;
#[allow(unused_imports)]
use gdn_queue_stage::decode_statuses;
#[path = "gdn_closed_queue/gdn_row_prefix.rs"]
mod gdn_row_prefix;
#[path = "gdn_closed_queue/gdn_row_queue.rs"]
mod gdn_row_queue;
#[allow(unused_imports)]
use gdn_row_queue::staging;
