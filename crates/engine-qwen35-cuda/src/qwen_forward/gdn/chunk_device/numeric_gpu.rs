//! One changed recurrence component proof, not a model or transaction oracle.
//! Tagged cfg(test) rows below deliberately do not attest production all48 seals.
use super::super::super::contract::{Dimension, LayerId};
use super::super::super::session::chunk::TestGdnComponentRows;
use super::super::{RecurrenceOperands, convolve, recur};
use super::{
    ALL_MIRROR_BYTES, Bf16ProjectionShape, BindingIdentity, BoundLayerKind, CHANNELS, CHUNK_DEVICE_CHARGE, Cell,
    ChunkReadout, Context, DenseFormat, DenseWeightCache, DeviceBuffer, DeviceChunkRow, DriverError, Error,
    GateHostOperands, GdnChunkDevice, GdnChunkMicro, GdnChunkRow, GdnChunkSeal, GdnChunkStart, GdnInputLease,
    GdnInputScratch, GdnLayerInput, GdnMatrixKind, GdnMatrixLayout, GdnMatrixRole, GdnOwner, GdnPending, GdnPrior,
    GdnRowQueue, GdnStateFiniteGuard, GdnStateKey, GdnStateMirror, GdnWeights, GrRole, HISTORY_ELEMENTS,
    InputBindingError, LeaseClaim, LeasedProjection, MirrorAuthority, MirrorStep, ModelBinding, OutNormScale,
    ProjectedQkvSource, ProjectionKind, ProjectionOperands, ProjectionSpec, PromptLayer, PromptProgram, PromptSource,
    Q5KProjectionShape, Q6KProjectionShape, QkScratch, QwenStepTxn, Rc, ReadoutClaim, ResidualReady, Result,
    STATE_ELEMENTS, Stage, TokenLayer, allocate, chain, download, driver_error, preflight_budget, release, state,
    upload, validate_values,
};
use leleka_cuda_driver::Driver;

const ROWS: usize = 65;
// Unchanged production preflight needs128MiB reserve. Actual peak is<16MiB;
// this typed160MiB cap does not allocate160MiB or relax any guard.
const BUDGET: usize = 160 * 1024 * 1024;

struct Operands {
    q: Vec<f32>,
    k: Vec<f32>,
    gate: [f32; 48],
    beta: [f32; 48],
}
struct Reference {
    readouts: Vec<Box<[f32]>>,
    state64: Box<[f32]>,
    state65: Box<[f32]>,
    history64: Box<[f32]>,
    history65: Box<[f32]>,
}
struct Counts {
    readout: usize,
    state: usize,
    history: usize,
    differences: usize,
    guards: usize,
}

#[test]
#[ignore = "Root-only changed GDN65-row recurrence/finite/abort component"]
fn sixty_five_actual_recurrences_finite_and_local_abort_match_same_ptx_reference() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_CHUNK_COMPONENT").as_deref(), Ok("yes"));
    run_gdn_chunk_numeric().expect("changed GDN component refused after cleanup attempts");
}

#[test]
#[ignore = "Root-only changed GDN batch adoption component"]
fn batch_adoption_is_consecutive_atomic_and_swaps_the_final_state_once() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_CHUNK_COMPONENT").as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(BUDGET).unwrap();
    let operation = batch_adoption(&context);
    let allocated = context.allocated_bytes();
    context.close().unwrap();
    operation.expect("batch adoption refused");
    assert_eq!(allocated, 0);
}

mod operands;
#[allow(unused_imports)]
use operands::component_owner;
#[allow(unused_imports)]
use operands::convolution_input;
#[allow(unused_imports)]
use operands::convolution_weights;
#[allow(unused_imports)]
use operands::difference;
#[allow(unused_imports)]
use operands::operands;
#[allow(unused_imports)]
use operands::reference;
#[allow(unused_imports)]
use operands::require;
mod exercise;
#[allow(unused_imports)]
use exercise::exercise;
#[allow(unused_imports)]
pub(crate) use exercise::run_gdn_chunk_numeric;
mod batch_adoption;
#[allow(unused_imports)]
use batch_adoption::batch_adoption;
