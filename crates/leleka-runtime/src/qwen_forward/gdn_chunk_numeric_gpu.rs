//! One changed recurrence component proof, not a model or transaction oracle.
//! Tagged cfg(test) rows below deliberately do not attest production all48 seals.
use super::super::super::contract::{Dimension, LayerId};
use super::super::super::session::chunk::TestGdnComponentRows;
use super::super::{convolve, recur};
use super::*;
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
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_GDN_CHUNK_COMPONENT").as_deref(),
        Ok("yes")
    );
    run_gdn_chunk_numeric().expect("changed GDN component refused after cleanup attempts");
}

#[test]
#[ignore = "Root-only changed GDN batch adoption component"]
fn batch_adoption_is_consecutive_atomic_and_swaps_the_final_state_once() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_GDN_CHUNK_COMPONENT").as_deref(),
        Ok("yes")
    );
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(BUDGET).unwrap();
    let operation = batch_adoption(&context);
    let allocated = context.allocated_bytes();
    context.close().unwrap();
    operation.expect("batch adoption refused");
    assert_eq!(allocated, 0);
}

#[path = "gdn_chunk_numeric_gpu/operands_fn.rs"]
mod operands_fn;
#[allow(unused_imports)]
use operands_fn::operands;
#[allow(unused_imports)]
use operands_fn::convolution_input;
#[allow(unused_imports)]
use operands_fn::convolution_weights;
#[allow(unused_imports)]
use operands_fn::difference;
#[allow(unused_imports)]
use operands_fn::require;
#[allow(unused_imports)]
use operands_fn::reference;
#[allow(unused_imports)]
use operands_fn::component_owner;
#[path = "gdn_chunk_numeric_gpu/exercise_fn.rs"]
mod exercise_fn;
#[allow(unused_imports)]
use exercise_fn::exercise;
#[allow(unused_imports)]
pub(crate) use exercise_fn::run_gdn_chunk_numeric;
#[path = "gdn_chunk_numeric_gpu/batch_adoption_fn.rs"]
mod batch_adoption_fn;
#[allow(unused_imports)]
use batch_adoption_fn::batch_adoption;
