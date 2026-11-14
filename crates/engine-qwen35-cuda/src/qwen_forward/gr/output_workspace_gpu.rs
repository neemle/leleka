//! Functions: `run_proof`, `compare_outputs`, `release_owners`, `original_first_fixed_outputs_repeat_overwrite_abort...
//! Defines `Tally`.

use super::{
    AttentionBlockOutput, BindingIdentity, Cell, Context, DenseWeightCache, DetachedGrRead, DeviceBuffer, Dimension,
    DriverError, Error, GR_OUTPUT_BYTES, GR_OUTPUT_DEVICE_BYTES, GrBatchRow, GrMicroAttention, GrMicroAttentionBank,
    GrMicroAttentionBlock, GrMicroBlock, GrMicroInput, GrRole, GrScratch, GrWeights, InputBindingError, LayerId,
    MicroBlockRequest, ModelBinding, PleReady, QwenStepTxn, Rc, ReadCandidate, RefCell, RefMut, Result, TokenLayer,
    download_f32, driver_error, inject_cached_cuda, read_cached_cuda, retained_handoff, upload_bf16, upload_f32,
};
use leleka_cuda_driver::Driver;

#[derive(Default)]
struct Tally {
    words: usize,
    differences: usize,
    guards: usize,
}

mod output_workspace_proof_stages;
use output_workspace_proof_stages::Stage;

// The proof proper: the scratch and the matrices are owned by the caller so they are released even on failure.
fn run_proof<'c>(
    stage: &Stage<'c>,
    scratch: &mut Option<RefCell<GrScratch<'c>>>,
    matrices: &mut Vec<DeviceBuffer<'c>>,
) -> Result<(usize, usize, usize)> {
    *scratch = Some(RefCell::new(GrScratch::new_identity(stage.binding.clone(), stage.context, stage.failed.clone())?));
    stage.upload_matrices(matrices)?;
    let cell = scratch.as_ref().ok_or(Error::CudaExecution)?;
    let charged = stage.context.allocated_bytes();
    let mut tally = Tally::default();
    for pattern in [0, 1, 1, 2] {
        stage.pattern_round(cell, matrices, (pattern, charged), &mut tally)?;
    }
    stage.after_patterns(cell, matrices, &mut tally)?;
    Ok((tally.words, tally.differences, tally.guards))
}

fn compare_outputs(outputs: &[DeviceBuffer<'_>; 6], expected: &[Vec<u8>], tally: &mut Tally) -> Result<()> {
    for (buffer, expected) in outputs.iter().zip(expected) {
        let mut bytes = vec![0; buffer.len()];
        buffer.copy_to(&mut bytes).map_err(driver_error)?;
        tally.differences += bytes.chunks_exact(4).zip(expected.chunks_exact(4)).filter(|(a, b)| a != b).count();
        tally.words += bytes.len() / 4;
    }
    Ok(())
}

// Release every matrix (last first) and then close the scratch, keeping the first failure.
fn release_owners<'c>(matrices: Vec<DeviceBuffer<'c>>, scratch: &mut Option<RefCell<GrScratch<'c>>>) -> Result<()> {
    let mut cleanup = Ok(());
    for buffer in matrices.into_iter().rev() {
        let result = buffer.release().map_err(driver_error);
        if cleanup.is_ok() {
            cleanup = result;
        }
    }
    if let Some(scratch) = scratch.take() {
        let result = scratch.into_inner().close();
        if cleanup.is_ok() {
            cleanup = result;
        }
    }
    cleanup
}

#[test]
#[ignore = "Root-only changed persistent GR outputs, no model/old-suite replay"]
fn original_first_fixed_outputs_repeat_overwrite_abort_and_cleanup() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_GR_OUTPUT_WORKSPACE").as_deref(), Ok("yes"));
    let driver = Driver::load().expect("actual driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(160 * 1024 * 1024).expect("bounded context");
    let foreign = device.create_context(160 * 1024 * 1024).expect("foreign context");
    let binding = BindingIdentity::test_identity(); // CPU owner tag, NOT actual ModelBinding.
    let failed = Rc::new(Cell::new(false));
    let mut scratch = None;
    let mut matrices = Vec::new();
    let stage = Stage { context: &context, foreign: &foreign, binding: &binding, failed: &failed };
    let operation = run_proof(&stage, &mut scratch, &mut matrices);
    let cleanup = release_owners(matrices, &mut scratch);
    drop(scratch);
    let allocated = context.allocated_bytes();
    let foreign_allocated = foreign.allocated_bytes();
    let closed = context.close().map_err(driver_error);
    let foreign_closed = foreign.close().map_err(driver_error);
    let (words, differences, guards) = operation.expect("completed changed boundary");
    cleanup.expect("attempted all resource cleanup");
    closed.expect("context closed");
    foreign_closed.expect("foreign context closed");
    assert_eq!((allocated, foreign_allocated), (0, 0));
    assert_eq!((words, differences, guards), (564520, 0, 22));
    eprintln!(
        "GR_OUTPUT_WORKSPACE PASS exact_words={words} guards={guards} allocated0=true original_first=true \
         full_overwrite=true"
    );
}

mod fresh_read;
#[allow(unused_imports)]
use fresh_read::block;
#[allow(unused_imports)]
use fresh_read::coefficients;
#[allow(unused_imports)]
use fresh_read::fresh_inject;
#[allow(unused_imports)]
use fresh_read::fresh_read;
#[allow(unused_imports)]
use fresh_read::poison_all;
#[allow(unused_imports)]
use fresh_read::streams;
mod check_handoff;
#[allow(unused_imports)]
use check_handoff::check_handoff;
