//! The whole-program case list of the MoE prefill smoke, split out of the test entry by STRA-338.

use super::{
    Captured, Cell, Context, HostGemm, MOE_BATCH_MAX_TOKENS, MoeBatchStage, MoePrefillBatch, Poison, RefCell, Result,
    SLOT_BYTES, STATUS_BYTES, Window, mismatch, run_case,
};

pub(super) fn run_program_cases(context: &Context<'_>) -> Result<()> {
    let mut batch = context.moe_prefill_batch()?;
    if batch.allocated_bytes() != STATUS_BYTES + SLOT_BYTES {
        return mismatch("unexpected owner charge");
    }
    let clean = Poison::default();
    window_cases(context, &mut batch, clean)?;
    admission_refusals(&mut batch, clean)?;
    batch.close()
}
fn window_cases(context: &Context<'_>, batch: &mut MoePrefillBatch<'_>, clean: Poison) -> Result<()> {
    // Router only + shared, combine, lo passes, and the bounds of one window.
    run_case(context, batch, Window::new(3, true, false, None), clean)?;
    run_case(context, batch, Window::new(64, false, false, None), clean)?;
    run_case(context, batch, Window::new(9, true, true, None), clean)?;
    run_case(context, batch, Window::new(1, true, false, None), clean)?;
    // Earliest stage in program order wins and the owner stays usable.
    let logits_and_sg = Poison { logits: true, sg: true, ..clean };
    run_case(context, batch, Window::new(4, false, false, Some(MoeBatchStage::Logits)), logits_and_sg)?;
    run_case(context, batch, Window::new(4, false, false, Some(MoeBatchStage::Sg)), Poison { sg: true, ..clean })?;
    run_case(context, batch, Window::new(4, true, false, Some(MoeBatchStage::Bo)), Poison { dm: true, ..clean })?;
    run_case(context, batch, Window::new(3, true, false, None), clean)
}
/// Admission refusals leave nothing behind.
fn admission_refusals(batch: &mut MoePrefillBatch<'_>, clean: Poison) -> Result<()> {
    let idle = HostGemm { poison: clean, captured: RefCell::new(Captured::default()), calls: Cell::new(0) };
    if batch.begin(0, &idle).is_ok() || batch.begin(MOE_BATCH_MAX_TOKENS + 1, &idle).is_ok() {
        return mismatch("token bounds not enforced");
    }
    Ok(())
}
