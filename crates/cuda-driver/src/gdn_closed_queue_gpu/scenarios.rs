//! The scenarios of the changed GDN row queue proof: clean rows, ordered numerical refusals, retained batched
//! rows and the admission refusals, all on one queue.

#[allow(unused_imports)]
use super::*;

/// The whole proof on one queue of `context`; `foreign` supplies the buffers of another Context.
pub(super) fn run(context: &Context<'_>, foreign: &Context<'_>, report: &mut Report) -> Result<()> {
    let mut queue = context.gdn_row_queue()?;
    if queue.allocated_bytes() != STATUS_BYTES {
        return Err(Error::InvalidDriverValue("unexpected queue charge"));
    }
    clean_and_refused_rows(context, &mut queue, report)?;
    column_groups(context, &mut queue, report)?;
    // Program order, data flow, aliasing, context and shape admission.
    let row = Row::new(context, 7, Poison::default())?;
    let other = Row::new(foreign, 7, Poison::default())?;
    let admission = admission_refusals(context, &mut queue, [&row, &other], report);
    let cleanup = combine(row.release(), other.release());
    combine(admission, cleanup)?;
    // The queue survives every refusal above and still matches the scalar path.
    clean_pair(context, &mut queue, 4, report)?;
    queue.close()
}

fn clean_and_refused_rows(context: &Context<'_>, queue: &mut GdnRowQueue<'_>, report: &mut Report) -> Result<()> {
    // Three clean rows on one queue: statuses are reset on every drain.
    for salt in [0, 1, 2] {
        clean_pair(context, queue, salt, report)?;
    }
    // Earliest refusal in program order, then the queue stays usable.
    let cases = [
        (Poison { alpha: true, ..Poison::default() }, GdnQueueStage::Alpha),
        (Poison { conv_weights: true, ..Poison::default() }, GdnQueueStage::ConvRaw),
        (Poison { state: true, ..Poison::default() }, GdnQueueStage::NextState),
        (Poison { z: true, ..Poison::default() }, GdnQueueStage::Z),
        (Poison { alpha: true, z: true, ..Poison::default() }, GdnQueueStage::Alpha),
    ];
    for (poison, stage) in cases {
        refusal_case(context, queue, poison, stage, report)?;
        clean_pair(context, queue, 3, report)?;
    }
    Ok(())
}

/// Retained batched QKV rows: first, middle and last of a 3-row and a 64-row batch; a poisoned OTHER row is
/// irrelevant, the USED row refuses.
fn column_groups(context: &Context<'_>, queue: &mut GdnRowQueue<'_>, report: &mut Report) -> Result<()> {
    for (tokens, used) in [(3usize, 0usize), (3, 1), (3, 2), (64, 63)] {
        columns_pair(context, queue, 8, tokens, used, false, false, report)?;
        columns_pair(context, queue, 8, tokens, used, false, true, report)?;
        columns_pair(context, queue, 8, tokens, used, true, false, report)?;
        clean_pair(context, queue, 3, report)?;
    }
    Ok(())
}

fn admission_refusals(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    [row, other]: [&Row<'_>; 2],
    report: &mut Report,
) -> Result<()> {
    scan_order_refusals(queue, row, report)?;
    recurrence_refusals(queue, row, report)?;
    foreign_and_short_refusals(context, queue, other, report)?;
    fetch_refusals(queue, row, report)?;
    retained_row_refusals(context, queue, row, report)
}

fn scan_order_refusals(queue: &mut GdnRowQueue<'_>, row: &Row<'_>, report: &mut Report) -> Result<()> {
    // Convolution before the two input scans.
    let mut prefix = queue.begin()?;
    refuse(
        prefix.conv_silu(&row.history, &row.qkv, &row.weights, &row.next_history, &row.raw, &row.h),
        Error::InvalidQwenShape,
        report,
    )?;
    refuse(prefix.finish(), Error::InvalidQwenShape, report)?;
    // Q/K over a buffer that is not the convolution H output.
    let mut prefix = queue.begin()?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    prefix.conv_silu(&row.history, &row.qkv, &row.weights, &row.next_history, &row.raw, &row.h)?;
    refuse(prefix.qk_l2(&row.raw, &row.qk, EPSILON), Error::InvalidQwenShape, report)?;
    // A latched admission error still drains the admitted prefix first.
    refuse(prefix.finish(), Error::InvalidQwenShape, report)
}

fn recurrence_refusals(queue: &mut GdnRowQueue<'_>, row: &Row<'_>, report: &mut Report) -> Result<()> {
    // Recurrence whose current state and next state are one owner.
    let mut prefix = queue.begin()?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    prefix.conv_silu(&row.history, &row.qkv, &row.weights, &row.next_history, &row.raw, &row.h)?;
    prefix.qk_l2(&row.h, &row.qk, EPSILON)?;
    prefix.beta_sigmoid(&row.beta_raw, &row.sigmoid)?;
    prefix.gate_softplus(&row.alpha, &row.dt, &row.a, &row.gate)?;
    refuse(
        prefix.recurrence(&row.state, &row.qk, &row.h, &row.gate, &row.sigmoid, &row.state, &row.readout),
        Error::OutputAliasesInput,
        report,
    )?;
    refuse(prefix.finish(), Error::OutputAliasesInput, report)
}

fn foreign_and_short_refusals(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    other: &Row<'_>,
    report: &mut Report,
) -> Result<()> {
    // A buffer from another Context.
    let mut prefix = queue.begin()?;
    refuse(prefix.scan_alpha(&other.alpha), Error::ContextMismatch, report)?;
    refuse(prefix.finish(), Error::ContextMismatch, report)?;
    // A whole buffer of the wrong size.
    let short = blank(context, 47)?;
    let mut prefix = queue.begin()?;
    let result = prefix.scan_alpha(&short);
    refuse(result, Error::InvalidQwenShape, report)?;
    refuse(prefix.finish(), Error::InvalidQwenShape, report)?;
    short.release()
}

fn fetch_refusals(queue: &mut GdnRowQueue<'_>, row: &Row<'_>, report: &mut Report) -> Result<()> {
    // History fetch of a buffer that is not the convolution output,
    // a second fetch, and a finish before the program is complete.
    let mut prefix = queue.begin()?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    prefix.conv_silu(&row.history, &row.qkv, &row.weights, &row.next_history, &row.raw, &row.h)?;
    refuse(prefix.fetch_next_history(&row.history), Error::InvalidQwenShape, report)?;
    refuse(prefix.finish(), Error::InvalidQwenShape, report)?;
    let mut prefix = queue.begin()?;
    prefix.scan_alpha(&row.alpha)?;
    let incomplete = prefix.finish();
    refuse(incomplete, Error::InvalidQwenShape, report)
}

/// Retained-row admission: not a whole number of rows, a row beyond the batch, the host convolution after a column
/// scan, a different row index or owner at the convolution, and a late column scan.
fn retained_row_refusals(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    row: &Row<'_>,
    report: &mut Report,
) -> Result<()> {
    let ragged = blank(context, CHANNELS + 1)?;
    let image = upload(context, &column_image(1, 3, 1))?;
    let admission = retained_admission(queue, row, [&ragged, &image], report);
    combine(combine(admission, ragged.release()), image.release())
}

fn retained_admission(
    queue: &mut GdnRowQueue<'_>,
    row: &Row<'_>,
    [ragged, image]: [&DeviceBuffer<'_>; 2],
    report: &mut Report,
) -> Result<()> {
    column_scan_refusals(queue, [ragged, image], report)?;
    retained_host_conv(queue, row, image, report)?;
    retained_conv_columns(queue, row, image, (image, 2), report)?;
    let mut prefix = queue.begin()?;
    prefix.scan_alpha(&row.alpha)?;
    refuse(prefix.scan_qkv_columns(image, 1), Error::InvalidQwenShape, report)?;
    refuse(prefix.finish(), Error::InvalidQwenShape, report)?;
    // The retained-row conv over another owner than the scanned one.
    retained_conv_columns(queue, row, image, (ragged, 1), report)
}

/// A ragged column image and a row index past the image are refused at the scan.
fn column_scan_refusals(
    queue: &mut GdnRowQueue<'_>,
    [ragged, image]: [&DeviceBuffer<'_>; 2],
    report: &mut Report,
) -> Result<()> {
    let mut prefix = queue.begin()?;
    refuse(prefix.scan_qkv_columns(ragged, 0), Error::InvalidQwenShape, report)?;
    refuse(prefix.finish(), Error::InvalidQwenShape, report)?;
    let mut prefix = queue.begin()?;
    refuse(prefix.scan_qkv_columns(image, 3), Error::InvalidQwenShape, report)?;
    refuse(prefix.finish(), Error::InvalidQwenShape, report)
}

/// The host convolution after a column scan.
fn retained_host_conv(
    queue: &mut GdnRowQueue<'_>,
    row: &Row<'_>,
    image: &DeviceBuffer<'_>,
    report: &mut Report,
) -> Result<()> {
    let mut prefix = queue.begin()?;
    prefix.scan_qkv_columns(image, 1)?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    refuse(
        prefix.conv_silu(&row.history, &row.qkv, &row.weights, &row.next_history, &row.raw, &row.h),
        Error::InvalidQwenShape,
        report,
    )?;
    refuse(prefix.finish(), Error::InvalidQwenShape, report)
}

/// Row 1 of `image` is scanned, then the retained-row convolution runs over `conv` = (owner, row index).
fn retained_conv_columns(
    queue: &mut GdnRowQueue<'_>,
    row: &Row<'_>,
    image: &DeviceBuffer<'_>,
    conv: (&DeviceBuffer<'_>, usize),
    report: &mut Report,
) -> Result<()> {
    let mut prefix = queue.begin()?;
    prefix.scan_qkv_columns(image, 1)?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    refuse(
        prefix.conv_silu_columns(&row.history, conv.0, conv.1, &row.weights, &row.next_history, &row.raw, &row.h),
        Error::InvalidQwenShape,
        report,
    )?;
    refuse(prefix.finish(), Error::InvalidQwenShape, report)
}
