//! Changed GDN row transport only. The original scalar calls finish FIRST for
//! every comparison. Synthetic data does not certify a binding, row, layer or
//! model publication; it proves queued bytes, ordered refusal and cleanup.
use super::*;
use crate::Driver;

const ENABLE: &str = "LELEKA_STRA169_RUN_GDN_ROW_QUEUE";
const CHANNELS: usize = 10_240;
const HISTORY: usize = 30_720;
const STATE: usize = 786_432;
const VALUES: usize = 6_144;
const EPSILON: f32 = 1e-6;

#[derive(Default, Debug)]
struct Report {
    words: usize,
    differences: usize,
    refusals: usize,
    guards: usize,
    rows: usize,
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn upload<'a>(context: &'a Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(values.len() * 4)?;
    match buffer.copy_from(&bytes(values)) {
        Ok(()) => Ok(buffer),
        Err(primary) => combine(Err(primary), buffer.release()).map(|()| unreachable!()),
    }
}
fn blank<'a>(context: &'a Context<'_>, words: usize) -> Result<DeviceBuffer<'a>> {
    upload(context, &vec![0.0; words])
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut out = vec![0; buffer.len()];
    buffer.copy_to(&mut out)?;
    Ok(out)
}
fn pattern(count: usize, salt: usize, modulus: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 7 + salt * 13) % modulus) as f32 * scale - offset)
        .collect()
}

/// One complete row of inputs and outputs, all whole real owners.
struct Row<'a> {
    history: DeviceBuffer<'a>,
    qkv: DeviceBuffer<'a>,
    weights: DeviceBuffer<'a>,
    alpha: DeviceBuffer<'a>,
    beta_raw: DeviceBuffer<'a>,
    dt: DeviceBuffer<'a>,
    a: DeviceBuffer<'a>,
    gamma: DeviceBuffer<'a>,
    z: DeviceBuffer<'a>,
    state: DeviceBuffer<'a>,
    next_history: DeviceBuffer<'a>,
    raw: DeviceBuffer<'a>,
    h: DeviceBuffer<'a>,
    qk: DeviceBuffer<'a>,
    sigmoid: DeviceBuffer<'a>,
    gate: DeviceBuffer<'a>,
    next_state: DeviceBuffer<'a>,
    readout: DeviceBuffer<'a>,
    normalized: DeviceBuffer<'a>,
}
#[derive(Clone, Copy, Default)]
struct Poison {
    alpha: bool,
    conv_weights: bool,
    state: bool,
    z: bool,
}
impl<'a> Row<'a> {
    fn new(context: &'a Context<'_>, salt: usize, poison: Poison) -> Result<Self> {
        let nan = f32::from_bits(0x7fc0_0001);
        let mut alpha = pattern(48, salt, 17, 1.0 / 32.0, 0.25);
        if poison.alpha {
            alpha[47] = nan;
        }
        let mut weights = (0..4 * CHANNELS)
            .map(|i| [0.25, 0.5, -0.25, 0.125][(i + salt) % 4])
            .collect::<Vec<f32>>();
        if poison.conv_weights {
            weights[4 * CHANNELS - 1] = nan;
        }
        let mut state = pattern(STATE, salt, 19, 1.0 / 512.0, 0.0175);
        if poison.state {
            state[STATE - 1] = nan;
        }
        let mut z = pattern(VALUES, salt + 2, 23, 1.0 / 64.0, 0.17);
        if poison.z {
            z[VALUES - 1] = nan;
        }
        Ok(Self {
            history: upload(context, &pattern(HISTORY, salt, 13, 1.0 / 256.0, 0.0234))?,
            qkv: upload(context, &pattern(CHANNELS, salt + 1, 29, 1.0 / 64.0, 0.21))?,
            weights: upload(context, &weights)?,
            alpha: upload(context, &alpha)?,
            beta_raw: upload(context, &pattern(48, salt + 3, 11, 1.0 / 16.0, 0.3))?,
            dt: upload(context, &[-2.0; 48])?,
            a: upload(context, &[1.0; 48])?,
            gamma: upload(context, &[1.0; 128])?,
            z: upload(context, &z)?,
            state: upload(context, &state)?,
            next_history: blank(context, HISTORY)?,
            raw: blank(context, CHANNELS)?,
            h: blank(context, CHANNELS)?,
            // The retained QK slot keeps a preset positive-zero tail.
            qk: blank(context, CHANNELS)?,
            sigmoid: blank(context, 48)?,
            gate: blank(context, 48)?,
            next_state: blank(context, STATE)?,
            readout: blank(context, VALUES)?,
            normalized: blank(context, VALUES)?,
        })
    }
    fn release(self) -> Result<()> {
        let mut result = Ok(());
        for buffer in [
            self.history,
            self.qkv,
            self.weights,
            self.alpha,
            self.beta_raw,
            self.dt,
            self.a,
            self.gamma,
            self.z,
            self.state,
            self.next_history,
            self.raw,
            self.h,
            self.qk,
            self.sigmoid,
            self.gate,
            self.next_state,
            self.readout,
            self.normalized,
        ] {
            result = combine(result, buffer.release());
        }
        result
    }
    /// The whole result set that must be bit-identical between both paths.
    fn products(&self) -> Result<Vec<Vec<u8>>> {
        [
            &self.next_history,
            &self.raw,
            &self.h,
            &self.qk,
            &self.sigmoid,
            &self.gate,
            &self.next_state,
            &self.readout,
            &self.normalized,
        ]
        .into_iter()
        .map(read)
        .collect()
    }
}

/// Independent original sequence: every launch separately completed.
fn scalar(context: &Context<'_>, row: &mut Row<'_>) -> Result<()> {
    context.gdn_conv_silu_f32(
        &row.history,
        &row.qkv,
        &row.weights,
        &mut row.next_history,
        &mut row.raw,
        &mut row.h,
    )?;
    context.gdn_qk_l2_f32(&row.h, &mut row.qk, EPSILON)?;
    context.gdn_beta_sigmoid_f32(&row.beta_raw, &mut row.sigmoid)?;
    context.gdn_gate_softplus_f32(&row.alpha, &row.dt, &row.a, &mut row.gate)?;
    context.gdn_step_from_products_f32(
        &row.state,
        &row.qk,
        &row.h,
        &row.gate,
        &row.sigmoid,
        &mut row.next_state,
        &mut row.readout,
    )?;
    context.gdn_out_norm_f32(
        &row.readout,
        &row.z,
        &row.gamma,
        &mut row.normalized,
        EPSILON,
    )
}

fn queued<'q>(queue: &'q mut GdnRowQueue<'_>, row: &'q Row<'_>) -> Result<GdnRowCompletion> {
    let mut prefix = queue.begin()?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    prefix.conv_silu(
        &row.history,
        &row.qkv,
        &row.weights,
        &row.next_history,
        &row.raw,
        &row.h,
    )?;
    prefix.qk_l2(&row.h, &row.qk, EPSILON)?;
    prefix.beta_sigmoid(&row.beta_raw, &row.sigmoid)?;
    prefix.gate_softplus(&row.alpha, &row.dt, &row.a, &row.gate)?;
    prefix.recurrence(
        &row.state,
        &row.qk,
        &row.h,
        &row.gate,
        &row.sigmoid,
        &row.next_state,
        &row.readout,
    )?;
    prefix.scan_z(&row.z)?;
    prefix.out_norm(&row.readout, &row.z, &row.gamma, &row.normalized, EPSILON)?;
    prefix.fetch_next_history(&row.next_history)?;
    prefix.finish()
}

/// Same program as `queued`, but QKV is row `index` of a retained batched
/// projection output (`tokens x 10,240` words), scanned as the first stage.
fn queued_columns<'q>(
    queue: &'q mut GdnRowQueue<'_>,
    row: &'q Row<'_>,
    columns: &'q DeviceBuffer<'_>,
    index: usize,
) -> Result<GdnRowCompletion> {
    let mut prefix = queue.begin()?;
    prefix.scan_qkv_columns(columns, index)?;
    prefix.scan_alpha(&row.alpha)?;
    prefix.scan_beta_raw(&row.beta_raw)?;
    prefix.conv_silu_columns(
        &row.history,
        columns,
        index,
        &row.weights,
        &row.next_history,
        &row.raw,
        &row.h,
    )?;
    prefix.qk_l2(&row.h, &row.qk, EPSILON)?;
    prefix.beta_sigmoid(&row.beta_raw, &row.sigmoid)?;
    prefix.gate_softplus(&row.alpha, &row.dt, &row.a, &row.gate)?;
    prefix.recurrence(
        &row.state,
        &row.qk,
        &row.h,
        &row.gate,
        &row.sigmoid,
        &row.next_state,
        &row.readout,
    )?;
    prefix.scan_z(&row.z)?;
    prefix.out_norm(&row.readout, &row.z, &row.gamma, &row.normalized, EPSILON)?;
    prefix.fetch_next_history(&row.next_history)?;
    prefix.finish()
}

/// Batched host image: row `used` is the row's own QKV, every other row differs.
fn column_image(salt: usize, tokens: usize, used: usize) -> Vec<f32> {
    let mut image = Vec::with_capacity(tokens * CHANNELS);
    for row in 0..tokens {
        let source = if row == used {
            salt + 1
        } else {
            salt + 40 + row
        };
        image.extend(pattern(CHANNELS, source, 29, 1.0 / 64.0, 0.21));
    }
    image
}

/// Retained-row QKV must match the original sequence over the same row bit for
/// bit; non-finite words in OTHER rows must not matter, in the used row they
/// must refuse at the first stage.
#[allow(clippy::too_many_arguments)] // Test case selectors, not caller geometry.
fn columns_pair(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    salt: usize,
    tokens: usize,
    used: usize,
    poison_used: bool,
    poison_other: bool,
    report: &mut Report,
) -> Result<()> {
    let nan = f32::from_bits(0x7fc0_0001);
    let mut image = column_image(salt, tokens, used);
    if poison_used {
        image[used * CHANNELS + 17] = nan;
    }
    if poison_other {
        let other = (used + 1) % tokens;
        image[other * CHANNELS + 3] = nan;
    }
    let mut old = Row::new(context, salt, Poison::default())?;
    let actual = Row::new(context, salt, Poison::default())?;
    let columns = upload(context, &image)?;
    let operation = (|| {
        scalar(context, &mut old)?;
        let expected = old.products()?;
        let completion = queued_columns(queue, &actual, &columns, used)?;
        report.guards += 1;
        if poison_used {
            if completion.numerical_refusal() == Some(GdnQueueStage::Qkv) {
                report.refusals += 1;
            } else {
                report.differences += 1;
            }
            return Ok(());
        }
        let history = completion
            .into_next_history()
            .map_err(|_| Error::InvalidDriverValue("unexpected GDN column refusal"))?;
        let found = actual.products()?;
        compare(&expected, &found, report);
        if bytes(&history) != found[0] {
            report.differences += 1;
        }
        report.rows += 1;
        Ok(())
    })();
    combine(
        combine(combine(operation, old.release()), actual.release()),
        columns.release(),
    )
}

fn compare(old: &[Vec<u8>], actual: &[Vec<u8>], report: &mut Report) {
    assert_eq!(old.len(), actual.len());
    for (a, b) in old.iter().zip(actual) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            report.words += 1;
            report.differences += usize::from(x != y);
        }
    }
}

/// A clean row on the SAME queue must match the original sequence bit for bit.
fn clean_pair(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    salt: usize,
    report: &mut Report,
) -> Result<()> {
    let mut old = Row::new(context, salt, Poison::default())?;
    let actual = Row::new(context, salt, Poison::default())?;
    let operation = (|| {
        scalar(context, &mut old)?;
        let expected = old.products()?;
        let completion = queued(queue, &actual)?;
        if completion.numerical_refusal().is_some() {
            return Err(Error::InvalidDriverValue("unexpected GDN row refusal"));
        }
        let history = completion
            .into_next_history()
            .map_err(|_| Error::InvalidDriverValue("missing GDN next history"))?;
        let found = actual.products()?;
        compare(&expected, &found, report);
        // The fetched canonical history is exactly the next-history owner.
        if bytes(&history) != found[0] {
            report.differences += 1;
        }
        report.rows += 1;
        Ok(())
    })();
    combine(combine(operation, old.release()), actual.release())
}

fn refusal_case(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    poison: Poison,
    expected: GdnQueueStage,
    report: &mut Report,
) -> Result<()> {
    let row = Row::new(context, 5, poison)?;
    let operation = (|| {
        let completion = queued(queue, &row)?;
        report.guards += 1;
        if completion.numerical_refusal() != Some(expected)
            || completion.into_next_history().err() != Some(expected)
        {
            report.differences += 1;
        } else {
            report.refusals += 1;
        }
        Ok(())
    })();
    combine(operation, row.release())
}

fn refuse<T>(result: Result<T>, expected: Error, report: &mut Report) -> Result<()> {
    report.guards += 1;
    match result {
        Err(error) if error == expected => {
            report.refusals += 1;
            Ok(())
        }
        Ok(_) => {
            report.differences += 1;
            Ok(())
        }
        Err(error) => Err(error),
    }
}

#[test]
#[ignore = "Root-only changed GDN row queue proof: exact scalar equivalence, ordered refusal, cleanup"]
fn queued_gdn_row_matches_scalar_calls_orders_refusals_and_cleans_up() {
    assert_eq!(std::env::var(ENABLE).as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(256 * 1024 * 1024).unwrap();
    let foreign = device.create_context(64 * 1024 * 1024).unwrap();
    let mut report = Report::default();
    let result = (|| -> Result<()> {
        let mut queue = context.gdn_row_queue()?;
        if queue.allocated_bytes() != STATUS_BYTES {
            return Err(Error::InvalidDriverValue("unexpected queue charge"));
        }
        // Three clean rows on one queue: statuses are reset on every drain.
        for salt in [0, 1, 2] {
            clean_pair(&context, &mut queue, salt, &mut report)?;
        }
        // Earliest refusal in program order, then the queue stays usable.
        let cases = [
            (
                Poison {
                    alpha: true,
                    ..Poison::default()
                },
                GdnQueueStage::Alpha,
            ),
            (
                Poison {
                    conv_weights: true,
                    ..Poison::default()
                },
                GdnQueueStage::ConvRaw,
            ),
            (
                Poison {
                    state: true,
                    ..Poison::default()
                },
                GdnQueueStage::NextState,
            ),
            (
                Poison {
                    z: true,
                    ..Poison::default()
                },
                GdnQueueStage::Z,
            ),
            (
                Poison {
                    alpha: true,
                    z: true,
                    ..Poison::default()
                },
                GdnQueueStage::Alpha,
            ),
        ];
        for (poison, stage) in cases {
            refusal_case(&context, &mut queue, poison, stage, &mut report)?;
            clean_pair(&context, &mut queue, 3, &mut report)?;
        }
        // Retained batched QKV rows: first, middle and last of a 3-row and a
        // 64-row batch; a poisoned OTHER row is irrelevant, the USED row refuses.
        for (tokens, used) in [(3usize, 0usize), (3, 1), (3, 2), (64, 63)] {
            columns_pair(
                &context,
                &mut queue,
                8,
                tokens,
                used,
                false,
                false,
                &mut report,
            )?;
            columns_pair(
                &context,
                &mut queue,
                8,
                tokens,
                used,
                false,
                true,
                &mut report,
            )?;
            columns_pair(
                &context,
                &mut queue,
                8,
                tokens,
                used,
                true,
                false,
                &mut report,
            )?;
            clean_pair(&context, &mut queue, 3, &mut report)?;
        }
        // Program order, data flow, aliasing, context and shape admission.
        let row = Row::new(&context, 7, Poison::default())?;
        let other = Row::new(&foreign, 7, Poison::default())?;
        let admission = (|| -> Result<()> {
            // Convolution before the two input scans.
            let mut prefix = queue.begin()?;
            refuse(
                prefix.conv_silu(
                    &row.history,
                    &row.qkv,
                    &row.weights,
                    &row.next_history,
                    &row.raw,
                    &row.h,
                ),
                Error::InvalidQwenShape,
                &mut report,
            )?;
            refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
            // Q/K over a buffer that is not the convolution H output.
            let mut prefix = queue.begin()?;
            prefix.scan_alpha(&row.alpha)?;
            prefix.scan_beta_raw(&row.beta_raw)?;
            prefix.conv_silu(
                &row.history,
                &row.qkv,
                &row.weights,
                &row.next_history,
                &row.raw,
                &row.h,
            )?;
            refuse(
                prefix.qk_l2(&row.raw, &row.qk, EPSILON),
                Error::InvalidQwenShape,
                &mut report,
            )?;
            // A latched admission error still drains the admitted prefix first.
            refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
            // Recurrence whose current state and next state are one owner.
            let mut prefix = queue.begin()?;
            prefix.scan_alpha(&row.alpha)?;
            prefix.scan_beta_raw(&row.beta_raw)?;
            prefix.conv_silu(
                &row.history,
                &row.qkv,
                &row.weights,
                &row.next_history,
                &row.raw,
                &row.h,
            )?;
            prefix.qk_l2(&row.h, &row.qk, EPSILON)?;
            prefix.beta_sigmoid(&row.beta_raw, &row.sigmoid)?;
            prefix.gate_softplus(&row.alpha, &row.dt, &row.a, &row.gate)?;
            refuse(
                prefix.recurrence(
                    &row.state,
                    &row.qk,
                    &row.h,
                    &row.gate,
                    &row.sigmoid,
                    &row.state,
                    &row.readout,
                ),
                Error::OutputAliasesInput,
                &mut report,
            )?;
            refuse(prefix.finish(), Error::OutputAliasesInput, &mut report)?;
            // A buffer from another Context.
            let mut prefix = queue.begin()?;
            refuse(
                prefix.scan_alpha(&other.alpha),
                Error::ContextMismatch,
                &mut report,
            )?;
            refuse(prefix.finish(), Error::ContextMismatch, &mut report)?;
            // A whole buffer of the wrong size.
            let short = blank(&context, 47)?;
            let mut prefix = queue.begin()?;
            let result = prefix.scan_alpha(&short);
            refuse(result, Error::InvalidQwenShape, &mut report)?;
            refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
            short.release()?;
            // History fetch of a buffer that is not the convolution output,
            // a second fetch, and a finish before the program is complete.
            let mut prefix = queue.begin()?;
            prefix.scan_alpha(&row.alpha)?;
            prefix.scan_beta_raw(&row.beta_raw)?;
            prefix.conv_silu(
                &row.history,
                &row.qkv,
                &row.weights,
                &row.next_history,
                &row.raw,
                &row.h,
            )?;
            refuse(
                prefix.fetch_next_history(&row.history),
                Error::InvalidQwenShape,
                &mut report,
            )?;
            refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
            let mut prefix = queue.begin()?;
            prefix.scan_alpha(&row.alpha)?;
            let incomplete = prefix.finish();
            refuse(incomplete, Error::InvalidQwenShape, &mut report)?;
            // Retained-row admission: not a whole number of rows, a row beyond
            // the batch, the host convolution after a column scan, a different
            // row index or owner at the convolution, and a late column scan.
            let ragged = blank(&context, CHANNELS + 1)?;
            let image = upload(&context, &column_image(1, 3, 1))?;
            let admission = (|| -> Result<()> {
                let mut prefix = queue.begin()?;
                refuse(
                    prefix.scan_qkv_columns(&ragged, 0),
                    Error::InvalidQwenShape,
                    &mut report,
                )?;
                refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
                let mut prefix = queue.begin()?;
                refuse(
                    prefix.scan_qkv_columns(&image, 3),
                    Error::InvalidQwenShape,
                    &mut report,
                )?;
                refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
                let mut prefix = queue.begin()?;
                prefix.scan_qkv_columns(&image, 1)?;
                prefix.scan_alpha(&row.alpha)?;
                prefix.scan_beta_raw(&row.beta_raw)?;
                refuse(
                    prefix.conv_silu(
                        &row.history,
                        &row.qkv,
                        &row.weights,
                        &row.next_history,
                        &row.raw,
                        &row.h,
                    ),
                    Error::InvalidQwenShape,
                    &mut report,
                )?;
                refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
                let mut prefix = queue.begin()?;
                prefix.scan_qkv_columns(&image, 1)?;
                prefix.scan_alpha(&row.alpha)?;
                prefix.scan_beta_raw(&row.beta_raw)?;
                refuse(
                    prefix.conv_silu_columns(
                        &row.history,
                        &image,
                        2,
                        &row.weights,
                        &row.next_history,
                        &row.raw,
                        &row.h,
                    ),
                    Error::InvalidQwenShape,
                    &mut report,
                )?;
                refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
                let mut prefix = queue.begin()?;
                prefix.scan_alpha(&row.alpha)?;
                refuse(
                    prefix.scan_qkv_columns(&image, 1),
                    Error::InvalidQwenShape,
                    &mut report,
                )?;
                refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)?;
                // The retained-row conv over another owner than the scanned one.
                let mut prefix = queue.begin()?;
                prefix.scan_qkv_columns(&image, 1)?;
                prefix.scan_alpha(&row.alpha)?;
                prefix.scan_beta_raw(&row.beta_raw)?;
                refuse(
                    prefix.conv_silu_columns(
                        &row.history,
                        &ragged,
                        1,
                        &row.weights,
                        &row.next_history,
                        &row.raw,
                        &row.h,
                    ),
                    Error::InvalidQwenShape,
                    &mut report,
                )?;
                refuse(prefix.finish(), Error::InvalidQwenShape, &mut report)
            })();
            combine(combine(admission, ragged.release()), image.release())
        })();
        let cleanup = combine(row.release(), other.release());
        combine(admission, cleanup)?;
        // The queue survives every refusal above and still matches the scalar path.
        clean_pair(&context, &mut queue, 4, &mut report)?;
        queue.close()
    })();
    let allocated = (context.allocated_bytes(), foreign.allocated_bytes());
    let closes = (context.close(), foreign.close());
    result.expect("completed changed GDN row queue proof");
    assert!(closes.0.is_ok() && closes.1.is_ok());
    assert_eq!(allocated, (0, 0));
    assert_eq!(report.differences, 0, "{report:?}");
    // 3 + 5 clean rows after refusals + 1 final + per column group (12 clean_pair-or-columns).
    assert_eq!(report.rows, 9 + 4 * (2 + 1));
    println!(
        "GDN_ROW_QUEUE PASS rows={} exact_words={} refusals={} guards={} allocated0=true",
        report.rows, report.words, report.refusals, report.guards
    );
}
