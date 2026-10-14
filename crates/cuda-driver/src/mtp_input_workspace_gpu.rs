//! Changed input transport only. Original scalar calls finish FIRST.
//! Synthetic weights do not certify a binding, frame, KV or model publication.
use super::*;
use crate::Driver;
const ENABLE: &str = "LELEKA_STRA172_RUN_MTP_INPUT_PREFIX";
#[derive(Default, Debug)]
struct Report {
    products: usize,
    words: usize,
    differences: usize,
    guards: usize,
    refusals: usize,
    numeric: usize,
    witness_errors: usize,
}
#[derive(Debug, PartialEq, Eq)]
struct Numeric {
    error: MtpInputRefusal,
    stage: &'static str,
}
type Observed = std::result::Result<Vec<Vec<u8>>, Numeric>;
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    match buffer.copy_from(bytes) {
        Ok(()) => Ok(buffer),
        Err(primary) => combine(Err(primary), buffer.release()),
    }
}
fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
fn full_finite(bytes: &[u8]) -> bool {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .all(|b| f32::from_le_bytes(*b).is_finite())
}
fn raw(salt: usize) -> Vec<u8> {
    let mut bytes = vec![0; 6_963_200];
    for (i, block) in bytes.chunks_exact_mut(34).enumerate() {
        block[..2].copy_from_slice(&0x1400u16.to_le_bytes());
        for (j, value) in block[2..].iter_mut().enumerate() {
            *value = (((i * 7 + j * 13 + salt) % 63) as i8 - 31) as u8;
        }
    }
    bytes
}
fn inputs(case: usize) -> (Vec<f32>, Vec<f32>) {
    let make = |i: usize| {
        if case == 2 {
            f32::from_bits(if i.is_multiple_of(2) { 0x8000_0000 } else { 0 })
        } else {
            ((i * 13 + case * 11) % 47) as f32 / 16.0 - 1.5
        }
    };
    (
        (0usize..2560).map(make).collect(),
        (0usize..10240).map(|i| make(i + 31)).collect(),
    )
}
fn compare(old: &[u8], actual: &[u8], report: &mut Report) {
    report.products += 1;
    report.witness_errors +=
        usize::from(old.len() != actual.len() || !full_finite(old) || !full_finite(actual));
    for (a, b) in old.as_chunks::<4>().0.iter().zip(actual.as_chunks::<4>().0) {
        report.words += 1;
        report.differences += usize::from(a != b);
    }
}
fn refuse<T>(result: Result<T>, expected: Error, report: &mut Report) -> Result<()> {
    report.guards += 1;
    match result {
        Err(error) if error == expected => {
            report.refusals += 1;
            Ok(())
        }
        Ok(_) => {
            report.witness_errors += 1;
            Ok(())
        }
        Err(error) => Err(error),
    }
}
// Independent original allocation/upload/projection/full readback sequence.
// H0..3 each use a real whole 10240B activation owner, not candidate subspans.
fn original(
    context: &Context<'_>,
    embedding: &[f32],
    streams: &[f32],
    weights: [&DeviceBuffer<'_>; 7],
) -> Result<Observed> {
    let mut owned = Vec::new();
    let operation = (|| {
        owned.push(upload(context, &bytes(embedding))?);
        owned.push(upload(context, &bytes(streams))?);
        for size in [10240, 10240, 40960, 10240, 10240, 40960, 40960] {
            owned.push(context.allocate(size)?);
        }
        let mut products = Vec::new();
        let [e, r, en, e2, hn, h_input, h_output, h2, out] = owned.as_mut_slice() else {
            return Err(Error::InvalidQwenShape);
        };
        context.mtp_embedding_norm_f32(e, weights[0], en)?;
        let value = read(en)?;
        if !full_finite(&value) {
            return Ok(Err(Numeric {
                error: MtpInputRefusal::NonFinite,
                stage: STAGES[0],
            }));
        }
        products.push(value);
        let spec = ProjectionSpec {
            kind: ProjectionKind::Dense(DenseFormat::Q8_0),
            rows: 2560,
            columns: 2560,
        };
        match context.project_q8_1(weights[1], en, e2, spec) {
            Err(Error::InvalidQ8Activation) => {
                return Ok(Err(Numeric {
                    error: MtpInputRefusal::InvalidQ8Activation,
                    stage: STAGES[1],
                }));
            }
            result => result?,
        }
        let value = read(e2)?;
        if !full_finite(&value) {
            return Ok(Err(Numeric {
                error: MtpInputRefusal::NonFinite,
                stage: STAGES[2],
            }));
        }
        products.push(value);
        context.mtp_hidden_norm_f32(r, weights[2], hn)?;
        let hidden = read(hn)?;
        if !full_finite(&hidden) {
            return Ok(Err(Numeric {
                error: MtpInputRefusal::NonFinite,
                stage: STAGES[3],
            }));
        }
        products.push(hidden.clone());
        let mut joined = Vec::new();
        for (i, weight) in weights[3..].iter().enumerate() {
            h_input.copy_from(&hidden[i * 10240..(i + 1) * 10240])?;
            match context.project_q8_1(weight, h_input, h_output, spec) {
                Err(Error::InvalidQ8Activation) => {
                    return Ok(Err(Numeric {
                        error: MtpInputRefusal::InvalidQ8Activation,
                        stage: STAGES[4 + 2 * i],
                    }));
                }
                result => result?,
            }
            let value = read(h_output)?;
            if !full_finite(&value) {
                return Ok(Err(Numeric {
                    error: MtpInputRefusal::NonFinite,
                    stage: STAGES[5 + 2 * i],
                }));
            }
            joined.extend_from_slice(&value);
            products.push(value);
        }
        h2.copy_from(&joined)?;
        context.mtp_broadcast_f32(h2, e2, out)?;
        let value = read(out)?;
        if !full_finite(&value) {
            return Ok(Err(Numeric {
                error: MtpInputRefusal::NonFinite,
                stage: STAGES[12],
            }));
        }
        products.push(value);
        Ok(Ok(products))
    })();
    let mut cleanup = Ok(());
    for buffer in owned {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
fn queue<'a, 'ctx>(
    workspace: &'a mut MtpInputWorkspace<'ctx>,
    embedding: &[f32],
    streams: &[f32],
    weights: [&'a DeviceBuffer<'a>; 7],
) -> Result<MtpInputCompletion<'a, 'ctx>> {
    let mut prefix = workspace.begin(embedding, streams)?;
    prefix.embedding_norm(weights[0])?;
    prefix.embedding_projection(weights[1])?;
    prefix.hidden_norm(weights[2])?;
    for weight in &weights[3..] {
        prefix.hidden_projection(weight)?;
    }
    prefix.finish()
}
fn finite_case(
    workspace: &mut MtpInputWorkspace<'_>,
    context: &Context<'_>,
    weights: [&DeviceBuffer<'_>; 7],
    case: usize,
    report: &mut Report,
) -> Result<()> {
    let (embedding, streams) = inputs(case);
    let old = original(context, &embedding, &streams, weights)?
        .map_err(|_| Error::InvalidDriverValue("original finite MTP corpus"))?;
    let before = context.allocated_bytes();
    let completed = queue(workspace, &embedding, &streams, weights)?;
    report.witness_errors +=
        usize::from(completed.numerical_refusal().is_some() || completed.statuses != [0; 13]);
    let mut actual = Vec::new();
    for index in [2usize, 3, 4] {
        actual.push(read(completed.workspace.buffer(index)?)?);
    }
    let h2 = read(completed.workspace.buffer(5)?)?;
    for chunk in h2.chunks_exact(10240) {
        actual.push(chunk.to_vec());
    }
    actual.push(read(completed.workspace.buffer(6)?)?);
    for (old, actual) in old.iter().zip(&actual) {
        compare(old, actual, report);
    }
    let final_values = completed
        .into_streams()
        .map_err(|_| Error::InvalidDriverValue("finite MTP completion"))?;
    report.witness_errors += usize::from(
        bytes(&final_values) != old[7]
            || context.allocated_bytes() != before
            || workspace.is_failed(),
    );
    Ok(())
}
fn numeric_case(
    workspace: &mut MtpInputWorkspace<'_>,
    context: &Context<'_>,
    weights: [&DeviceBuffer<'_>; 7],
    expected: Numeric,
    report: &mut Report,
) -> Result<()> {
    let (embedding, streams) = inputs(0);
    // Original refusal occurs FIRST at its original full product/status seam.
    let old = original(context, &embedding, &streams, weights)?;
    report.witness_errors += usize::from(old != Err(expected));
    let completed = queue(workspace, &embedding, &streams, weights)?;
    let numeric = completed.numerical_refusal();
    let stage = completed.refusal_stage();
    let actual = numeric
        .zip(stage)
        .map(|(error, stage)| Numeric { error, stage });
    // The old observed refusal also supplies the expected stage independently.
    let expected = match old {
        Err(value) => value,
        Ok(_) => return Err(Error::InvalidDriverValue("original numerical corpus")),
    };
    report.witness_errors += usize::from(actual.as_ref() != Some(&expected));
    report.witness_errors +=
        usize::from(completed.into_streams() != Err(expected.error) || workspace.is_failed());
    report.numeric += 1;
    Ok(())
}
fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
    let mut workspace = None;
    let mut owned = Vec::new();
    let mut report = Report::default();
    let operation = (|| {
        let gamma_e = vec![1.0; 2560];
        let gamma_h = vec![1.0; 10240];
        let e = raw(11);
        let h = raw(79);
        for data in [bytes(&gamma_e), e.clone(), bytes(&gamma_h), h.clone()] {
            owned.push(upload(context, &data)?);
        }
        let mut en_bad = gamma_e.clone();
        en_bad[2559] = f32::INFINITY;
        owned.push(upload(context, &bytes(&en_bad))?);
        let en_quant = vec![1.0e30; 2560];
        owned.push(upload(context, &bytes(&en_quant))?);
        let mut hn_bad = gamma_h.clone();
        hn_bad[10239] = f32::NAN;
        owned.push(upload(context, &bytes(&hn_bad))?);
        let mut e_bad = e.clone();
        e_bad[6_963_166..6_963_168].copy_from_slice(&0x7c00u16.to_le_bytes());
        owned.push(upload(context, &e_bad)?);
        let mut h_bad = h.clone();
        h_bad[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        owned.push(upload(context, &h_bad)?);
        owned.push(upload(foreign, &bytes(&gamma_e))?);
        owned.push(context.allocate(10236)?);
        workspace = Some(context.mtp_input_workspace()?);
        let ws = workspace.as_mut().ok_or(Error::ContextPoisoned)?;
        report.witness_errors += usize::from(ws.allocated_bytes() != TOTAL);
        let good = [
            &owned[0], &owned[1], &owned[2], &owned[3], &owned[3], &owned[3], &owned[3],
        ];
        for case in [0usize, 1, 2, 0] {
            finite_case(ws, context, good, case, &mut report)?;
        }
        for (weight, index, error, stage) in [
            (4usize, 0usize, MtpInputRefusal::NonFinite, STAGES[0]),
            (5, 0, MtpInputRefusal::InvalidQ8Activation, STAGES[1]),
            (6, 2, MtpInputRefusal::NonFinite, STAGES[3]),
            (7, 1, MtpInputRefusal::NonFinite, STAGES[2]),
            (8, 6, MtpInputRefusal::NonFinite, STAGES[11]),
        ] {
            let mut bad = good;
            bad[index] = &owned[weight];
            numeric_case(ws, context, bad, Numeric { error, stage }, &mut report)?;
            finite_case(ws, context, good, 1, &mut report)?;
        }
        let (embedding, streams) = inputs(0);
        refuse(
            ws.begin(&embedding[..2559], &streams),
            Error::InvalidQwenShape,
            &mut report,
        )?;
        let mut bad_input = embedding.clone();
        bad_input[2559] = f32::INFINITY;
        refuse(
            ws.begin(&bad_input, &streams),
            Error::InvalidDriverValue("MTP input finite source"),
            &mut report,
        )?;
        let mut empty = ws.begin(&embedding, &streams)?;
        refuse(
            empty.hidden_norm(&owned[2]),
            Error::InvalidQwenShape,
            &mut report,
        )?;
        refuse(empty.drain_prefix(), Error::InvalidQwenShape, &mut report)?;
        let mut first = ws.begin(&embedding, &streams)?;
        refuse(
            first.embedding_norm(&owned[9]),
            Error::ContextMismatch,
            &mut report,
        )?;
        refuse(first.drain_prefix(), Error::ContextMismatch, &mut report)?;
        let mut short = ws.begin(&embedding, &streams)?;
        refuse(
            short.embedding_norm(&owned[10]),
            Error::InvalidQwenShape,
            &mut report,
        )?;
        refuse(short.drain_prefix(), Error::InvalidQwenShape, &mut report)?;
        // Earlier genuine full EN finite refusal beats a later real foreign E.
        let old = original(
            context,
            &embedding,
            &streams,
            [
                &owned[4], &owned[1], &owned[2], &owned[3], &owned[3], &owned[3], &owned[3],
            ],
        )?;
        report.witness_errors += usize::from(
            old != Err(Numeric {
                error: MtpInputRefusal::NonFinite,
                stage: STAGES[0],
            }),
        );
        let mut prefix = ws.begin(&embedding, &streams)?;
        prefix.embedding_norm(&owned[4])?;
        refuse(
            prefix.embedding_projection(&owned[9]),
            Error::ContextMismatch,
            &mut report,
        )?;
        report.witness_errors +=
            usize::from(prefix.drain_prefix()? != Some(MtpInputRefusal::NonFinite));
        report.numeric += 1;
        // Finite earlier work preserves the later actual extent error after drain.
        let mut prefix = ws.begin(&embedding, &streams)?;
        prefix.embedding_norm(&owned[0])?;
        prefix.embedding_projection(&owned[1])?;
        prefix.hidden_norm(&owned[2])?;
        for _ in 0..3 {
            prefix.hidden_projection(&owned[3])?;
        }
        refuse(
            prefix.hidden_projection(&owned[10]),
            Error::InvalidQwenShape,
            &mut report,
        )?;
        refuse(prefix.drain_prefix(), Error::InvalidQwenShape, &mut report)?;
        finite_case(ws, context, good, 0, &mut report)?;
        Ok(report)
    })();
    let mut cleanup = workspace.take().map_or(Ok(()), MtpInputWorkspace::close);
    drop(workspace);
    for buffer in owned {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
#[test]
#[ignore = "Root schedules the changed admitted-prefix transport only"]
fn original_first_mtp_input_prefix_products_status_order_and_cleanup() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(256 * 1024 * 1024).expect("Context");
    let foreign = match device.create_context(1024 * 1024) {
        Ok(value) => value,
        Err(primary) => {
            let cleanup = context.close();
            panic!("foreign {primary:?}; cleanup={cleanup:?}");
        }
    };
    let budget = match device.create_context(TOTAL + RESERVE - 1) {
        Ok(value) => value,
        Err(primary) => {
            let cleanup = combine(context.close(), foreign.close());
            panic!("budget {primary:?}; cleanup={cleanup:?}");
        }
    };
    let operation = (|| {
        let mut report = run(&context, &foreign)?;
        refuse(
            budget.mtp_input_workspace(),
            Error::BudgetExceeded,
            &mut report,
        )?;
        Ok(report)
    })();
    let allocated = context.allocated_bytes();
    let other = foreign.allocated_bytes();
    let budget_bytes = budget.allocated_bytes();
    let poisoned = context.is_poisoned() || foreign.is_poisoned() || budget.is_poisoned();
    let cleanup = combine(combine(context.close(), foreign.close()), budget.close());
    let report = combine(operation, cleanup).expect("MTP input fixture and all Context cleanup");
    assert_eq!(allocated, 0);
    assert_eq!(other, 0);
    assert_eq!(budget_bytes, 0);
    assert!(!poisoned);
    assert_eq!(report.products, 80);
    assert_eq!(report.words, 358400);
    assert_eq!(report.differences, 0);
    assert_eq!(report.witness_errors, 0);
    assert_eq!(report.numeric, 6);
    assert_eq!(report.guards, report.refusals);
    eprintln!(
        "MTP-INPUT-PREFIX {report:?}; device_bytes={TOTAL}; statuses=13; cleanup=0; component_only=true"
    );
}
