//! Moved out of the parent module by STRA-338: fn numeric_case, fn run.

#[allow(unused_imports)]
use super::*;

pub(super) fn numeric_case(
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
pub(super) fn run(context: &Context<'_>, foreign: &Context<'_>) -> Result<Report> {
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
