//! Fixtures and the original reference of the MTP input GPU test: byte helpers, inputs, comparison and refusal
//! checks, the independent scalar sequence of norms, projections and broadcast, and the queued candidate readback.

use super::{
    Context, DenseFormat, DeviceBuffer, Error, MtpInputCompletion, MtpInputRefusal, MtpInputWorkspace, Numeric,
    Observed, ProjectionKind, ProjectionSpec, Report, Result, STAGES, combine,
};

pub(super) fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    match buffer.copy_from(bytes) {
        Ok(()) => Ok(buffer),
        Err(primary) => combine(Err(primary), buffer.release()),
    }
}
pub(super) fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes)?;
    Ok(bytes)
}
pub(super) fn full_finite(bytes: &[u8]) -> bool {
    bytes.as_chunks::<4>().0.iter().all(|b| f32::from_le_bytes(*b).is_finite())
}
pub(super) fn raw(salt: usize) -> Vec<u8> {
    let mut bytes = vec![0; 6_963_200];
    for (i, block) in bytes.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        block[..2].copy_from_slice(&0x1400u16.to_le_bytes());
        for (j, value) in block[2..].iter_mut().enumerate() {
            *value = (((i * 7 + j * 13 + salt) % 63) as i8 - 31) as u8;
        }
    }
    bytes
}
pub(super) fn inputs(case: usize) -> (Vec<f32>, Vec<f32>) {
    let make = |i: usize| {
        if case == 2 {
            f32::from_bits(if i.is_multiple_of(2) { 0x8000_0000 } else { 0 })
        } else {
            ((i * 13 + case * 11) % 47) as f32 / 16.0 - 1.5
        }
    };
    ((0usize..2560).map(make).collect(), (0usize..10240).map(|i| make(i + 31)).collect())
}
pub(super) fn compare(old: &[u8], actual: &[u8], report: &mut Report) {
    report.products += 1;
    report.witness_errors += usize::from(old.len() != actual.len() || !full_finite(old) || !full_finite(actual));
    for (a, b) in old.as_chunks::<4>().0.iter().zip(actual.as_chunks::<4>().0) {
        report.words += 1;
        report.differences += usize::from(a != b);
    }
}
pub(super) fn refuse<T>(result: Result<T>, expected: Error, report: &mut Report) -> Result<()> {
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
/// Independent original allocation/upload/projection/full readback sequence.
// H0..3 each use a real whole 10240B activation owner, not candidate subspans.
pub(super) fn original(
    context: &Context<'_>,
    embedding: &[f32],
    streams: &[f32],
    weights: [&DeviceBuffer<'_>; 7],
) -> Result<Observed> {
    let mut owned = Vec::new();
    let operation = original_products(context, (embedding, streams), weights, &mut owned);
    let mut cleanup = Ok(());
    for buffer in owned {
        cleanup = combine(cleanup, buffer.release());
    }
    combine(operation, cleanup)
}
type Step<T> = Result<std::result::Result<T, Numeric>>;
macro_rules! numeric {
    ($step:expr) => {
        match $step? {
            Ok(value) => value,
            Err(stop) => return Ok(Err(stop)),
        }
    };
}
const SPEC: ProjectionSpec =
    ProjectionSpec { kind: ProjectionKind::Dense(DenseFormat::Q8_0), rows: 2560, columns: 2560 };
fn original_products<'a>(
    context: &'a Context<'_>,
    (embedding, streams): (&[f32], &[f32]),
    weights: [&DeviceBuffer<'_>; 7],
    owned: &mut Vec<DeviceBuffer<'a>>,
) -> Result<Observed> {
    owned.push(upload(context, &bytes(embedding))?);
    owned.push(upload(context, &bytes(streams))?);
    for size in [10240, 10240, 40960, 10240, 10240, 40960, 40960] {
        owned.push(context.allocate(size)?);
    }
    let [e, r, en, e2, hn, h_input, h_output, h2, out] = owned.as_mut_slice() else {
        return Err(Error::InvalidQwenShape);
    };
    let mut products = Vec::new();
    let (norm, projected) = numeric!(embedding_products(context, [e, en, e2], weights));
    products.push(norm);
    products.push(projected);
    let hidden = numeric!(hidden_norm_product(context, [r, hn], weights[2]));
    products.push(hidden.clone());
    let (mut projections, joined) =
        numeric!(hidden_projection_products(context, [h_input, h_output], &hidden, weights));
    products.append(&mut projections);
    products.push(numeric!(broadcast_product(context, [h2, e2, out], &joined)));
    Ok(Ok(products))
}
fn broadcast_product(context: &Context<'_>, [h2, e2, out]: [&mut DeviceBuffer<'_>; 3], joined: &[u8]) -> Step<Vec<u8>> {
    h2.copy_from(joined)?;
    context.mtp_broadcast_f32(h2, e2, out)?;
    let value = read(out)?;
    if !full_finite(&value) {
        return Ok(Err(Numeric { error: MtpInputRefusal::NonFinite, stage: STAGES[12] }));
    }
    Ok(Ok(value))
}
fn embedding_products(
    context: &Context<'_>,
    [e, en, e2]: [&mut DeviceBuffer<'_>; 3],
    weights: [&DeviceBuffer<'_>; 7],
) -> Step<(Vec<u8>, Vec<u8>)> {
    context.mtp_embedding_norm_f32(e, weights[0], en)?;
    let norm = read(en)?;
    if !full_finite(&norm) {
        return Ok(Err(Numeric { error: MtpInputRefusal::NonFinite, stage: STAGES[0] }));
    }
    match context.project_q8_1(weights[1], en, e2, SPEC) {
        Err(Error::InvalidQ8Activation) => {
            return Ok(Err(Numeric { error: MtpInputRefusal::InvalidQ8Activation, stage: STAGES[1] }));
        }
        result => result?,
    }
    let projected = read(e2)?;
    if !full_finite(&projected) {
        return Ok(Err(Numeric { error: MtpInputRefusal::NonFinite, stage: STAGES[2] }));
    }
    Ok(Ok((norm, projected)))
}
fn hidden_norm_product(
    context: &Context<'_>,
    [r, hn]: [&mut DeviceBuffer<'_>; 2],
    weight: &DeviceBuffer<'_>,
) -> Step<Vec<u8>> {
    context.mtp_hidden_norm_f32(r, weight, hn)?;
    let hidden = read(hn)?;
    if !full_finite(&hidden) {
        return Ok(Err(Numeric { error: MtpInputRefusal::NonFinite, stage: STAGES[3] }));
    }
    Ok(Ok(hidden))
}
/// The four hidden projections over whole 10240 B activation owners: their products and the joined bytes.
fn hidden_projection_products(
    context: &Context<'_>,
    [h_input, h_output]: [&mut DeviceBuffer<'_>; 2],
    hidden: &[u8],
    weights: [&DeviceBuffer<'_>; 7],
) -> Step<(Vec<Vec<u8>>, Vec<u8>)> {
    let mut products = Vec::new();
    let mut joined = Vec::new();
    for (i, weight) in weights[3..].iter().enumerate() {
        h_input.copy_from(&hidden[i * 10240..(i + 1) * 10240])?;
        match context.project_q8_1(weight, h_input, h_output, SPEC) {
            Err(Error::InvalidQ8Activation) => {
                return Ok(Err(Numeric { error: MtpInputRefusal::InvalidQ8Activation, stage: STAGES[4 + 2 * i] }));
            }
            result => result?,
        }
        let value = read(h_output)?;
        if !full_finite(&value) {
            return Ok(Err(Numeric { error: MtpInputRefusal::NonFinite, stage: STAGES[5 + 2 * i] }));
        }
        joined.extend_from_slice(&value);
        products.push(value);
    }
    Ok(Ok((products, joined)))
}
pub(super) fn queue<'a, 'ctx>(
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
pub(super) fn finite_case(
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
    report.witness_errors += usize::from(completed.numerical_refusal().is_some() || completed.statuses != [0; 13]);
    let actual = candidate_products(&*completed.workspace)?;
    for (old, actual) in old.iter().zip(&actual) {
        compare(old, actual, report);
    }
    let final_values = completed.into_streams().map_err(|_| Error::InvalidDriverValue("finite MTP completion"))?;
    report.witness_errors +=
        usize::from(bytes(&final_values) != old[7] || context.allocated_bytes() != before || workspace.is_failed());
    Ok(())
}
/// The candidate's norms, projections and broadcast products, read back from its whole owners.
fn candidate_products(workspace: &MtpInputWorkspace<'_>) -> Result<Vec<Vec<u8>>> {
    let mut actual = Vec::new();
    for index in [2usize, 3, 4] {
        actual.push(read(workspace.buffer(index)?)?);
    }
    let h2 = read(workspace.buffer(5)?)?;
    for chunk in h2.as_chunks::<10240>().0.iter() {
        actual.push(chunk.to_vec());
    }
    actual.push(read(workspace.buffer(6)?)?);
    Ok(actual)
}
