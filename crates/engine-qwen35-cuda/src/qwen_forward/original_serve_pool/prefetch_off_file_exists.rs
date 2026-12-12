//! Planning of a CPU expert group and the per-job source checks: router ids grouped by expert in first-use order,
//! scatter of one expert's rows into the group output, and open/admit of an expert's matrices (`open_job`).
//! Also the `LELEKA_CPU_PREFETCH_OFF_FILE` bring-up switch that skips the page-touch pass.

use super::{
    EXPERTS, Error, ExpertJob, HIDDEN, ModelBinding, MoeMatrixRole, MoeRoutedSourceScope, Opened, PoolPath,
    ResidentExpertBankSpan, Result, TOP_K, binding_error, runtime_error, validate_triplet,
};

/// A bring-up file (`LELEKA_CPU_PREFETCH_OFF_FILE`, A/B inside one engine): while it exists the page-touch pass is
/// skipped, whatever the policy says.
pub(super) fn prefetch_off_file_exists(settings: &crate::settings::Settings) -> bool {
    let file = settings.memory.pool.prefetch_off_file.as_ref();
    file.is_some_and(|f| std::path::Path::new(f).exists())
}

/// Group the router's ids by expert. Experts are visited in first-use order (row-major), pairs keep
/// ascending `(row, slot)`; a pair is never listed twice and every pair is listed once.
#[cfg(test)]
pub(in crate::qwen_forward) fn plan_experts(ids: &[i32], rows: usize) -> Result<Vec<ExpertJob>> {
    plan_experts_where(ids, rows, None)
}

/// `plan_experts` over the entries `include[row * 10 + slot]` selects (all when `None`); every id is still
/// validated. The GPU tier's entries are left out: the CPU only writes their rows as zeros.
pub(in crate::qwen_forward) fn plan_experts_where(
    ids: &[i32],
    rows: usize,
    include: Option<&[bool]>,
) -> Result<Vec<ExpertJob>> {
    if rows == 0 || rows > 8 || ids.len() != rows * TOP_K || include.is_some_and(|m| m.len() != ids.len()) {
        return Err(Error::InvalidDimension);
    }
    let mut jobs: Vec<ExpertJob> = Vec::new();
    jobs.try_reserve_exact(ids.len()).map_err(|_| Error::InputAllocation)?;
    let mut index = [usize::MAX; EXPERTS as usize];
    for row in 0..rows {
        plan_row(&mut jobs, &mut index, (row, ids), include)?;
    }
    Ok(jobs)
}
/// One router row's entries appended to the per-expert jobs (`index` maps an expert to its job).
fn plan_row(
    jobs: &mut Vec<ExpertJob>,
    index: &mut [usize; EXPERTS as usize],
    (row, ids): (usize, &[i32]),
    include: Option<&[bool]>,
) -> Result<()> {
    let mut seen = [false; EXPERTS as usize];
    for slot in 0..TOP_K {
        let expert = ids[row * TOP_K + slot];
        if !(0..EXPERTS).contains(&expert) {
            return Err(Error::InvalidExpert);
        }
        // top-k ids of one row are distinct; a repeat is a corrupt plan, never silently merged
        if std::mem::replace(&mut seen[expert as usize], true) {
            return Err(Error::InvalidExpert);
        }
        if include.is_some_and(|m| !m[row * TOP_K + slot]) {
            continue;
        }
        let at = &mut index[expert as usize];
        if *at == usize::MAX {
            *at = jobs.len();
            jobs.push(ExpertJob { expert, pairs: Vec::new() });
        }
        jobs[*at].pairs.push((row, slot));
    }
    Ok(())
}

/// Offset of slot `(row, slot)` in the group's output, in floats.
pub(in crate::qwen_forward) const fn output_offset(row: usize, slot: usize) -> usize {
    (row * TOP_K + slot) * HIDDEN
}

/// Scatter one expert's output rows (one per pair, pair order) into the group output.
pub(in crate::qwen_forward) fn scatter(out: &mut [f32], job: &ExpertJob, values: &[f32]) -> Result<()> {
    if values.len() != job.pairs.len() * HIDDEN {
        return Err(Error::InvalidDimension);
    }
    for (i, &(row, slot)) in job.pairs.iter().enumerate() {
        let at = output_offset(row, slot);
        out.get_mut(at..at + HIDDEN)
            .ok_or(Error::InvalidDimension)?
            .copy_from_slice(&values[i * HIDDEN..(i + 1) * HIDDEN]);
    }
    Ok(())
}
impl PoolPath {
    pub(in crate::qwen_forward) fn from_settings(settings: &crate::settings::Settings) -> Self {
        match settings.memory.pool.path.as_deref() {
            Some("legacy") => Self::Legacy,
            Some("crosscheck") => Self::Crosscheck,
            _ => Self::Direct,
        }
    }
}

/// The per-job checks inside a scope whose members are this job's route: binding, the actual gate/up/down
/// descriptors of exactly this layer and expert, their formats and the bank spans; `held` says whether the
/// same spans were admitted before.
pub(super) fn open_job(
    source: &mut MoeRoutedSourceScope<'_, '_>,
    binding: &ModelBinding,
    layer: u32,
    expert: u32,
    held: &Option<[ResidentExpertBankSpan; 3]>,
) -> Result<Opened> {
    source.validate_binding(binding).map_err(binding_error)?;
    let keys = job_descriptors(source)?;
    if keys.iter().any(|k| k.layer != layer || k.expert != Some(expert)) {
        return Err(Error::IdentityMismatch);
    }
    let format = validate_triplet(binding.routed_shape(), keys).map_err(runtime_error)?;
    let spans = job_bank_spans(source)?;
    let ready = held.as_ref().is_some_and(|h| same_spans(h, &spans));
    Ok((spans, format, ready))
}
fn job_descriptors(
    source: &mut MoeRoutedSourceScope<'_, '_>,
) -> Result<[crate::model_binding::weight_binding::MoeWeightDescriptor; 3]> {
    Ok([
        source.descriptor(0, MoeMatrixRole::Gate).map_err(binding_error)?,
        source.descriptor(0, MoeMatrixRole::Up).map_err(binding_error)?,
        source.descriptor(0, MoeMatrixRole::Down).map_err(binding_error)?,
    ])
}
fn job_bank_spans(source: &mut MoeRoutedSourceScope<'_, '_>) -> Result<[ResidentExpertBankSpan; 3]> {
    Ok([
        source.bank_span(0, MoeMatrixRole::Gate).map_err(binding_error)?,
        source.bank_span(0, MoeMatrixRole::Up).map_err(binding_error)?,
        source.bank_span(0, MoeMatrixRole::Down).map_err(binding_error)?,
    ])
}

/// First use (or a different span): admit every row of the job's actual matrices and retain them.
pub(super) fn admit_job(
    source: &mut MoeRoutedSourceScope<'_, '_>,
    held: &mut Option<[ResidentExpertBankSpan; 3]>,
    spans: &[ResidentExpertBankSpan; 3],
) -> Result<()> {
    *held = None;
    let checked = [
        source.mapped_span(0, MoeMatrixRole::Gate).map_err(binding_error)?,
        source.mapped_span(0, MoeMatrixRole::Up).map_err(binding_error)?,
        source.mapped_span(0, MoeMatrixRole::Down).map_err(binding_error)?,
    ];
    if !same_spans(&checked, spans) {
        return Err(Error::IdentityMismatch);
    }
    *held = Some(checked);
    Ok(())
}

pub(super) fn same_spans(a: &[ResidentExpertBankSpan; 3], b: &[ResidentExpertBankSpan; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.bytes().as_ptr() == y.bytes().as_ptr() && x.bytes().len() == y.bytes().len())
}
