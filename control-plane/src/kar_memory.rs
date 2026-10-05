//! Metadata-only GPU memory admission for an experimental KAR archive.
//! This is not a scheduler, payload verification, or a model quality gate.

use std::path::Path;

use serde::Serialize;

use crate::{kar, kar_overlay};

#[derive(Serialize)]
pub struct RecordMemory {
    pub name: String,
    pub compressed_bytes: u64,
    pub decode_bytes: u64,
    pub single_record_peak_bytes: u64,
    /// Geometric lower bound for kar_decode_rows, not a model execution plan.
    pub one_row_peak_bytes: Option<u64>,
}

#[derive(Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub level: u8,
    pub budget_bytes: u64,
    pub record_count: usize,
    pub all_compressed_resident_bytes: u64,
    pub largest_decode_scratch_bytes: u64,
    pub all_resident_plus_scratch_bytes: u64,
    pub largest_single_record_peak_bytes: u64,
    pub records_exceeding_budget: usize,
    pub full_decode_exceeds_but_one_row_fits: usize,
    pub largest_records: Vec<RecordMemory>,
    pub verification: &'static str,
}

#[derive(Serialize)]
pub struct SelectedRecordMemory {
    pub archive: &'static str,
    pub level: u8,
    #[serde(flatten)]
    pub memory: RecordMemory,
}

#[derive(Serialize)]
pub struct SelectedReport {
    pub schema: &'static str,
    pub base_archive_sha256: String,
    pub overlay_archive_sha256: String,
    pub base_level: u8,
    pub overlay_level: u8,
    pub budget_bytes: u64,
    pub record_count: usize,
    pub replacement_count: usize,
    pub selected_base_compressed_bytes: u64,
    pub selected_overlay_compressed_bytes: u64,
    pub selected_compressed_bytes: u64,
    pub largest_decode_scratch_bytes: u64,
    pub all_selected_plus_scratch_bytes: u64,
    pub largest_single_record_peak_bytes: u64,
    pub records_exceeding_budget: usize,
    pub full_decode_exceeds_but_one_row_fits: usize,
    pub largest_records: Vec<SelectedRecordMemory>,
    pub verification: &'static str,
}

/// Plan the exact base/overlay record selection after full archive and
/// provenance verification. This is metadata arithmetic, not GPU admission.
pub fn plan_selected(
    base_path: &Path,
    overlay_path: &Path,
    base_level: u8,
    overlay_level: u8,
    budget_bytes: u64,
) -> Result<SelectedReport, String> {
    if !(1..=8).contains(&base_level) || !(1..=8).contains(&overlay_level) || budget_bytes == 0 {
        return Err("KAR levels must be 1..8 and GPU budget must be positive".into());
    }
    let selection = kar_overlay::resolve_verified(base_path, overlay_path)?;
    let (_, base_sources) = kar::inspect_with_sources(base_path)?;
    let (_, overlay_sources) = kar::inspect_with_sources(overlay_path)?;
    let mut base_bytes = 0u64;
    let mut overlay_bytes = 0u64;
    let mut scratch_max = 0u64;
    let mut peak_max = 0u64;
    let mut exceeding = 0usize;
    let mut row_fits = 0usize;
    let mut largest = Vec::with_capacity(selection.records.len());
    for selected in &selection.records {
        let (source, level, total) = match selected.archive {
            "base" => (
                base_sources.get(selected.archive_index),
                base_level,
                &mut base_bytes,
            ),
            "overlay" => (
                overlay_sources.get(selected.archive_index),
                overlay_level,
                &mut overlay_bytes,
            ),
            _ => return Err("unknown KAR selection archive".into()),
        };
        let source = source.ok_or("selected KAR record index is out of bounds")?;
        if source.name != selected.name
            || source.offset != selected.source_offset
            || source.dimensions != selected.dimensions
            || hex::encode(source.digest) != selected.source_sha256
        {
            return Err(format!("{}: selected KAR record changed", selected.name));
        }
        let compressed = source.gpu_resident_bytes(level)?;
        let scratch = source.gpu_decode_bytes()?;
        let peak = compressed
            .checked_add(scratch)
            .ok_or("selected KAR single-record peak overflow")?;
        *total = total
            .checked_add(compressed)
            .ok_or("selected KAR compressed total overflow")?;
        scratch_max = scratch_max.max(scratch);
        peak_max = peak_max.max(peak);
        if peak > budget_bytes {
            exceeding += 1;
        }
        let one_row_peak = source
            .gpu_one_row_decode_bytes()
            .and_then(|row_bytes| compressed.checked_add(row_bytes));
        if peak > budget_bytes && one_row_peak.is_some_and(|bytes| bytes <= budget_bytes) {
            row_fits += 1;
        }
        largest.push(SelectedRecordMemory {
            archive: selected.archive,
            level,
            memory: RecordMemory {
                name: selected.name.clone(),
                compressed_bytes: compressed,
                decode_bytes: scratch,
                single_record_peak_bytes: peak,
                one_row_peak_bytes: one_row_peak,
            },
        });
    }
    largest.sort_unstable_by(|a, b| {
        b.memory
            .single_record_peak_bytes
            .cmp(&a.memory.single_record_peak_bytes)
            .then_with(|| a.memory.name.cmp(&b.memory.name))
    });
    largest.truncate(10);
    let selected_bytes = base_bytes
        .checked_add(overlay_bytes)
        .ok_or("selected KAR compressed total overflow")?;
    let all_plus_scratch = selected_bytes
        .checked_add(scratch_max)
        .ok_or("selected KAR all-resident peak overflow")?;
    Ok(SelectedReport {
        schema: "strata-next/selected-kar-gpu-memory-plan-v1",
        base_archive_sha256: selection.base_archive_sha256,
        overlay_archive_sha256: selection.overlay_archive_sha256,
        base_level,
        overlay_level,
        budget_bytes,
        record_count: selection.records.len(),
        replacement_count: selection.replacement_count,
        selected_base_compressed_bytes: base_bytes,
        selected_overlay_compressed_bytes: overlay_bytes,
        selected_compressed_bytes: selected_bytes,
        largest_decode_scratch_bytes: scratch_max,
        all_selected_plus_scratch_bytes: all_plus_scratch,
        largest_single_record_peak_bytes: peak_max,
        records_exceeding_budget: exceeding,
        full_decode_exceeds_but_one_row_fits: row_fits,
        largest_records: largest,
        verification: "complete base and overlay hashes, payload CRCs, provenance, and replacement mappings verified before metadata planning; keep archives immutable; no GPU execution or model quality check",
    })
}

pub fn plan(path: &Path, level: u8, budget_bytes: u64) -> Result<Report, String> {
    if !(1..=8).contains(&level) || budget_bytes == 0 {
        return Err("KAR level must be 1..8 and GPU budget must be positive".into());
    }
    let (summary, records) = kar::inspect_with_sources(path)?;
    let mut compressed_total = 0u64;
    let mut scratch_max = 0u64;
    let mut peak_max = 0u64;
    let mut exceeding = 0usize;
    let mut row_fits = 0usize;
    let mut largest = Vec::with_capacity(records.len());
    for record in records {
        let compressed = record.gpu_resident_bytes(level)?;
        let scratch = record.gpu_decode_bytes()?;
        let peak = compressed
            .checked_add(scratch)
            .ok_or("KAR single-record GPU peak overflow")?;
        compressed_total = compressed_total
            .checked_add(compressed)
            .ok_or("KAR total GPU residency overflow")?;
        scratch_max = scratch_max.max(scratch);
        peak_max = peak_max.max(peak);
        if peak > budget_bytes {
            exceeding += 1;
        }
        let one_row_peak = record
            .gpu_one_row_decode_bytes()
            .and_then(|row_bytes| compressed.checked_add(row_bytes));
        if peak > budget_bytes && one_row_peak.is_some_and(|bytes| bytes <= budget_bytes) {
            row_fits += 1;
        }
        largest.push(RecordMemory {
            name: record.name,
            compressed_bytes: compressed,
            decode_bytes: scratch,
            single_record_peak_bytes: peak,
            one_row_peak_bytes: one_row_peak,
        });
    }
    largest.sort_unstable_by(|a, b| {
        b.single_record_peak_bytes
            .cmp(&a.single_record_peak_bytes)
            .then_with(|| a.name.cmp(&b.name))
    });
    largest.truncate(10);
    let all_plus_scratch = compressed_total
        .checked_add(scratch_max)
        .ok_or("KAR all-resident GPU peak overflow")?;
    Ok(Report {
        schema: "strata-next/kar-gpu-memory-plan-v1",
        level,
        budget_bytes,
        record_count: summary.tensor_count as usize,
        all_compressed_resident_bytes: compressed_total,
        largest_decode_scratch_bytes: scratch_max,
        all_resident_plus_scratch_bytes: all_plus_scratch,
        largest_single_record_peak_bytes: peak_max,
        records_exceeding_budget: exceeding,
        full_decode_exceeds_but_one_row_fits: row_fits,
        largest_records: largest,
        verification: "bounded KAR metadata only; payload CRCs, archive SHA-256, model quality, and GPU execution not checked",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn smoke_fixture_has_bounded_single_record_peak() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "strata-kar-memory-{}-{nonce}.kar",
            std::process::id()
        ));
        crate::kar_fixture::write(&path).unwrap();
        let report = plan(&path, 2, 1 << 20).unwrap();
        assert_eq!(report.record_count, 1);
        assert_eq!(report.records_exceeding_budget, 0);
        assert!(report.largest_single_record_peak_bytes <= 1 << 20);
        assert_eq!(plan(&path, 2, 1).unwrap().records_exceeding_budget, 1);
        std::fs::remove_file(path).unwrap();
    }
}
