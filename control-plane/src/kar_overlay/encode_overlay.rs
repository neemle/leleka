//! The candidate loop and the overlay archive writer behind `prepare`.

use super::{
    BaseProvenance, Candidate, CandidateSource, Candidates, File, HashMap, HashSet, Location, Path, PathBuf,
    PendingArchive, Prepared, Staging, Summary, candidate_source, gguf_f32_stream, hash_file, kar, kar_codec,
    kar_sample, kar_stream_encode, kar_writer, parse_digest, shape_elements, write_provenance,
};

/// What the candidate loop reads: the policy, the base provenance, the GGUF tensor locations and the base directory.
pub(super) struct Encoder<'a> {
    pub(super) candidates: &'a Candidates,
    pub(super) base: &'a BaseProvenance,
    pub(super) locations: &'a HashMap<String, Location>,
    pub(super) base_records: HashMap<&'a str, &'a kar::TensorSource>,
    pub(super) staging: &'a Staging,
}

/// One candidate tensor being encoded: its policy record, its source, and the checked element count and digest.
struct CandidateEncoding<'a> {
    candidate: &'a Candidate,
    selected: &'a CandidateSource<'a>,
    elements: u64,
    source_sha256: [u8; 32],
}

impl CandidateEncoding<'_> {
    fn span(&self) -> gguf_f32_stream::TensorSpan {
        let location = &self.selected.location;
        gguf_f32_stream::TensorSpan {
            absolute_offset: location.absolute,
            source_kind: location.kind,
            source_bytes: location.source_bytes,
            elements: self.elements,
        }
    }
}

impl Encoder<'_> {
    pub(super) fn encode_all(&self) -> Result<Vec<Prepared>, String> {
        let mut prepared = Vec::with_capacity(self.candidates.records.len());
        let mut seen = HashSet::new();
        for candidate in &self.candidates.records {
            if !seen.insert(candidate.name.as_str()) {
                return Err("duplicate KAR overlay candidate".into());
            }
            let entry = self.encode_one(candidate, prepared.len())?;
            prepared.push(entry);
        }
        Ok(prepared)
    }

    fn encode_one(&self, candidate: &Candidate, ordinal: usize) -> Result<Prepared, String> {
        let selected = candidate_source(self.base, self.locations, &candidate.name)?;
        let location = &selected.location;
        let elements =
            shape_elements(&location.dimensions).ok_or("candidate tensor shape overflow")?;
        self.check_geometry(candidate, &selected, elements)?;
        let source_sha256 = parse_digest(selected.source_sha256)?;
        let f32_sha256 = parse_digest(selected.f32_sha256)?;
        let section_path = self.staging.0.join(format!("{ordinal:06}.section"));
        let job = CandidateEncoding {
            candidate,
            selected: &selected,
            elements,
            source_sha256,
        };
        let section = self.encode_selected(&job, &section_path)?;
        if section.source_digest != source_sha256 || section.derived_digest != f32_sha256 {
            return Err(format!("{}: candidate source changed", candidate.name));
        }
        Ok(Prepared {
            name: candidate.name.clone(),
            dimensions: location.dimensions.clone(),
            source_offset: selected.derived_offset,
            f32_sha256,
            section_path,
            section_bytes: section.bytes,
            section_sha256: section.digest,
            relative_l2: section.relative_l2,
        })
    }

    fn check_geometry(
        &self,
        candidate: &Candidate,
        selected: &CandidateSource,
        elements: u64,
    ) -> Result<(), String> {
        let base_record = self
            .base_records
            .get(candidate.name.as_str())
            .ok_or("candidate is missing from base KAR directory")?;
        if elements != candidate.elements
            || selected.derived_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?
            || base_record.offset != selected.derived_offset
            || base_record.digest != parse_digest(selected.f32_sha256)?
            || base_record.dimensions != selected.location.dimensions
        {
            return Err(format!(
                "{}: candidate geometry differs from base",
                candidate.name
            ));
        }
        Ok(())
    }

    fn encode_selected(
        &self,
        job: &CandidateEncoding<'_>,
        section_path: &Path,
    ) -> Result<kar_stream_encode::SectionResult, String> {
        let mut source =
            File::open(&job.selected.location.path).map_err(|error| error.to_string())?;
        let calibration = self.fit_calibration(&mut source, job)?;
        kar_stream_encode::encode_section(&mut source, job.span(), &calibration, section_path)
    }

    fn fit_calibration(
        &self,
        source: &mut File,
        job: &CandidateEncoding<'_>,
    ) -> Result<kar_codec::Calibration, String> {
        let sample = kar_sample::sample_normalized(
            source,
            job.span(),
            job.source_sha256,
            kar_sample::MAX_SAMPLE_VALUES,
        )?;
        kar_codec::fit_topdown(&sample, self.candidates.proposed_levels)
            .map_err(|error| format!("{}: {error}", job.candidate.name))
    }
}

/// The identity of the overlay archive being written: its base provenance and the digests that name its source.
pub(super) struct OverlayIdentity<'a> {
    pub(super) base: &'a BaseProvenance,
    pub(super) base_digest: [u8; 32],
    pub(super) source_digest: [u8; 32],
    pub(super) candidate_sha256: [u8; 32],
    pub(super) levels: u8,
    pub(super) architecture: Option<&'a str>,
}

impl OverlayIdentity<'_> {
    /// Write, verify and record the overlay archive; the archive is removed again unless every step succeeds.
    pub(super) fn commit(
        &self,
        destination: &Path,
        sidecar: PathBuf,
        prepared: &[Prepared],
    ) -> Result<Summary, String> {
        let archive = self.write_archive(destination, prepared)?;
        let mut pending = PendingArchive {
            path: destination.to_path_buf(),
            committed: false,
        };
        let archive_sha256 = hash_file(destination)?;
        verify_written(destination, &archive, prepared)?;
        let hashes = OverlayHashes {
            base: self.base_digest,
            candidate: self.candidate_sha256,
            overlay: archive_sha256,
            source: self.source_digest,
        };
        write_provenance(&sidecar, &provenance_json(&hashes, self.levels, prepared))?;
        pending.committed = true;
        Ok(summarize(&archive, archive_sha256, prepared, sidecar))
    }

    fn write_archive(
        &self,
        destination: &Path,
        prepared: &[Prepared],
    ) -> Result<kar::Summary, String> {
        let tensors = overlay_tensors(prepared, self.levels);
        let builder = format!(
            "strata-next/experimental-kar-overlay-v1:l{}:base{}:policy{}",
            self.levels,
            &self.base.archive_sha256[..16],
            &hex::encode(self.candidate_sha256)[..16]
        );
        let source = kar_writer::SourceIdentity {
            name: "gguf-shards#derived-f32-le-v4-overlay",
            architecture: self.architecture.ok_or("GGUF architecture missing")?,
            builder: &builder,
            digest: self.source_digest,
            total_elements: self.base.derived_f32_bytes / 4,
            bytes: self.base.derived_f32_bytes,
        };
        kar_writer::write_archive(destination, &source, &tensors)
    }
}

fn overlay_tensors(prepared: &[Prepared], levels: u8) -> Vec<kar_writer::Tensor<'_>> {
    prepared
        .iter()
        .map(|entry| kar_writer::Tensor {
            name: &entry.name,
            dims: &entry.dimensions,
            source_dtype: 0,
            source_digest: entry.f32_sha256,
            source_offset: entry.source_offset,
            data: kar_writer::TensorData::NestedFile {
                group: 32,
                nesting: 0,
                planes_min: 1,
                planes_max: levels,
                levels,
                path: &entry.section_path,
                offset: 0,
                bytes: entry.section_bytes,
                digest: entry.section_sha256,
            },
        })
        .collect()
}

fn verify_written(
    destination: &Path,
    archive: &kar::Summary,
    prepared: &[Prepared],
) -> Result<(), String> {
    let (verified, records) = kar::verify_with_sources(destination)?;
    if verified != *archive
        || records.len() != prepared.len()
        || records.iter().zip(prepared).any(|(record, entry)| {
            record.name != entry.name
                || record.digest != entry.f32_sha256
                || record.offset != entry.source_offset
        })
    {
        return Err("overlay archive source records failed verification".into());
    }
    Ok(())
}

/// The digests named by the provenance sidecar of a written overlay.
struct OverlayHashes {
    base: [u8; 32],
    candidate: [u8; 32],
    overlay: [u8; 32],
    source: [u8; 32],
}

fn provenance_json(hashes: &OverlayHashes, levels: u8, prepared: &[Prepared]) -> serde_json::Value {
    serde_json::json!({
        "schema": "strata-next/kar-overlay-provenance-v1",
        "base_archive_sha256": hex::encode(hashes.base),
        "candidate_policy_sha256": hex::encode(hashes.candidate),
        "overlay_archive_sha256": hex::encode(hashes.overlay),
        "derived_f32_sha256": hex::encode(hashes.source),
        "levels": levels,
        "records": prepared.iter().map(|entry| serde_json::json!({
            "name": entry.name,
            "derived_offset": entry.source_offset,
            "f32_sha256": hex::encode(entry.f32_sha256),
            "section_bytes": entry.section_bytes,
            "relative_l2": entry.relative_l2,
        })).collect::<Vec<_>>(),
        "serving_status": "experimental-not-approved",
    })
}

fn summarize(
    archive: &kar::Summary,
    archive_sha256: [u8; 32],
    prepared: &[Prepared],
    sidecar: PathBuf,
) -> Summary {
    Summary {
        archive_bytes: archive.archive_bytes,
        archive_sha256,
        record_count: prepared.len(),
        maximum_relative_l2: prepared
            .iter()
            .map(|entry| entry.relative_l2)
            .fold(0.0f64, f64::max),
        provenance_path: sidecar,
    }
}
