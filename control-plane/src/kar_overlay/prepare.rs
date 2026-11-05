//! Moved out of the parent module by STRA-338: fn prepare.

#[allow(unused_imports)]
use super::*;

pub fn prepare(
    manifest: &Manifest,
    source_dir: &Path,
    base_archive: &Path,
    candidate_path: &Path,
    destination: &Path,
) -> Result<Summary, String> {
    let sidecar = destination.with_file_name(format!(
        "{}.provenance.json",
        destination
            .file_name()
            .ok_or("overlay destination has no file name")?
            .to_string_lossy()
    ));
    if fs::symlink_metadata(destination).is_ok() || fs::symlink_metadata(&sidecar).is_ok() {
        return Err("overlay archive or provenance destination already exists".into());
    }
    let candidates_bytes = fs::read(candidate_path).map_err(|error| error.to_string())?;
    let candidates: Candidates =
        serde_json::from_slice(&candidates_bytes).map_err(|error| error.to_string())?;
    if candidates.schema != "strata-next/proposed-kar-precision-candidates-v1"
        || !(1..=8).contains(&candidates.proposed_levels)
        || candidates.records.is_empty()
    {
        return Err("invalid KAR overlay candidate policy".into());
    }
    let base_sidecar = base_archive.with_file_name(format!(
        "{}.provenance.json",
        base_archive
            .file_name()
            .ok_or("base archive has no file name")?
            .to_string_lossy()
    ));
    let base: BaseProvenance =
        serde_json::from_reader(File::open(base_sidecar).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    if !base.supported_partition_policy() || candidates.source_archive_sha256 != base.archive_sha256
    {
        return Err("candidate policy differs from base KAR provenance".into());
    }
    let base_digest = parse_digest(&base.archive_sha256)?;
    let source_digest = parse_digest(&base.derived_f32_sha256)?;
    let (base_summary, base_sources) = kar::inspect_with_sources(base_archive)?;
    if base_summary.source_digest != source_digest
        || base_summary.source_bytes != base.derived_f32_bytes
    {
        return Err("base KAR header differs from provenance".into());
    }
    let mut manifest_files = manifest.files.iter().collect::<Vec<_>>();
    manifest_files.sort_unstable_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    if manifest.schema_version != 1 || manifest_files.len() != base.shards.len() {
        return Err("source manifest differs from base provenance".into());
    }
    let mut locations = HashMap::new();
    let mut architecture = None::<String>;
    for (entry, recorded) in manifest_files.iter().zip(&base.shards) {
        if entry.name != recorded.name
            || entry.size != recorded.gguf_bytes
            || entry.sha256 != recorded.gguf_sha256
            || !matches!(
                Path::new(&entry.name).components().next(),
                Some(Component::Normal(_))
            )
            || Path::new(&entry.name).components().count() != 1
        {
            return Err("source manifest differs from base shard identity".into());
        }
        let path = source_dir.join(&entry.name);
        let index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        if index.summary.file_size != entry.size {
            return Err("source shard length changed since base preparation".into());
        }
        if let Some(arch) = index.summary.architecture {
            if architecture.as_deref().is_some_and(|old| old != arch) {
                return Err("GGUF shard architectures differ".into());
            }
            architecture.get_or_insert(arch);
        }
        for tensor in index.tensors {
            let absolute = index
                .summary
                .data_start
                .checked_add(tensor.offset)
                .ok_or("GGUF tensor offset overflow")?;
            if locations
                .insert(
                    tensor.name,
                    Location {
                        path: path.clone(),
                        absolute,
                        kind: tensor.kind,
                        source_bytes: tensor.bytes,
                        dimensions: tensor.dimensions,
                    },
                )
                .is_some()
            {
                return Err("duplicate GGUF tensor name".into());
            }
        }
    }
    let base_tensors = base
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect::<HashMap<_, _>>();
    if base_tensors.len() != base.tensors.len() {
        return Err("duplicate tensor in base provenance".into());
    }
    let base_records = base_sources
        .iter()
        .map(|record| (record.name.as_str(), record))
        .collect::<HashMap<_, _>>();
    let staging = Staging(destination.with_file_name(format!(
        "{}.overlay-sections-{}",
        destination.file_name().unwrap().to_string_lossy(),
        std::process::id()
    )));
    fs::create_dir(&staging.0).map_err(|error| error.to_string())?;
    let mut prepared = Vec::with_capacity(candidates.records.len());
    let mut seen = HashSet::new();
    for candidate in &candidates.records {
        if !seen.insert(candidate.name.as_str()) {
            return Err("duplicate KAR overlay candidate".into());
        }
        let selected = candidate_source(&base, &locations, &candidate.name)?;
        let location = &selected.location;
        let elements = location
            .dimensions
            .iter()
            .try_fold(1u64, |n, dim| n.checked_mul(*dim))
            .ok_or("candidate tensor shape overflow")?;
        let base_record = base_records
            .get(candidate.name.as_str())
            .ok_or("candidate is missing from base KAR directory")?;
        if elements != candidate.elements
            || selected.derived_bytes != elements.checked_mul(4).ok_or("F32 size overflow")?
            || base_record.offset != selected.derived_offset
            || base_record.digest != parse_digest(selected.f32_sha256)?
            || base_record.dimensions != location.dimensions
        {
            return Err(format!(
                "{}: candidate geometry differs from base",
                candidate.name
            ));
        }
        let source_sha256 = parse_digest(selected.source_sha256)?;
        let f32_sha256 = parse_digest(selected.f32_sha256)?;
        let mut source = File::open(&location.path).map_err(|error| error.to_string())?;
        let sample = kar_sample::sample_normalized(
            &mut source,
            location.absolute,
            location.kind,
            location.source_bytes,
            elements,
            source_sha256,
            kar_sample::MAX_SAMPLE_VALUES,
        )?;
        let calibration = kar_codec::fit_topdown(&sample, candidates.proposed_levels)
            .map_err(|error| format!("{}: {error}", candidate.name))?;
        let section_path = staging.0.join(format!("{:06}.section", prepared.len()));
        let section = kar_stream_encode::encode_section(
            &mut source,
            location.absolute,
            location.kind,
            location.source_bytes,
            elements,
            &calibration,
            &section_path,
        )?;
        if section.source_digest != source_sha256 || section.derived_digest != f32_sha256 {
            return Err(format!("{}: candidate source changed", candidate.name));
        }
        prepared.push(Prepared {
            name: candidate.name.clone(),
            dimensions: location.dimensions.clone(),
            source_offset: selected.derived_offset,
            f32_sha256,
            section_path,
            section_bytes: section.bytes,
            section_sha256: section.digest,
            relative_l2: section.relative_l2,
        });
    }
    let tensors = prepared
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
                planes_max: candidates.proposed_levels,
                levels: candidates.proposed_levels,
                path: &entry.section_path,
                offset: 0,
                bytes: entry.section_bytes,
                digest: entry.section_sha256,
            },
        })
        .collect::<Vec<_>>();
    let candidate_sha256: [u8; 32] = Sha256::digest(&candidates_bytes).into();
    let builder = format!(
        "strata-next/experimental-kar-overlay-v1:l{}:base{}:policy{}",
        candidates.proposed_levels,
        &base.archive_sha256[..16],
        &hex::encode(candidate_sha256)[..16]
    );
    let source = kar_writer::SourceIdentity {
        name: "gguf-shards#derived-f32-le-v4-overlay",
        architecture: architecture.as_deref().ok_or("GGUF architecture missing")?,
        builder: &builder,
        digest: source_digest,
        total_elements: base.derived_f32_bytes / 4,
        bytes: base.derived_f32_bytes,
    };
    let archive = kar_writer::write_archive(destination, &source, &tensors)?;
    let mut pending = PendingArchive {
        path: destination.to_path_buf(),
        committed: false,
    };
    let archive_sha256 = hash_file(destination)?;
    let (verified, records) = kar::verify_with_sources(destination)?;
    if verified != archive
        || records.len() != prepared.len()
        || records.iter().zip(&prepared).any(|(record, entry)| {
            record.name != entry.name
                || record.digest != entry.f32_sha256
                || record.offset != entry.source_offset
        })
    {
        return Err("overlay archive source records failed verification".into());
    }
    let provenance = serde_json::json!({
        "schema": "strata-next/kar-overlay-provenance-v1",
        "base_archive_sha256": hex::encode(base_digest),
        "candidate_policy_sha256": hex::encode(candidate_sha256),
        "overlay_archive_sha256": hex::encode(archive_sha256),
        "derived_f32_sha256": hex::encode(source_digest),
        "levels": candidates.proposed_levels,
        "records": prepared.iter().map(|entry| serde_json::json!({
            "name": entry.name,
            "derived_offset": entry.source_offset,
            "f32_sha256": hex::encode(entry.f32_sha256),
            "section_bytes": entry.section_bytes,
            "relative_l2": entry.relative_l2,
        })).collect::<Vec<_>>(),
        "serving_status": "experimental-not-approved",
    });
    write_provenance(&sidecar, &provenance)?;
    pending.committed = true;
    Ok(Summary {
        archive_bytes: archive.archive_bytes,
        archive_sha256,
        record_count: prepared.len(),
        maximum_relative_l2: prepared
            .iter()
            .map(|entry| entry.relative_l2)
            .fold(0.0f64, f64::max),
        provenance_path: sidecar,
    })
}
