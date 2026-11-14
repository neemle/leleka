//! Prepares an overlay archive: reads the candidate list and the base provenance, plans where each candidate's source
//! tensor lives in the GGUF shards, encodes the candidates into a staging archive and commits it with its provenance
//! sidecar. It refuses to overwrite an existing destination.

use super::{
    BaseProvenance, BaseShard, Candidates, Component, Digest, Encoder, HashMap, HashSet, Location, Manifest,
    OverlayIdentity, Path, Prepared, Sha256, Staging, Summary, add_locations, fs, gguf, index_by_name, kar,
    parse_digest, read_json, sidecar_of, sorted_manifest_files,
};

pub fn prepare(
    manifest: &Manifest,
    source_dir: &Path,
    base_archive: &Path,
    candidate_path: &Path,
    destination: &Path,
) -> Result<Summary, String> {
    let sidecar = sidecar_of(destination, "overlay destination has no file name")?;
    if fs::symlink_metadata(destination).is_ok() || fs::symlink_metadata(&sidecar).is_ok() {
        return Err("overlay archive or provenance destination already exists".into());
    }
    let (candidates_bytes, candidates) = read_candidates(candidate_path)?;
    let base = read_base(base_archive, &candidates)?;
    let plan = plan_sources(manifest, source_dir, base_archive, &base)?;
    let staging = create_staging(destination)?;
    let prepared = encode_candidates(&staging, &candidates, &base, &plan)?;
    let identity = OverlayIdentity {
        base: &base,
        base_digest: plan.base_digest,
        source_digest: plan.source_digest,
        candidate_sha256: Sha256::digest(&candidates_bytes).into(),
        levels: candidates.proposed_levels,
        architecture: plan.architecture.as_deref(),
    };
    identity.commit(destination, sidecar, &prepared)
}

/// What the base provenance and the GGUF shards say about the sources of the base archive.
struct SourcePlan {
    base_digest: [u8; 32],
    source_digest: [u8; 32],
    base_sources: Vec<kar::TensorSource>,
    locations: HashMap<String, Location>,
    architecture: Option<String>,
}

fn plan_sources(
    manifest: &Manifest,
    source_dir: &Path,
    base_archive: &Path,
    base: &BaseProvenance,
) -> Result<SourcePlan, String> {
    let base_digest = parse_digest(&base.archive_sha256)?;
    let source_digest = parse_digest(&base.derived_f32_sha256)?;
    let base_sources = check_base_header(base_archive, base, source_digest)?;
    let (locations, architecture) = locate_sources(manifest, source_dir, base)?;
    check_unique_base_tensors(base)?;
    Ok(SourcePlan {
        base_digest,
        source_digest,
        base_sources,
        locations,
        architecture,
    })
}

fn read_candidates(candidate_path: &Path) -> Result<(Vec<u8>, Candidates), String> {
    let bytes = fs::read(candidate_path).map_err(|error| error.to_string())?;
    let candidates: Candidates =
        serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    if candidates.schema != "strata-next/proposed-kar-precision-candidates-v1"
        || !(1..=8).contains(&candidates.proposed_levels)
        || candidates.records.is_empty()
    {
        return Err("invalid KAR overlay candidate policy".into());
    }
    Ok((bytes, candidates))
}

fn read_base(base_archive: &Path, candidates: &Candidates) -> Result<BaseProvenance, String> {
    let base_sidecar = sidecar_of(base_archive, "base archive has no file name")?;
    let base: BaseProvenance = read_json(base_sidecar)?;
    if !base.supported_partition_policy() || candidates.source_archive_sha256 != base.archive_sha256
    {
        return Err("candidate policy differs from base KAR provenance".into());
    }
    Ok(base)
}

fn check_base_header(
    base_archive: &Path,
    base: &BaseProvenance,
    source_digest: [u8; 32],
) -> Result<Vec<kar::TensorSource>, String> {
    let (base_summary, base_sources) = kar::inspect_with_sources(base_archive)?;
    if base_summary.source_digest != source_digest
        || base_summary.source_bytes != base.derived_f32_bytes
    {
        return Err("base KAR header differs from provenance".into());
    }
    Ok(base_sources)
}

fn check_unique_base_tensors(base: &BaseProvenance) -> Result<(), String> {
    let names = base
        .tensors
        .iter()
        .map(|tensor| tensor.name.as_str())
        .collect::<HashSet<_>>();
    if names.len() != base.tensors.len() {
        return Err("duplicate tensor in base provenance".into());
    }
    Ok(())
}

/// Index every tensor of every source shard, after checking each shard against the base provenance.
fn locate_sources(
    manifest: &Manifest,
    source_dir: &Path,
    base: &BaseProvenance,
) -> Result<(HashMap<String, Location>, Option<String>), String> {
    let files = sorted_manifest_files(manifest);
    if manifest.schema_version != 1 || files.len() != base.shards.len() {
        return Err("source manifest differs from base provenance".into());
    }
    let mut locations = HashMap::new();
    let mut architecture = None::<String>;
    for (entry, recorded) in files.iter().zip(&base.shards) {
        check_shard_identity(entry, recorded)?;
        let path = source_dir.join(&entry.name);
        let mut index = gguf::tensor_index(&path).map_err(|error| error.to_string())?;
        if index.summary.file_size != entry.size {
            return Err("source shard length changed since base preparation".into());
        }
        note_architecture(&mut architecture, index.summary.architecture.take())?;
        add_locations(&mut locations, &path, index)?;
    }
    Ok((locations, architecture))
}

fn check_shard_identity(
    entry: &crate::model::ModelFile,
    recorded: &BaseShard,
) -> Result<(), String> {
    let mut components = Path::new(&entry.name).components();
    let plain_name = matches!(components.next(), Some(Component::Normal(_)));
    if entry.name != recorded.name
        || entry.size != recorded.gguf_bytes
        || entry.sha256 != recorded.gguf_sha256
        || !plain_name
        || Path::new(&entry.name).components().count() != 1
    {
        return Err("source manifest differs from base shard identity".into());
    }
    Ok(())
}

fn note_architecture(known: &mut Option<String>, shard: Option<String>) -> Result<(), String> {
    if let Some(arch) = shard {
        if known.as_deref().is_some_and(|old| old != arch) {
            return Err("GGUF shard architectures differ".into());
        }
        known.get_or_insert(arch);
    }
    Ok(())
}

fn create_staging(destination: &Path) -> Result<Staging, String> {
    let staging = Staging(destination.with_file_name(format!(
        "{}.overlay-sections-{}",
        destination.file_name().unwrap().to_string_lossy(),
        std::process::id()
    )));
    fs::create_dir(&staging.0).map_err(|error| error.to_string())?;
    Ok(staging)
}

fn encode_candidates(
    staging: &Staging,
    candidates: &Candidates,
    base: &BaseProvenance,
    plan: &SourcePlan,
) -> Result<Vec<Prepared>, String> {
    let encoder = Encoder {
        candidates,
        base,
        locations: &plan.locations,
        base_records: index_by_name(&plan.base_sources),
        staging,
    };
    encoder.encode_all()
}
