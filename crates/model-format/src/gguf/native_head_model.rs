//! Literal Original GgufModel head/embedding admission over genuinely verified FDs.
//! Child of gguf; snapshots parse the SAME FD, never an asserted host certificate.
use super::{
    FLASH_NEXT_PROFILE_KEYS, MetadataSnapshot, MetadataValue, Result, Summary, TensorIndex, VerifiedGgufFile,
    read_metadata_snapshot,
};
use std::{collections::BTreeMap, path::Path};
pub struct NativeHeadGgufModel {
    shards: Vec<VerifiedGgufFile>,
    names: BTreeMap<String, (usize, usize)>,
    embedding_override: bool,
}
pub struct NativeHeadTensor {
    kind: u32,
    columns: usize,
    rows: usize,
    shard: usize,
    digest: [u8; 32],
    bytes: Box<[u8]>,
}
impl NativeHeadTensor {
    pub fn kind(&self) -> u32 {
        self.kind
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn shard(&self) -> usize {
        self.shard
    }
    pub fn artifact_sha256(&self) -> [u8; 32] {
        self.digest
    }
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}
/// (kind, values per block, bytes per block) of the tensor kinds a head or an embedding may use.
const ROW_GEOMETRY: [(u32, usize, usize); 17] = [
    (2, 32, 18),
    (20, 32, 18),
    (6, 32, 22),
    (7, 32, 24),
    (8, 32, 34),
    (11, 256, 110),
    (21, 256, 110),
    (12, 256, 144),
    (13, 256, 176),
    (14, 256, 210),
    (16, 256, 66),
    (17, 256, 74),
    (18, 256, 98),
    (22, 256, 82),
    (23, 256, 136),
    (29, 256, 56),
    (42, 64, 18),
];
fn row_bytes(kind: u32, n: usize) -> Option<usize> {
    let (b, k) = match ROW_GEOMETRY.iter().find(|entry| entry.0 == kind) {
        Some(&(_, b, k)) => (b, k),
        None if kind == 30 => (1, 2),
        None => return None,
    };
    if !n.is_multiple_of(b) {
        return None;
    }
    (n / b).checked_mul(k)
}
/// The dimension keys of the head profile and the value each must have (0: any value).
const HEAD_PROFILE: [(&str, u64); 6] = [
    ("qwen4exp.block_count", 48),
    ("qwen4exp.embedding_length", 2560),
    ("qwen4exp.expert_count", 0),
    ("qwen4exp.expert_used_count", 0),
    ("qwen4exp.attention.head_count", 24),
    ("qwen4exp.attention.head_count_kv", 2),
];
impl NativeHeadGgufModel {
    pub fn open(paths: &[(&Path, &str)], embedding_override: bool) -> Result<Self> {
        let mut shards = Vec::new();
        shards.try_reserve_exact(paths.len())?;
        for &(path, digest) in paths {
            shards.push(VerifiedGgufFile::open(path, digest)?);
        }
        Self::from_verified(shards, embedding_override)
    }
    /// Original split/order/duplicate/architecture admission, preserving the real
    /// source/index pair. Existing verified owners avoid an additional digest pass.
    pub fn from_verified(mut shards: Vec<VerifiedGgufFile>, embedding_override: bool) -> Result<Self> {
        check_shard_order(&shards)?;
        let names = index_names(&shards)?;
        let g = &mut shards[0];
        g.check_size()?;
        let snapshot =
            read_metadata_snapshot(&mut g.file, g.index.summary.file_size, Some(FLASH_NEXT_PROFILE_KEYS), false)?;
        g.check_size()?;
        let override_file = embedding_override && snapshot.architecture.as_deref() == Some("leleka-embd");
        if !override_file {
            check_head_profile(&snapshot)?;
        }
        Ok(Self { shards, names, embedding_override: override_file })
    }
    pub fn load_head(&mut self, n: usize, vocab: usize) -> Result<NativeHeadTensor> {
        if self.embedding_override {
            return Err("embedding-only model cannot provide output head".into());
        }
        self.load("output.weight", n, vocab, false)
    }
    pub fn load_embedding(&mut self, n: usize, vocab: usize) -> Result<NativeHeadTensor> {
        self.load("token_embd.weight", n, vocab, true)
    }
    fn load(&mut self, name: &str, n: usize, vocab: usize, embedding: bool) -> Result<NativeHeadTensor> {
        check_dimensions(n, vocab)?;
        let &(shard, index) = self.names.get(name).ok_or("native output tensor absent")?;
        let g = &mut self.shards[shard];
        let bytes = head_extent(&g.index, index, n, vocab, embedding)?;
        let kind = g.index.tensors[index].kind;
        let out = read_head_bytes(g, index, bytes)?;
        Ok(NativeHeadTensor {
            kind,
            columns: n,
            rows: vocab,
            shard,
            digest: g.artifact_sha256(),
            bytes: out.into_boxed_slice(),
        })
    }
}

/// Original split/order admission: a single shard is a whole model, several must be one complete split set.
fn check_shard_order(shards: &[VerifiedGgufFile]) -> Result<()> {
    let first = &shards.first().ok_or("GGUF model has no shards")?.index.summary;
    if shards.len() != 1 {
        return check_split_set(shards, first);
    }
    if first.split_count.is_some_and(|count| count > 1) {
        return Err("GGUF split model opened as a whole model".into());
    }
    Ok(())
}

fn check_split_set(shards: &[VerifiedGgufFile], first: &Summary) -> Result<()> {
    if first.architecture.is_none() {
        return Err("GGUF first shard has no general.architecture".into());
    }
    let total = first.split_tensors_count;
    let mut count = 0u64;
    for (i, g) in shards.iter().enumerate() {
        check_shard_split(&g.index.summary, i, shards.len(), total)?;
        count = count.checked_add(g.index.tensors.len() as u64).ok_or("GGUF tensor count overflow")?;
    }
    if total.is_some_and(|total| total != count) {
        return Err("GGUF split tensor count mismatch".into());
    }
    Ok(())
}

fn check_shard_split(s: &Summary, i: usize, n: usize, total: Option<u64>) -> Result<()> {
    if s.split_count != Some(n as u64)
        || s.split_no != Some(i as u64)
        || total.is_some() && s.split_tensors_count != total
    {
        return Err("GGUF split metadata/order mismatch".into());
    }
    Ok(())
}

/// Tensor name -> (shard, tensor number); a name in two shards is refused.
fn index_names(shards: &[VerifiedGgufFile]) -> Result<BTreeMap<String, (usize, usize)>> {
    let mut names = BTreeMap::new();
    for (s, g) in shards.iter().enumerate() {
        for (i, t) in g.index.tensors.iter().enumerate() {
            if names.insert(t.name.clone(), (s, i)).is_some() {
                return Err("GGUF duplicate tensor across shards".into());
            }
        }
    }
    Ok(names)
}

fn check_head_profile(snapshot: &MetadataSnapshot) -> Result<()> {
    if snapshot.architecture.as_deref() != Some("qwen4exp") {
        return Err("native head architecture requires qwen4exp".into());
    }
    for (key, want) in HEAD_PROFILE {
        let v = match snapshot.values.get(key) {
            Some(MetadataValue::Unsigned(v)) => *v,
            Some(MetadataValue::Signed(v)) => *v as u64,
            _ => return Err(format!("native head: missing {key}").into()),
        };
        if want != 0 && v != want {
            return Err(format!("native head: {key} = {v}, expected {want}").into());
        }
    }
    Ok(())
}

fn check_dimensions(n: usize, vocab: usize) -> Result<()> {
    if n == 0 || vocab == 0 || n > i32::MAX as usize || vocab > i32::MAX as usize || !n.is_multiple_of(256) {
        return Err("native head positive int32/whole256 dimensions".into());
    }
    Ok(())
}

fn kind_supported(kind: u32, embedding: bool) -> bool {
    if embedding {
        matches!(kind, 7 | 8 | 11 | 12 | 13 | 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 30 | 42)
    } else {
        matches!(kind, 2 | 6 | 7 | 8 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 42)
    }
}

/// The byte extent of tensor `tensor` as a `n` x `vocab` head or embedding, after the kind, shape and payload checks.
fn head_extent(index: &TensorIndex, tensor: usize, n: usize, vocab: usize, embedding: bool) -> Result<usize> {
    let t = &index.tensors[tensor];
    if !kind_supported(t.kind, embedding) || t.dimensions != [n as u64, vocab as u64] {
        return Err("native output unsupported kind/shape".into());
    }
    let bytes = row_bytes(t.kind, n).and_then(|r| r.checked_mul(vocab)).ok_or("native output byte extent overflow")?;
    let payload =
        index.summary.file_size.checked_sub(index.summary.data_start).ok_or("native output payload extent")?;
    if t.offset > payload || bytes as u64 > payload - t.offset || embedding && t.bytes != bytes as u64 {
        return Err("native output tensor payload truncated/extent mismatch".into());
    }
    Ok(bytes)
}

fn read_head_bytes(g: &mut VerifiedGgufFile, tensor: usize, bytes: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes)?;
    g.stream_tensor(tensor, 0, bytes as u64, |part| {
        if out.len().checked_add(part.len()).is_none_or(|end| end > bytes) {
            return Err(std::io::Error::from(std::io::ErrorKind::InvalidData));
        }
        out.extend_from_slice(part);
        Ok(())
    })?;
    if out.len() != bytes {
        return Err("native output incomplete payload".into());
    }
    Ok(out)
}
