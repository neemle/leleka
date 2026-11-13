//! Methods of `TinyOwner`: `new`, `replace_metadata_key_after_open`, `set_metadata_u16_after_open`, `set_metadata_i3...
//! Implements `Drop for TinyOwner`.

use super::{
    AtomicU64, BTreeMap, Digest, Meta, MetadataLocation, OpenOptions, Ordering, PathBuf, Seek, SeekFrom, Sha256,
    TensorInfo, TinyOwner, VerifiedGgufFile, Write, byte_len, string,
};

fn fixture_directory() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/stra157-sdet/fixtures");
    std::fs::create_dir_all(&fixture_root).unwrap();
    let directory =
        fixture_root.join(format!("leleka-sdet143-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir(&directory).unwrap();
    directory
}

/// A type tag followed by its payload bytes.
fn tagged(bytes: &mut Vec<u8>, tag: u32, payload: &[u8]) {
    bytes.extend(tag.to_le_bytes());
    bytes.extend(payload);
}

/// One metadata value in the GGUF encoding, type tag first.
fn encode_meta(bytes: &mut Vec<u8>, value: Meta) {
    match value {
        Meta::U16(v) => tagged(bytes, 2, &v.to_le_bytes()),
        Meta::I32(v) => tagged(bytes, 5, &v.to_le_bytes()),
        Meta::U64(v) => tagged(bytes, 10, &v.to_le_bytes()),
        Meta::F32(v) => tagged(bytes, 6, &v.to_le_bytes()),
        Meta::Text(v) => {
            bytes.extend(8u32.to_le_bytes());
            string(bytes, &v);
        }
        Meta::U64s(v) => {
            bytes.extend(9u32.to_le_bytes());
            bytes.extend(10u32.to_le_bytes());
            bytes.extend((v.len() as u64).to_le_bytes());
            for x in v {
                bytes.extend(x.to_le_bytes());
            }
        }
        Meta::Texts(v) => {
            bytes.extend(9u32.to_le_bytes());
            bytes.extend(8u32.to_le_bytes());
            bytes.extend((v.len() as u64).to_le_bytes());
            for x in v {
                string(bytes, &x);
            }
        }
    }
}

/// Writes every key/value pair and returns where each key and value landed.
fn write_metadata(bytes: &mut Vec<u8>, metadata: BTreeMap<String, Meta>) -> BTreeMap<String, MetadataLocation> {
    let mut metadata_locations = BTreeMap::new();
    for (key, value) in metadata {
        let key_offset = bytes.len() + 8;
        string(bytes, &key);
        let kind_offset = bytes.len();
        encode_meta(bytes, value);
        let kind = u32::from_le_bytes(bytes[kind_offset..kind_offset + 4].try_into().unwrap());
        metadata_locations.insert(key, MetadataLocation { key: key_offset, value: kind_offset + 4, kind });
    }
    metadata_locations
}

/// Writes the tensor table and returns the tensors with their synthetic payloads.
fn write_tensor_table(
    bytes: &mut Vec<u8>,
    rows: &[(String, u32, Vec<u64>)],
    shard: u64,
) -> (Vec<TensorInfo>, Vec<Vec<u8>>) {
    let mut tensors = Vec::new();
    let mut payloads = Vec::new();
    let mut offset = 0u64;
    for (number, (name, kind, dims)) in rows.iter().enumerate() {
        offset = offset.div_ceil(32) * 32;
        let size = byte_len(*kind, dims);
        string(bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            bytes.extend(d.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
        tensors.push(TensorInfo { name: name.clone(), dimensions: dims.clone(), kind: *kind, offset, bytes: size });
        payloads.push((0..size).map(|i| ((i * 17 + number as u64 * 43 + shard * 97) % 251) as u8).collect::<Vec<_>>());
        offset += size;
    }
    (tensors, payloads)
}

impl TinyOwner {
    pub fn new(shard: u64, rows: &[(String, u32, Vec<u64>)], mut metadata: BTreeMap<String, Meta>) -> Self {
        let directory = fixture_directory();
        let path = directory.join("synthetic.gguf");
        metadata.insert("split.no".to_owned(), Meta::U16(shard as u16));
        metadata.insert("split.count".to_owned(), Meta::U16(2));
        metadata.insert("split.tensors.count".to_owned(), Meta::I32(1224));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((rows.len() as u64).to_le_bytes());
        bytes.extend((metadata.len() as u64).to_le_bytes());
        let metadata_locations = write_metadata(&mut bytes, metadata);
        let (tensors, payloads) = write_tensor_table(&mut bytes, rows, shard);
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        let data_start = bytes.len();
        for (tensor, payload) in tensors.iter().zip(&payloads) {
            bytes.resize(data_start + tensor.offset as usize, 0);
            bytes.extend(payload);
        }
        std::fs::write(&path, &bytes).unwrap();
        Self { directory, path, tensors, payloads, bytes, metadata_locations }
    }

    /// Mutate only a metadata key's bytes after VerifiedGgufFile::open.
    /// This is deliberate same-size test fault injection, not an immutability
    /// guarantee for production files.
    pub fn replace_metadata_key_after_open(&self, key: &str, replacement: &str) {
        assert_eq!(key.len(), replacement.len());
        let location = self.metadata_locations.get(key).unwrap();
        self.write_same_size(location.key, replacement.as_bytes());
    }

    pub fn set_metadata_u16_after_open(&self, key: &str, value: u16) {
        let location = self.metadata_locations.get(key).unwrap();
        assert_eq!(location.kind, 2);
        self.write_same_size(location.value, &value.to_le_bytes());
    }

    pub fn set_metadata_i32_after_open(&self, key: &str, value: i32) {
        let location = self.metadata_locations.get(key).unwrap();
        assert_eq!(location.kind, 5);
        self.write_same_size(location.value, &value.to_le_bytes());
    }

    pub(super) fn write_same_size(&self, offset: usize, bytes: &[u8]) {
        let before = std::fs::metadata(&self.path).unwrap().len();
        let mut file = OpenOptions::new().write(true).open(&self.path).unwrap();
        file.seek(SeekFrom::Start(offset as u64)).unwrap();
        file.write_all(bytes).unwrap();
        file.flush().unwrap();
        drop(file);
        assert_eq!(std::fs::metadata(&self.path).unwrap().len(), before);
    }

    pub fn open(&self) -> VerifiedGgufFile {
        let digest = Sha256::digest(&self.bytes);
        let hex = digest.iter().map(|b| format!("{b:02x}")).collect::<String>();
        VerifiedGgufFile::open(&self.path, &format!("sha256:{hex}")).unwrap()
    }
    pub fn replace_path(&self) {
        std::fs::rename(&self.path, self.directory.join("original-owned.gguf")).unwrap();
        std::fs::write(&self.path, b"PATH REPLACEMENT MUST NOT BE READ").unwrap();
    }
}
impl Drop for TinyOwner {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}
