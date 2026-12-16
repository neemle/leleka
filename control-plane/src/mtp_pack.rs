//! Structural preflight for the Q2 MTP runtime of a served model.
//! Checks MTP tensor geometry, not values, base-model pairing or draft quality.
use leleka_model_profile::DraftShape;
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::Read,
    path::Path,
};

const INDEX_LIMIT: u64 = 64 * 1024;
/// The draft shapes the served models have. The size of `experts.bin` (Strata 41cf05a0,
/// include/strata/kernels/cpu/expert.hpp: NE * BLOB) says which one a directory holds; the runtime then checks it
/// against the model it serves.
const SHAPES: [DraftShape; 2] = [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B];

fn shape_of(expert_bytes: u64) -> Result<DraftShape, &'static str> {
    SHAPES
        .into_iter()
        .find(|shape| shape.expert_bank_bytes() as u64 == expert_bytes)
        .ok_or("MTP Q2 experts size does not match the draft profile of a served model")
}

fn regular(path: &Path) -> Result<File, &'static str> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path).map_err(|_| "cannot open MTP runtime file")?;
    let meta = file.metadata().map_err(|_| "cannot inspect MTP runtime file")?;
    if !meta.is_file()
        || fs::symlink_metadata(path).map_err(|_| "cannot inspect MTP file path")?.file_type().is_symlink()
    {
        return Err("MTP runtime files must be regular files, not symlinks");
    }
    Ok(file)
}

/// The text of `dense.txt`, which must be a regular UTF-8 file of at most `INDEX_LIMIT` bytes.
fn read_index(directory: &Path) -> Result<String, &'static str> {
    let index = regular(&directory.join("dense.txt"))?;
    if index.metadata().map_err(|_| "cannot inspect MTP index")?.len() > INDEX_LIMIT {
        return Err("MTP index exceeds 64 KiB limit");
    }
    let mut text = String::new();
    index.take(INDEX_LIMIT + 1).read_to_string(&mut text).map_err(|_| "cannot read UTF-8 MTP index")?;
    if text.len() as u64 > INDEX_LIMIT {
        return Err("MTP index exceeds 64 KiB limit");
    }
    Ok(text)
}

pub fn check(directory: &Path) -> Result<(), &'static str> {
    let meta = fs::symlink_metadata(directory).map_err(|_| "MTP runtime directory is absent")?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err("MTP pack must be a directory, not a symlink");
    }
    let text = read_index(directory)?;
    let dense = regular(&directory.join("dense.bin"))?.metadata().map_err(|_| "cannot inspect MTP dense file")?.len();
    let experts = regular(&directory.join("experts.bin"))?.metadata().map_err(|_| "cannot inspect MTP experts")?.len();
    validate_index(&shape_of(experts)?, &text, dense)
}

type Shapes<'a> = HashMap<&'a str, (&'a str, u64, u64)>;

fn validate_index(shape: &DraftShape, text: &str, dense_bytes: u64) -> Result<(), &'static str> {
    if !text.is_ascii() {
        return Err("MTP index must use the ASCII engine format");
    }
    let mut tensors = HashMap::new();
    let mut ranges = Vec::new();
    for line in text.lines().filter(|s| !s.is_empty()) {
        let fields: Vec<_> = line.split_whitespace().collect();
        check_row_head(&fields, &tensors)?;
        let (rows, cols, range) = parse_row(&fields, dense_bytes)?;
        tensors.insert(fields[0], (fields[1], rows, cols));
        ranges.push(range);
    }
    check_shapes(shape, &tensors)?;
    check_ranges(ranges, dense_bytes)
}

/// The row has six fields, the index is not oversized and the name is well formed and new.
fn check_row_head(fields: &[&str], tensors: &Shapes) -> Result<(), &'static str> {
    if fields.len() != 6 || tensors.len() >= 128 {
        return Err("malformed or oversized MTP tensor index");
    }
    let name = fields[0];
    if name.len() > 180
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"._".contains(&b))
        || tensors.contains_key(name)
    {
        return Err("invalid or duplicate MTP tensor name");
    }
    Ok(())
}

/// The geometry and byte range of one row: `(rows, cols, (offset, end))`.
fn parse_row(fields: &[&str], dense_bytes: u64) -> Result<(u64, u64, (u64, u64)), &'static str> {
    let (rows, cols, offset, bytes) = row_numbers(fields)?;
    if row_size(fields[1], rows, cols)?.checked_mul(rows) != Some(bytes) {
        return Err("MTP tensor byte count mismatch");
    }
    let end = offset.checked_add(bytes).ok_or("MTP tensor range overflow")?;
    if end > dense_bytes {
        return Err("MTP dense tensor extends beyond file");
    }
    Ok((rows, cols, (offset, end)))
}

/// The `(rows, cols, offset, bytes)` of a row, parsed and checked for sane dimensions and alignment.
fn row_numbers(fields: &[&str]) -> Result<(u64, u64, u64, u64), &'static str> {
    let numbers = fields[2..]
        .iter()
        .map(|s| s.parse::<u64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "invalid MTP tensor dimensions or offsets")?;
    let (rows, cols, offset, bytes) = (numbers[0], numbers[1], numbers[2], numbers[3]);
    if rows == 0 || cols == 0 || rows > i32::MAX as u64 || cols > i32::MAX as u64 || offset % 256 != 0 {
        return Err("invalid MTP tensor dimensions or alignment");
    }
    Ok((rows, cols, offset, bytes))
}

/// The bytes of one row of a `kind` tensor.
fn row_size(kind: &str, rows: u64, cols: u64) -> Result<u64, &'static str> {
    match kind {
        "f32" if rows == 1 => cols.checked_mul(4),
        "bf16" => cols.checked_mul(2),
        "q8_0" if cols.is_multiple_of(32) => (cols / 32).checked_mul(34),
        _ => return Err("unsupported MTP tensor kind or row shape"),
    }
    .ok_or("MTP tensor row size overflow")
}

/// Every required tensor is present with the runtime's dtype and shape; an optional one (the indexer, which the draft
/// never reads) matches when present.
fn check_shapes(shape: &DraftShape, tensors: &Shapes) -> Result<(), &'static str> {
    let required = shape.dense_tensors(false);
    for tensor in shape.dense_tensors(true) {
        let optional = required.iter().all(|t| t.name != tensor.name);
        let wanted = (tensor.kind.name(), tensor.rows as u64, tensor.columns as u64);
        let found = tensors.get(tensor.name);
        if found.is_none_or(|found| *found != wanted) && !(optional && found.is_none()) {
            return Err("MTP tensor dtype or geometry does not match the current runtime");
        }
    }
    Ok(())
}

/// The ranges do not overlap and end exactly at the end of the dense file.
fn check_ranges(mut ranges: Vec<(u64, u64)>, dense_bytes: u64) -> Result<(), &'static str> {
    ranges.sort_unstable();
    if ranges.windows(2).any(|p| p[0].1 > p[1].0) {
        return Err("MTP dense tensor ranges overlap");
    }
    if ranges.last().map(|r| r.1) != Some(dense_bytes) {
        return Err("MTP dense file has unindexed trailing bytes");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const FLASH: DraftShape = DraftShape::FLASH_NEXT;
    const FLASH_EXPERT_BYTES: u64 = 707_788_800;

    /// The index of `shape` with its indexer tensors, and the length of the dense file it describes.
    fn fixture_of(shape: DraftShape) -> (String, u64) {
        let mut text = String::new();
        let mut end = 0u64;
        for t in shape.dense_tensors(true) {
            let (name, kind, rows, columns) = (t.name, t.kind.name(), t.rows, t.columns);
            text.push_str(&format!("{name} {kind} {rows} {columns} {} {}\n", t.offset, t.bytes()));
            end = (t.offset + t.bytes()) as u64;
        }
        (text, end)
    }
    fn fixture() -> (String, u64) {
        fixture_of(FLASH)
    }
    fn validate_flash(text: &str, bytes: u64) -> Result<(), &'static str> {
        validate_index(&FLASH, text, bytes)
    }
    #[test]
    fn flash_next_sizes_are_those_of_the_shipped_pack() {
        assert_eq!(fixture().1, 116_099_072);
        assert_eq!(FLASH.expert_bank_bytes() as u64, FLASH_EXPERT_BYTES);
    }
    #[test]
    fn the_expert_file_size_names_the_shape_and_the_index_must_agree_with_it() {
        let qwen4 = shape_of(226_492_416).unwrap();
        assert!(qwen4 == DraftShape::QWEN4_35B);
        let (text, bytes) = fixture_of(qwen4);
        validate_index(&qwen4, &text, bytes).unwrap();
        assert!(validate_flash(&text, bytes).is_err());
        assert!(shape_of(FLASH_EXPERT_BYTES - 1).is_err());
    }
    #[test]
    fn validates_layout_and_rejects_malformed_mtp() {
        let (text, bytes) = fixture();
        validate_flash(&text, bytes).unwrap();
        for invalid in [
            text.replacen(' ', "\u{a0}", 1),
            text.replacen("q8_0", "bf16", 1),
            text.replacen("2560 2560", "0 2560", 1),
            text.replacen("2560 2560", "2560 31", 1),
            text.replacen("0 6963200", "1 6963200", 1),
            text.replacen("0 6963200", "0 6963201", 1),
            text.replacen("6963200 6963200", "0 6963200", 1),
            text.lines().skip(1).collect::<Vec<_>>().join("\n"),
            format!("{text}{}\n", text.lines().next().unwrap()),
            text.replacen("fc_hidden", "fc_embedding", 1),
            text.replacen("2560 2560", "18446744073709551615 2560", 1),
        ] {
            assert!(validate_flash(&invalid, bytes).is_err());
        }
        assert!(validate_flash(&text, bytes - 1).is_err());
        assert!(validate_flash(&text, bytes + 1).is_err());
    }
    #[test]
    fn rejects_byte_consistent_transposed_or_undersized_tensors() {
        let (text, bytes) = fixture();
        for tensor in FLASH.dense_tensors(true) {
            let name = tensor.name;
            let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
            let line = lines.iter_mut().find(|line| line.starts_with(&format!("{name} "))).unwrap();
            let mut fields: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            let rows: u64 = fields[2].parse().unwrap();
            let cols: u64 = fields[3].parse().unwrap();
            if fields[1] != "f32" && rows != cols {
                fields.swap(2, 3); // Same elements, range and byte count; wrong kernel geometry.
            } else {
                fields[3] = (cols / 2).to_string();
                fields[5] = (fields[5].parse::<u64>().unwrap() / 2).to_string();
            }
            *line = fields.join(" ");
            assert!(validate_flash(&lines.join("\n"), bytes).unwrap_err().contains("geometry"), "{name}");
        }
    }
    /// Create `name` in `dir` as a sparse file of `len` bytes.
    fn sized(dir: &Path, name: &str, len: u64) {
        File::create(dir.join(name)).unwrap().set_len(len).unwrap();
    }

    /// A symlink in place of the dense file is refused.
    fn refuses_symlinked_dense(dir: &Path) {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join("experts.bin"), dir.join("dense.bin")).unwrap();
            assert!(check(dir).is_err());
            fs::remove_file(dir.join("dense.bin")).unwrap();
        }
        #[cfg(not(unix))]
        let _ = dir;
    }

    /// A FIFO in place of the index is refused without waiting for a writer.
    fn refuses_fifo_index(dir: &Path) {
        #[cfg(unix)]
        {
            fs::remove_file(dir.join("dense.txt")).unwrap();
            let path = std::ffi::CString::new(dir.join("dense.txt").as_os_str().as_encoded_bytes()).unwrap();
            assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
            assert!(check(dir).is_err()); // Must return without waiting for a FIFO writer.
        }
        #[cfg(not(unix))]
        let _ = dir;
    }

    #[test]
    fn checks_sparse_files_without_loading_payloads() {
        let dir = std::env::temp_dir().join(format!("leleka-mtp-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let (text, bytes) = fixture();
        fs::write(dir.join("dense.txt"), text).unwrap();
        sized(&dir, "dense.bin", bytes);
        sized(&dir, "experts.bin", FLASH_EXPERT_BYTES);
        check(&dir).unwrap();
        sized(&dir, "experts.bin", FLASH_EXPERT_BYTES - 1);
        assert!(check(&dir).is_err());
        sized(&dir, "experts.bin", FLASH_EXPERT_BYTES);
        fs::remove_file(dir.join("dense.bin")).unwrap();
        assert!(check(&dir).is_err());
        refuses_symlinked_dense(&dir);
        sized(&dir, "dense.bin", bytes);
        fs::write(dir.join("dense.txt"), " ".repeat(INDEX_LIMIT as usize + 1)).unwrap();
        assert!(check(&dir).is_err());
        refuses_fifo_index(&dir);
        fs::remove_dir_all(dir).unwrap();
    }
}
