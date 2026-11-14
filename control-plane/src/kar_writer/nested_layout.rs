//! Writes one NESTED tensor section to its own staging file, so a later archive assembly needs bounded memory. Also
//! holds the NESTED shape rules that all writers share: validation of scales, books and planes, and the layout of
//! the section (padded sizes, plane strides, alignment).

use super::{
    Digest, File, NestedLayout, OpenOptions, Path, Placed, Read, SectionSummary, Seek, SeekFrom, Sha256, Tensor,
    TensorData, fs, validate_nested_file, write_section,
};

/// The nesting parameters of one tensor: its group size, nesting flag, plane range and level count.
#[derive(Clone, Copy)]
pub(super) struct NestedGeometry {
    pub(super) group: u16,
    pub(super) nesting: u8,
    pub(super) planes_min: u8,
    pub(super) planes_max: u8,
    pub(super) levels: u8,
}

/// The in-memory parts of a NESTED tensor: its scales, the books of its levels and its bit planes.
#[derive(Clone, Copy)]
pub(super) struct NestedSlices<'a> {
    pub(super) scales: &'a [u16],
    pub(super) books: &'a [&'a [u16]],
    pub(super) planes: &'a [&'a [u32]],
}

/// Write one canonical NESTED section for later bounded-memory archive assembly.
/// The destination must not exist and is meant to live in a private staging dir.
pub fn write_nested_section(
    destination: &Path,
    tensor: &Tensor<'_>,
) -> Result<SectionSummary, String> {
    let n_elements = validate_shape(tensor)?;
    let (layout, shape) = spool_layout(tensor, n_elements)?;
    let entry = spool_entry(tensor, n_elements, &layout);
    let mut output = create_new_file(destination)?;
    let result = write_spool(&mut output, &entry, layout.section_bytes);
    drop(output);
    if let Err(error) = result {
        let _ = fs::remove_file(destination);
        return Err(error);
    }
    let verified = verify_spool(destination, &entry, shape, layout.section_bytes);
    if verified.is_err() {
        let _ = fs::remove_file(destination);
    }
    verified
}

/// The layout of an in-memory NESTED tensor, checked against its slices, and its (group, levels).
fn spool_layout(tensor: &Tensor<'_>, n_elements: u64) -> Result<(NestedLayout, (u16, u8)), String> {
    let TensorData::Nested {
        group,
        nesting,
        planes_min,
        planes_max,
        scales,
        books,
        planes,
    } = &tensor.data
    else {
        return Err("KAR section spool requires in-memory NESTED tensor".into());
    };
    let levels = u8::try_from(planes.len()).map_err(|_| "too many KAR planes")?;
    let params = NestedGeometry {
        group: *group,
        nesting: *nesting,
        planes_min: *planes_min,
        planes_max: *planes_max,
        levels,
    };
    let layout = nested_layout(0, n_elements, params)?;
    let slices = NestedSlices {
        scales,
        books,
        planes,
    };
    validate_nested_slices(tensor.name, &layout, *group, slices)?;
    Ok((layout, (*group, levels)))
}

fn create_new_file(destination: &Path) -> Result<File, String> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
        .map_err(|error| error.to_string())
}

// The placement of a spooled section: the only section of its own file.
fn spool_entry<'a>(tensor: &'a Tensor<'a>, n_elements: u64, layout: &NestedLayout) -> Placed<'a> {
    Placed {
        tensor,
        name_offset: 0,
        n_elements,
        n_padded: layout.n_padded,
        section_offset: 0,
        section_bytes: layout.section_bytes,
        scales_offset: layout.scales_offset,
        books_offset: layout.books_offset,
        planes_offset: layout.planes_offset,
        plane_stride: layout.plane_stride,
        payload_crc32: 0,
    }
}

fn write_spool(output: &mut File, entry: &Placed<'_>, section_bytes: u64) -> Result<(), String> {
    write_section(output, entry)?;
    if output.metadata().map_err(|error| error.to_string())?.len() != section_bytes {
        return Err("KAR section spool size mismatch".into());
    }
    output.sync_all().map_err(|error| error.to_string())?;
    Ok(())
}

/// Re-read the spooled file: validate its layout and hash it.
fn verify_spool(
    destination: &Path,
    entry: &Placed<'_>,
    shape: (u16, u8),
    section_bytes: u64,
) -> Result<SectionSummary, String> {
    let mut file = File::open(destination).map_err(|error| error.to_string())?;
    validate_nested_file(&mut file, entry, 0, shape.0, shape.1)?;
    file.seek(SeekFrom::Start(0))
        .map_err(|error| error.to_string())?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(SectionSummary {
        bytes: section_bytes,
        digest: digest.finalize().into(),
    })
}

pub(super) fn validate_shape(tensor: &Tensor<'_>) -> Result<u64, String> {
    if !(1..=4).contains(&tensor.dims.len()) || tensor.source_dtype > 2 {
        return Err(format!(
            "{}: unsupported KAR dimensions or dtype",
            tensor.name
        ));
    }
    let n = tensor
        .dims
        .iter()
        .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
        .ok_or("KAR tensor shape overflow")?;
    if n == 0 {
        return Err("KAR tensor has zero elements".into());
    }
    Ok(n)
}

/// Level `i` of the books holds `2^(i+1)` finite f16 entries.
fn validate_books(name: &str, books: &[&[u16]]) -> Result<(), String> {
    for (index, book) in books.iter().enumerate() {
        if book.len() != 1usize << (index + 1) {
            return Err(format!("{name}: level book size mismatch"));
        }
        if book.iter().any(|bits| bits & 0x7c00 == 0x7c00) {
            return Err(format!("{name}: non-finite f16 codebook"));
        }
    }
    Ok(())
}

pub(super) fn validate_nested_slices(
    name: &str,
    layout: &NestedLayout,
    group: u16,
    slices: NestedSlices<'_>,
) -> Result<(), String> {
    let NestedSlices {
        scales,
        books,
        planes,
    } = slices;
    if books.len() != planes.len() {
        return Err(format!("{name}: level book count mismatch"));
    }
    if scales.len() as u64 != layout.n_padded / u64::from(group) {
        return Err(format!("{name}: scale count mismatch"));
    }
    if scales.iter().any(|bits| bits & 0x7c00 == 0x7c00) {
        return Err(format!("{name}: non-finite f16 scale"));
    }
    validate_books(name, books)?;
    if planes
        .iter()
        .any(|plane| plane.len() as u64 != layout.n_padded / 32)
    {
        return Err(format!("{name}: plane word count mismatch"));
    }
    Ok(())
}

pub(super) fn push_cstr(destination: &mut Vec<u8>, value: &str) -> Result<(), String> {
    if value.contains('\0') {
        return Err("KAR names cannot contain NUL".into());
    }
    destination.extend_from_slice(value.as_bytes());
    destination.push(0);
    Ok(())
}

pub(super) fn round_up(value: u64, alignment: u64) -> Result<u64, String> {
    value
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or("KAR aligned offset overflow".into())
}

fn check_nested_parameters(
    group: u64,
    nesting: u8,
    planes: (u8, u8),
    levels: u8,
) -> Result<(), String> {
    let (planes_min, planes_max) = planes;
    if group == 0
        || group > 1024
        || !group.is_multiple_of(32)
        || !(1..=16).contains(&levels)
        || nesting > 1
        || planes_min == 0
        || planes_min > planes_max
        || planes_max > levels
    {
        return Err("invalid nested KAR parameters".into());
    }
    Ok(())
}

pub(super) fn nested_layout(
    cursor: u64,
    n_elements: u64,
    params: NestedGeometry,
) -> Result<NestedLayout, String> {
    let levels = params.levels;
    let group = u64::from(params.group);
    let planes = (params.planes_min, params.planes_max);
    check_nested_parameters(group, params.nesting, planes, levels)?;
    let n_padded = padded_elements(n_elements, group)?;
    let groups = n_padded / group;
    let scales_bytes = groups.checked_mul(2).ok_or("KAR scales overflow")?;
    let books_offset = aligned_after(cursor, scales_bytes, "KAR scales overflow")?;
    let book_bytes = (1u64 << (levels as u32 + 2)) - 4;
    let planes_offset = aligned_after(books_offset, book_bytes, "KAR books overflow")?;
    let (stride, plane_stride) = plane_strides(n_padded)?;
    let section_bytes = nested_section_bytes(cursor, planes_offset, levels, stride)?;
    let payload_bits = nested_payload_bits(levels, n_padded, groups)?;
    Ok(NestedLayout {
        n_padded,
        section_bytes,
        scales_offset: cursor,
        books_offset,
        planes_offset,
        plane_stride,
        payload_bits,
    })
}

/// The section size: from the cursor to the end of the last plane, rounded up to 256.
fn nested_section_bytes(
    cursor: u64,
    planes_offset: u64,
    levels: u8,
    stride: u64,
) -> Result<u64, String> {
    let end = planes_offset
        .checked_add(
            (levels as u64)
                .checked_mul(stride)
                .ok_or("KAR planes overflow")?,
        )
        .ok_or("KAR planes overflow")?;
    round_up(
        end.checked_sub(cursor)
            .ok_or("KAR section offset underflow")?,
        256,
    )
}

fn padded_elements(n_elements: u64, group: u64) -> Result<u64, String> {
    n_elements
        .div_ceil(group)
        .checked_mul(group)
        .ok_or("KAR padded size overflow".into())
}

/// `start + bytes`, rounded up to 16; `overflow` is the error text of the addition.
fn aligned_after(start: u64, bytes: u64, overflow: &str) -> Result<u64, String> {
    round_up(start.checked_add(bytes).ok_or(overflow)?, 16)
}

/// The stride of one plane, as u64 and as the u32 of the directory record.
fn plane_strides(n_padded: u64) -> Result<(u64, u32), String> {
    let words = n_padded / 32;
    let stride = round_up(words.checked_mul(4).ok_or("KAR plane size overflow")?, 16)?;
    let plane_stride = u32::try_from(stride).map_err(|_| "KAR plane stride exceeds u32")?;
    Ok((stride, plane_stride))
}

fn nested_payload_bits(levels: u8, n_padded: u64, groups: u64) -> Result<u64, String> {
    (levels as u64)
        .checked_mul(n_padded)
        .and_then(|value| value.checked_add(groups.checked_mul(16)?))
        .ok_or("KAR payload bit count overflow".into())
}
