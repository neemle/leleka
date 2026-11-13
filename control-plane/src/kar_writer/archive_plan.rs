//! Layout stage of the KAR writer: the string table, the placement of every
//! section and the totals the header records.

use super::{
    HashSet, NestedGeometry, NestedLayout, NestedSlices, Placed, SourceIdentity, Tensor, TensorData, nested_layout,
    push_cstr, round_up, validate_nested_slices, validate_shape,
};

pub(super) struct Plan<'a> {
    pub(super) names: Vec<u8>,
    pub(super) source_name: u32,
    pub(super) source_arch: u32,
    pub(super) builder_name: u32,
    pub(super) directory_offset: u64,
    pub(super) directory_bytes: u64,
    pub(super) string_offset: u64,
    pub(super) payload_offset: u64,
    pub(super) archive_bytes: u64,
    pub(super) totals: Totals,
    pub(super) placed: Vec<Placed<'a>>,
}

pub(super) struct Totals {
    pub(super) elements: u64,
    pub(super) payload_bits: u64,
    pub(super) min_planes: u8,
    pub(super) max_planes: u8,
}

impl Totals {
    fn new() -> Self {
        Totals {
            elements: 0,
            payload_bits: 0,
            min_planes: u8::MAX,
            max_planes: 0,
        }
    }

    fn absorb(
        &mut self,
        layout: &NestedLayout,
        planes_min: u8,
        planes_max: u8,
    ) -> Result<(), String> {
        self.payload_bits = self
            .payload_bits
            .checked_add(layout.payload_bits)
            .ok_or("KAR payload bit count overflow")?;
        self.min_planes = self.min_planes.min(planes_min);
        self.max_planes = self.max_planes.max(planes_max);
        Ok(())
    }
}

struct Offsets {
    directory_offset: u64,
    directory_bytes: u64,
    string_offset: u64,
    payload_offset: u64,
}

impl Offsets {
    fn compute(tensor_count: usize, names_len: usize) -> Result<Self, String> {
        let directory_offset = 256u64;
        let directory_bytes = (tensor_count as u64)
            .checked_mul(192)
            .ok_or("KAR directory overflow")?;
        let string_offset = round_up(directory_offset + directory_bytes, 64)?;
        let payload_offset = round_up(string_offset + names_len as u64, 256)?;
        Ok(Offsets {
            directory_offset,
            directory_bytes,
            string_offset,
            payload_offset,
        })
    }
}

struct Strings {
    names: Vec<u8>,
    tensor_offsets: Vec<u32>,
    source_name: u32,
    source_arch: u32,
    builder_name: u32,
}

struct Geometry {
    n_padded: u64,
    section_bytes: u64,
    scales_offset: u64,
    books_offset: u64,
    planes_offset: u64,
    plane_stride: u32,
}

impl From<&NestedLayout> for Geometry {
    fn from(layout: &NestedLayout) -> Self {
        Geometry {
            n_padded: layout.n_padded,
            section_bytes: layout.section_bytes,
            scales_offset: layout.scales_offset,
            books_offset: layout.books_offset,
            planes_offset: layout.planes_offset,
            plane_stride: layout.plane_stride,
        }
    }
}

pub(super) fn plan<'a>(
    tensors: &'a [Tensor<'a>],
    source: &SourceIdentity<'_>,
) -> Result<Plan<'a>, String> {
    let strings = build_strings(tensors, source)?;
    let offsets = Offsets::compute(tensors.len(), strings.names.len())?;
    let mut totals = Totals::new();
    let (placed, archive_bytes) = place_all(
        tensors,
        &strings.tensor_offsets,
        offsets.payload_offset,
        &mut totals,
    )?;
    if totals.elements > source.total_elements {
        return Err("KAR tensors exceed source element count".into());
    }
    Ok(Plan {
        names: strings.names,
        source_name: strings.source_name,
        source_arch: strings.source_arch,
        builder_name: strings.builder_name,
        directory_offset: offsets.directory_offset,
        directory_bytes: offsets.directory_bytes,
        string_offset: offsets.string_offset,
        payload_offset: offsets.payload_offset,
        archive_bytes,
        totals,
        placed,
    })
}

fn place_all<'a>(
    tensors: &'a [Tensor<'a>],
    name_offsets: &[u32],
    payload_offset: u64,
    totals: &mut Totals,
) -> Result<(Vec<Placed<'a>>, u64), String> {
    let mut cursor = payload_offset;
    let mut placed = Vec::with_capacity(tensors.len());
    for (tensor, &name_offset) in tensors.iter().zip(name_offsets) {
        let entry = place(tensor, name_offset, cursor, totals)?;
        cursor = cursor
            .checked_add(entry.section_bytes)
            .ok_or("KAR archive size overflow")?;
        placed.push(entry);
    }
    Ok((placed, cursor))
}

fn append_string(names: &mut Vec<u8>, value: &str) -> Result<u32, String> {
    let offset = u32::try_from(names.len()).map_err(|_| "KAR string table is too large")?;
    push_cstr(names, value)?;
    Ok(offset)
}

fn build_strings(tensors: &[Tensor<'_>], source: &SourceIdentity<'_>) -> Result<Strings, String> {
    let mut names = Vec::new();
    let mut tensor_offsets = Vec::with_capacity(tensors.len());
    let mut unique = HashSet::new();
    for tensor in tensors {
        if tensor.name.is_empty() || !unique.insert(tensor.name) {
            return Err("KAR tensor names must be nonempty and unique".into());
        }
        tensor_offsets.push(append_string(&mut names, tensor.name)?);
    }
    let source_name = append_string(&mut names, source.name)?;
    let source_arch = append_string(&mut names, source.architecture)?;
    let builder_name = append_string(&mut names, source.builder)?;
    if names.len() > 64 * 1024 * 1024 {
        return Err("KAR string table exceeds inspector limit".into());
    }
    Ok(Strings {
        names,
        tensor_offsets,
        source_name,
        source_arch,
        builder_name,
    })
}

fn place<'a>(
    tensor: &'a Tensor<'a>,
    name_offset: u32,
    cursor: u64,
    totals: &mut Totals,
) -> Result<Placed<'a>, String> {
    let n_elements = validate_shape(tensor)?;
    totals.elements = totals
        .elements
        .checked_add(n_elements)
        .ok_or("KAR element count overflow")?;
    let geometry = geometry(tensor, n_elements, cursor, totals)?;
    Ok(Placed {
        tensor,
        name_offset,
        n_elements,
        n_padded: geometry.n_padded,
        section_offset: cursor,
        section_bytes: geometry.section_bytes,
        scales_offset: geometry.scales_offset,
        books_offset: geometry.books_offset,
        planes_offset: geometry.planes_offset,
        plane_stride: geometry.plane_stride,
        payload_crc32: 0,
    })
}

fn geometry(
    tensor: &Tensor<'_>,
    n_elements: u64,
    cursor: u64,
    totals: &mut Totals,
) -> Result<Geometry, String> {
    match &tensor.data {
        TensorData::Raw(raw) => {
            raw_geometry(tensor, n_elements, raw.len() as u64, "RAW byte count")
        }
        TensorData::RawFile { bytes, .. } => {
            raw_geometry(tensor, n_elements, *bytes, "RAW file byte count")
        }
        TensorData::Nested { .. } => nested_geometry(tensor, n_elements, cursor, totals),
        TensorData::NestedFile { .. } => nested_file_geometry(tensor, n_elements, cursor, totals),
    }
}

fn raw_geometry(
    tensor: &Tensor<'_>,
    n_elements: u64,
    bytes: u64,
    what: &str,
) -> Result<Geometry, String> {
    let width = if tensor.source_dtype == 0 { 4 } else { 2 };
    if bytes
        != n_elements
            .checked_mul(width)
            .ok_or("KAR RAW byte count overflow")?
    {
        return Err(format!(
            "{}: {} differs from tensor shape",
            tensor.name, what
        ));
    }
    Ok(Geometry {
        n_padded: n_elements,
        section_bytes: round_up(bytes, 256)?,
        scales_offset: 0,
        books_offset: 0,
        planes_offset: 0,
        plane_stride: 0,
    })
}

fn nested_geometry(
    tensor: &Tensor<'_>,
    n_elements: u64,
    cursor: u64,
    totals: &mut Totals,
) -> Result<Geometry, String> {
    #[rustfmt::skip]
    let TensorData::Nested { group, nesting, planes_min, planes_max, scales, books, planes } =
        &tensor.data else { unreachable!() };
    let levels = u8::try_from(planes.len()).map_err(|_| "too many KAR planes")?;
    let params = NestedGeometry {
        group: *group,
        nesting: *nesting,
        planes_min: *planes_min,
        planes_max: *planes_max,
        levels,
    };
    let layout = nested_layout(cursor, n_elements, params)?;
    let slices = NestedSlices {
        scales,
        books,
        planes,
    };
    validate_nested_slices(tensor.name, &layout, *group, slices)?;
    totals.absorb(&layout, *planes_min, *planes_max)?;
    Ok(Geometry::from(&layout))
}

fn nested_file_geometry(
    tensor: &Tensor<'_>,
    n_elements: u64,
    cursor: u64,
    totals: &mut Totals,
) -> Result<Geometry, String> {
    #[rustfmt::skip]
    let TensorData::NestedFile { group, nesting, planes_min, planes_max, levels, bytes, .. } =
        &tensor.data else { unreachable!() };
    let params = NestedGeometry {
        group: *group,
        nesting: *nesting,
        planes_min: *planes_min,
        planes_max: *planes_max,
        levels: *levels,
    };
    let layout = nested_layout(cursor, n_elements, params)?;
    if *bytes != layout.section_bytes {
        return Err(format!(
            "{}: nested file section size mismatch",
            tensor.name
        ));
    }
    totals.absorb(&layout, *planes_min, *planes_max)?;
    Ok(Geometry::from(&layout))
}
