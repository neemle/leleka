//! The directory records of a KAR archive, checked one by one against the header totals.

use super::{HashSet, KarHeader, KarTensorSource, Section, u16_at, u32_at, u64_at};

use super::nested::{Nested, check_raw};

/// The running totals of the record loop; `finish` compares them with the header.
pub(super) struct RecordScan<'a> {
    seen_names: HashSet<&'a str>,
    elements_sum: u64,
    bits_sum: u64,
    previous_end: u64,
    min_planes: u8,
    pub(super) max_planes: u8,
    pub(super) sections: Vec<Section>,
    pub(super) sources: Vec<KarTensorSource>,
}

impl<'a> RecordScan<'a> {
    pub(super) fn new(header: &KarHeader) -> Result<Self, String> {
        let count = header.tensor_count as usize;
        let mut seen_names = HashSet::new();
        seen_names.try_reserve(count).map_err(|_| "KAR allocation failed")?;
        let mut sections = Vec::new();
        sections.try_reserve_exact(count).map_err(|_| "KAR allocation failed")?;
        let mut sources = Vec::new();
        sources.try_reserve_exact(count).map_err(|_| "KAR allocation failed")?;
        Ok(Self {
            seen_names,
            elements_sum: 0,
            bits_sum: 0,
            previous_end: header.payload_offset,
            min_planes: u8::MAX,
            max_planes: 0,
            sections,
            sources,
        })
    }

    pub(super) fn record(&mut self, header: &KarHeader, names: &'a [u8], record: &[u8]) -> Result<(), String> {
        let name = self.unique_name(names, record)?;
        let dims = record_dims(record)?;
        let n_elements = element_count(record, &dims)?;
        self.elements_sum = self.elements_sum.checked_add(n_elements).ok_or("KAR model element count overflow")?;
        self.sources.push(tensor_source(name, &dims, record, n_elements));
        let section_end = self.add_section(header, record)?;
        if record[7] == 0 { self.nested(record, n_elements, section_end) } else { check_raw(record, n_elements) }
    }

    pub(super) fn finish(&self, header: &KarHeader, header_bytes: &[u8]) -> Result<(), String> {
        let min_planes = if self.min_planes == u8::MAX { 0 } else { self.min_planes };
        if self.previous_end != header.archive_bytes
            || self.elements_sum != header.total_elements
            || self.bits_sum != header.payload_bits
            || header_bytes[104] != min_planes
            || header_bytes[105] != self.max_planes
        {
            return Err("KAR aggregate metadata mismatch".into());
        }
        Ok(())
    }

    fn unique_name(&mut self, names: &'a [u8], record: &[u8]) -> Result<&'a str, String> {
        let name_start = u32_at(record, 0) as usize;
        let name_len = u16_at(record, 4) as usize;
        let name_end = name_start.checked_add(name_len).ok_or("KAR name offset overflow")?;
        if name_end >= names.len() || names[name_end] != 0 {
            return Err("invalid KAR tensor name bounds".into());
        }
        let name = std::str::from_utf8(&names[name_start..name_end]).map_err(|_| "KAR tensor name is not UTF-8")?;
        if !self.seen_names.insert(name) {
            return Err("duplicate KAR tensor name".into());
        }
        Ok(name)
    }

    /// Checks that the section follows the previous one and lies inside the archive; returns its end.
    fn add_section(&mut self, header: &KarHeader, record: &[u8]) -> Result<u64, String> {
        let section_offset = u64_at(record, 112);
        let section_bytes = u64_at(record, 120);
        let section_end = section_offset.checked_add(section_bytes).ok_or("KAR tensor section overflow")?;
        if section_offset != self.previous_end
            || !section_offset.is_multiple_of(256)
            || section_end > header.archive_bytes
        {
            return Err("KAR tensor sections are not contiguous or bounded".into());
        }
        self.previous_end = section_end;
        self.sections.push(Section { offset: section_offset, bytes: section_bytes, crc32: u32_at(record, 108) });
        Ok(section_end)
    }

    fn nested(&mut self, record: &[u8], n_elements: u64, section_end: u64) -> Result<(), String> {
        let nested = Nested::read(record, n_elements)?;
        nested.check_layout(record, u64_at(record, 112), section_end)?;
        self.bits_sum = self.bits_sum.checked_add(nested.coded_bits()?).ok_or("KAR coded bit count overflow")?;
        self.min_planes = self.min_planes.min(record[43]);
        self.max_planes = self.max_planes.max(record[44]);
        Ok(())
    }
}

/// The dimensions of a record (as many as it declares) after the layout and unused-dimension checks.
fn record_dims(record: &[u8]) -> Result<Vec<u64>, String> {
    let n_dims = record[6] as usize;
    if !(1..=4).contains(&n_dims) || record[7] > 1 || record[40] != 0 || record[41] > 2 {
        return Err("unsupported KAR tensor layout".into());
    }
    let mut dims = (0..4).map(|index| u64_at(record, 8 + index * 8)).collect::<Vec<_>>();
    if dims[n_dims..].iter().any(|dim| *dim != 1) {
        return Err("invalid KAR unused dimension".into());
    }
    dims.truncate(n_dims);
    Ok(dims)
}

fn element_count(record: &[u8], dims: &[u64]) -> Result<u64, String> {
    let product = dims.iter().try_fold(1u64, |acc, dim| acc.checked_mul(*dim)).ok_or("KAR tensor shape overflow")?;
    let n_elements = u64_at(record, 48);
    if product != n_elements || n_elements == 0 {
        return Err("KAR tensor element count mismatch".into());
    }
    Ok(n_elements)
}

fn tensor_source(name: &str, dims: &[u64], record: &[u8], n_elements: u64) -> KarTensorSource {
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&record[128..160]);
    KarTensorSource {
        name: name.to_owned(),
        dimensions: dims.to_vec(),
        dtype: record[41],
        digest,
        offset: u64_at(record, 160),
        section_bytes: u64_at(record, 120),
        storage_class: record[7],
        n_elements,
        planes_min: record[43],
        planes_max: record[44],
        section_offset: u64_at(record, 112),
        planes_offset: u64_at(record, 96),
        plane_stride_bytes: u32_at(record, 104),
    }
}
