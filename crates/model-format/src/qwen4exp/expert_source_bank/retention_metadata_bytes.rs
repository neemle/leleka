//! Support for resident expert banks: retention metadata size, error Display, checked bank descriptors and expert
//! shape/stride checks, the MemAvailable reading and admission, and the ResidentExpertBank report and tensor access.

use super::{
    BANKS, Bank, BankDescriptor, BindingError, Error, FUTURE_HEADROOM, LayerRole, ResidentExpertBank,
    ResidentExpertSourceError, ResidentExpertSourceReport, ResolvedTensor, SOURCE_CAP, TensorRole, fmt, gguf,
    plan_stream_rows, size_of,
};
#[cfg(target_os = "linux")]
use std::{fs::File, io::Read};

// Rc headers plus the small owners, never a second encoded payload allocation.
pub(super) fn retention_metadata_bytes() -> Result<usize, ResidentExpertSourceError> {
    BANKS
        .checked_mul(gguf::ResidentTensor::retention_metadata_bytes())
        .and_then(|n| n.checked_add(size_of::<Vec<Bank>>() + 2 * size_of::<usize>()))
        .ok_or(ResidentExpertSourceError::MemoryAdmission)
}
impl fmt::Display for ResidentExpertSourceError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "resident expert source: {self:?}")
    }
}
impl Error for ResidentExpertSourceError {}

pub(super) fn checked_descriptor(
    role: TensorRole,
    tensor: &ResolvedTensor,
) -> Result<BankDescriptor, ResidentExpertSourceError> {
    let (columns, rows, kinds) = expert_shape(role)?;
    if tensor.shard != 0 || tensor.dimensions != [columns, rows, 512] || !kinds.contains(&tensor.kind) {
        return Err(ResidentExpertSourceError::Geometry);
    }
    check_expert_strides(role, tensor, rows)?;
    Ok(BankDescriptor {
        role,
        tensor_number: tensor.tensor_number,
        raw_kind: tensor.kind,
        absolute_start: tensor.absolute_start,
        file_size: tensor.file_size,
        bytes: usize::try_from(tensor.byte_length).map_err(|_| ResidentExpertSourceError::Geometry)?,
    })
}

/// (columns, rows, admitted GGUF kinds) of the routed-expert tensor of a role.
fn expert_shape(role: TensorRole) -> Result<(u64, u64, &'static [u32]), ResidentExpertSourceError> {
    use LayerRole as L;
    match role {
        TensorRole::Layer { layer, role: L::FfnGateExperts | L::FfnUpExperts } if layer < 48 => {
            Ok((2560, 640, &[18, 21, 22, 23]))
        }
        TensorRole::Layer { layer, role: L::FfnDownExperts } if layer < 48 => Ok((640, 2560, &[20, 42])),
        _ => Err(ResidentExpertSourceError::Geometry),
    }
}

/// The 512 experts are equal, contiguous spans that fill the tensor exactly.
fn check_expert_strides(role: TensorRole, tensor: &ResolvedTensor, rows: u64) -> Result<(), ResidentExpertSourceError> {
    let first = plan_stream_rows(tensor, role, 0, rows, Some(0)).map_err(|_| ResidentExpertSourceError::Geometry)?;
    let last = plan_stream_rows(tensor, role, 0, rows, Some(511)).map_err(|_| ResidentExpertSourceError::Geometry)?;
    if first.0 != 0
        || first.1 == 0
        || first.1.checked_mul(512) != Some(tensor.byte_length)
        || Some(last.0) != first.1.checked_mul(511)
        || last.1 != first.1
        || last.0.checked_add(last.1) != Some(tensor.byte_length)
    {
        return Err(ResidentExpertSourceError::Geometry);
    }
    Ok(())
}
pub(super) fn slot(role: TensorRole) -> Result<usize, BindingError> {
    let (layer, role) = match role {
        TensorRole::Layer { layer, role } if layer < 48 => (layer, role),
        _ => return Err(BindingError::Role("resident_expert_role")),
    };
    let role = match role {
        LayerRole::FfnGateExperts => 0,
        LayerRole::FfnUpExperts => 1,
        LayerRole::FfnDownExperts => 2,
        _ => return Err(BindingError::Role("resident_expert_role")),
    };
    Ok(usize::from(layer) * 3 + role)
}
// Existing resident KAR and other owners are already reflected in MemAvailable.
// This is a snapshot, never an allocation reservation or a guarantee against races.
#[cfg(target_os = "linux")]
pub(super) fn memory_available() -> Result<usize, ResidentExpertSourceError> {
    let mut text = String::new();
    File::open("/proc/meminfo")
        .map_err(|_| ResidentExpertSourceError::MemoryAdmission)?
        .take(65537)
        .read_to_string(&mut text)
        .map_err(|_| ResidentExpertSourceError::MemoryAdmission)?;
    if text.len() > 65536 {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    parse_memory_available(&text)
}
#[cfg(windows)]
pub(super) fn memory_available() -> Result<usize, ResidentExpertSourceError> {
    let (total, available) = leleka_libc_shim::physical_memory().ok_or(ResidentExpertSourceError::MemoryAdmission)?;
    parse_memory_available(&format!("MemTotal: {} kB\nMemAvailable: {} kB\n", total / 1024, available / 1024))
}
#[cfg(not(any(target_os = "linux", windows)))]
pub(super) fn memory_available() -> Result<usize, ResidentExpertSourceError> {
    Err(ResidentExpertSourceError::MemoryAdmission)
}
#[cfg(any(target_os = "linux", windows, test))]
pub(super) fn parse_memory_available(text: &str) -> Result<usize, ResidentExpertSourceError> {
    let mut available = None;
    let mut total = None;
    for line in text.lines() {
        read_meminfo_line(line, &mut available, &mut total)?;
    }
    let available = available.ok_or(ResidentExpertSourceError::MemoryAdmission)?;
    let total = total.ok_or(ResidentExpertSourceError::MemoryAdmission)?;
    if total == 0 || available > total {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    Ok(available)
}

/// One `MemAvailable:` or `MemTotal:` line (a value in kB, once) is recorded in bytes; other lines are ignored.
#[cfg(any(target_os = "linux", windows, test))]
fn read_meminfo_line(
    line: &str,
    available: &mut Option<usize>,
    total: &mut Option<usize>,
) -> Result<(), ResidentExpertSourceError> {
    let mut parts = line.split_ascii_whitespace();
    let destination = match parts.next() {
        Some("MemAvailable:") => available,
        Some("MemTotal:") => total,
        _ => return Ok(()),
    };
    if destination.is_some() {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    let value = parts
        .next()
        .ok_or(ResidentExpertSourceError::MemoryAdmission)?
        .parse::<usize>()
        .map_err(|_| ResidentExpertSourceError::MemoryAdmission)?;
    if parts.next() != Some("kB") || parts.next().is_some() {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    *destination = Some(value.checked_mul(1024).ok_or(ResidentExpertSourceError::MemoryAdmission)?);
    Ok(())
}
pub(super) fn admit(capacity: usize, available: usize) -> Result<(), ResidentExpertSourceError> {
    if capacity as u64 > SOURCE_CAP
        || (capacity as u64).checked_add(FUTURE_HEADROOM).is_none_or(|n| n > available as u64)
    {
        return Err(ResidentExpertSourceError::MemoryAdmission);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn test_resident_source_memory_admission(
    text: &str,
    capacity: usize,
) -> Result<(), ResidentExpertSourceError> {
    admit(capacity, parse_memory_available(text)?)
}
impl ResidentExpertBank {
    pub(in super::super) fn note_copy(&self, bytes: usize) {
        self.copied_spans.set(self.copied_spans.get().saturating_add(1));
        self.copied_bytes.set(self.copied_bytes.get().saturating_add(bytes as u64));
    }
    pub(super) fn report(&self) -> ResidentExpertSourceReport {
        ResidentExpertSourceReport {
            copied_spans: self.copied_spans.get(),
            copied_bytes: self.copied_bytes.get(),
            ..self.report
        }
    }
    pub(in super::super) fn tensor(
        &self,
        role: TensorRole,
        tensor: &ResolvedTensor,
    ) -> Result<&gguf::ResidentTensor, BindingError> {
        let descriptor =
            checked_descriptor(role, tensor).map_err(|_| BindingError::Geometry("resident_expert_descriptor"))?;
        let bank = self.banks.get(slot(role)?).ok_or(BindingError::Geometry("resident_expert_directory"))?;
        if bank.descriptor != descriptor || bank.tensor.len() != descriptor.bytes {
            return Err(BindingError::Geometry("resident_expert_descriptor"));
        }
        Ok(&bank.tensor)
    }
}
