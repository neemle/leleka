//! Moved out of the parent module by STRA-338: impl ContextHandle, impl BufferHandle, fn projection_ptx, fn validate_projection_ptx, fn projection_available, fn projection_entry ....

#[allow(unused_imports)]
use super::*;

#[cfg(all(
    test,
    not(all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    ))
))]
impl ContextHandle {
    pub(in super::super) fn synthetic(address: usize) -> Self {
        Self(address)
    }
}

impl BufferHandle {
    /// Only the closed registered-bank owner supplies this actual CUDA alias.
    /// It is a nonowning handle; the caller retains that bank through the drain.
    pub(crate) fn registered_bank_alias(address: u64, bytes: usize) -> Result<Self> {
        let handle = Self(address);
        handle.validate_projection_extent(bytes, 16)?;
        Ok(handle)
    }
    pub(crate) fn checked_subspan(
        self,
        allocation: usize,
        offset: usize,
        bytes: usize,
    ) -> Result<Self> {
        self.validate_extent(allocation)?;
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > allocation) {
            return Err(Error::InvalidSize);
        }
        let address = self
            .0
            .checked_add(u64::try_from(offset).map_err(|_| Error::InvalidSize)?)
            .ok_or(Error::InvalidSize)?;
        let result = Self(address);
        result.validate_extent(bytes)?;
        Ok(result)
    }
    pub(in super::super) fn qwen_address(self) -> u64 {
        self.0
    }
    pub(crate) fn validate_extent(self, bytes: usize) -> Result<()> {
        let bytes = u64::try_from(bytes).map_err(|_| Error::InvalidMatvecShape)?;
        if self.0 == 0 || bytes == 0 || self.0.checked_add(bytes).is_none() {
            return Err(Error::InvalidMatvecShape);
        }
        Ok(())
    }
    pub(crate) fn validate_projection_extent(self, bytes: usize, alignment: u64) -> Result<()> {
        let bytes = u64::try_from(bytes).map_err(|_| Error::InvalidProjectionShape)?;
        if self.0 == 0
            || bytes == 0
            || !self.0.is_multiple_of(alignment)
            || self.0.checked_add(bytes).is_none()
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    // Admission validates both extents before this half-open range comparison.
    pub(crate) fn overlaps(self, bytes: usize, other: Self, other_bytes: usize) -> bool {
        self.0 < other.0.saturating_add(other_bytes as u64)
            && other.0 < self.0.saturating_add(bytes as u64)
    }
    // A pointer `offset` bytes into an allocation the facade already admitted whole (experimental attention
    // scratch: three partial buffers share one allocation). Overflow refuses.
    pub(in super::super) fn experimental_offset(self, offset: u64) -> Result<Self> {
        Ok(Self(
            self.0
                .checked_add(offset)
                .ok_or(Error::InvalidProjectionShape)?,
        ))
    }
    pub(in super::super) fn moe_group_column(self, total: usize, index: usize) -> Result<Self> {
        if !(1..=64).contains(&total) || index >= total {
            return Err(Error::InvalidProjectionShape);
        }
        self.validate_projection_extent(total * 2560, 4)?;
        let offset = u64::try_from(index * 2560).map_err(|_| Error::InvalidProjectionShape)?;
        Ok(Self(
            self.0
                .checked_add(offset)
                .ok_or(Error::InvalidProjectionShape)?,
        ))
    }
    pub(in super::super) fn moe_group_down_column(self, total: usize, index: usize) -> Result<Self> {
        if !(1..=64).contains(&total) || index >= total {
            return Err(Error::InvalidProjectionShape);
        }
        self.validate_projection_extent(total * 10240, 4)?;
        Ok(Self(
            self.0
                .checked_add((index * 10240) as u64)
                .ok_or(Error::InvalidProjectionShape)?,
        ))
    }
    // The only admitted interior address is one of ten fixed MoE Down slots.
    pub(crate) fn moe_down_slot(self, slot: u32) -> Result<Self> {
        if slot >= 10 {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_projection_extent(102_400, 4)?;
        let offset = u64::from(slot)
            .checked_mul(10_240)
            .ok_or(Error::InvalidQwenShape)?;
        let address = self.0.checked_add(offset).ok_or(Error::InvalidQwenShape)?;
        let end = address.checked_add(10_240).ok_or(Error::InvalidQwenShape)?;
        if end > self.0.checked_add(102_400).ok_or(Error::InvalidQwenShape)? {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self(address))
    }
    #[cfg(test)]
    pub(crate) fn synthetic(address: u64) -> Self {
        Self(address)
    }
}

// Only genuine frozen producer artifacts may populate this closed map. No
// placeholder PTX or success stand-in is embedded for an unavailable format.
pub(super) fn projection_ptx(kind: ProjectionKind) -> Option<&'static [u8]> {
    match kind {
        // Root-delivered STRA-146 frozen artifact341abbd0; independent
        // installed-Driver proof precedes this bounded public composition.
        ProjectionKind::Dense(DenseFormat::Q8_0) => {
            Some(concat!(include_str!("../q8_0_q8_1.ptx"), "\0").as_bytes())
        }
        // Source-qualified STRA-154 Q4_K dense artifact; its independent
        // qualification receipt is 017f1d90. Keep the original dense entry.
        ProjectionKind::Dense(DenseFormat::Q4_K) => {
            Some(concat!(include_str!("../q4_k_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-148 frozen routed artifact f9c10814; its
        // standalone installed-Driver proof is distinct from composition.
        ProjectionKind::Routed(RoutedFormat::IQ3_XXS) => {
            Some(concat!(include_str!("../iq3_xxs_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-149 frozen routed artifact
        // 94f798c00813c2fb860b4bf77be9225767d408955e3421330ac34a4ebd43978f.
        ProjectionKind::Routed(RoutedFormat::IQ3_S) => {
            Some(concat!(include_str!("../iq3_s_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-150 frozen routed artifact a31e653d.
        ProjectionKind::Routed(RoutedFormat::IQ2_S) => {
            Some(concat!(include_str!("../iq2_s_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-151 frozen paired IQ4_NL artifact 189b02ce.
        // One module contains the separately named dense and routed entries.
        ProjectionKind::Dense(DenseFormat::IQ4_NL)
        | ProjectionKind::Routed(RoutedFormat::IQ4_NL) => {
            Some(concat!(include_str!("../iq4_nl_q8_1.ptx"), "\0").as_bytes())
        }
        // Root-delivered STRA-152 frozen paired IQ4_XS artifact 2c853bad.
        // Its dense and routed entries share one isolated cache module.
        ProjectionKind::Dense(DenseFormat::IQ4_XS)
        | ProjectionKind::Routed(RoutedFormat::IQ4_XS) => {
            Some(concat!(include_str!("../iq4_xs_q8_1.ptx"), "\0").as_bytes())
        }
        // STRA-153 qualified the routed Q2_0 artifact independently (exact
        // producer source SHA-256: 8e81dbbaa76d8516476339c168f1d9c172341a78ccecda08714a13a5687e3b6e).
        // This fixed arm only composes that frozen asset; public GPU parity is
        // still a separate STRA-154 acceptance gate.
        ProjectionKind::Routed(RoutedFormat::Q2_0) => {
            Some(concat!(include_str!("../q2_0_q8_1.ptx"), "\0").as_bytes())
        }
    }
}
#[cfg(any(
    test,
    all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )
))]
pub(super) fn validate_projection_ptx(bytes: &[u8]) -> Result<()> {
    // Installed Driver JIT rejects non-ASCII comment bytes even when ptxas
    // accepts them. This guard covers only the new closed asset family.
    if !bytes.is_ascii() {
        return Err(Error::InvalidDriverValue("fixed PTX encoding"));
    }
    Ok(())
}
pub(crate) fn projection_available(kind: ProjectionKind) -> bool {
    projection_ptx(kind).is_some()
}
pub(super) fn projection_entry(kind: ProjectionKind) -> &'static std::ffi::CStr {
    match kind {
        ProjectionKind::Dense(DenseFormat::Q8_0) => c"leleka_q8_0_q8_1_dense",
        ProjectionKind::Dense(DenseFormat::Q4_K) => c"leleka_q4_k_q8_1_dense",
        ProjectionKind::Routed(RoutedFormat::IQ3_XXS) => c"leleka_iq3_xxs_q8_1_routed",
        ProjectionKind::Routed(RoutedFormat::IQ3_S) => c"leleka_iq3_s_q8_1_routed",
        ProjectionKind::Routed(RoutedFormat::IQ2_S) => c"leleka_iq2_s_q8_1_routed",
        ProjectionKind::Dense(DenseFormat::IQ4_NL) => c"leleka_iq4_nl_q8_1_dense",
        ProjectionKind::Routed(RoutedFormat::IQ4_NL) => c"leleka_iq4_nl_q8_1_routed",
        ProjectionKind::Dense(DenseFormat::IQ4_XS) => c"leleka_iq4_xs_q8_1_dense",
        ProjectionKind::Routed(RoutedFormat::IQ4_XS) => c"leleka_iq4_xs_q8_1_routed",
        ProjectionKind::Routed(RoutedFormat::Q2_0) => c"leleka_q2_0_q8_1_routed",
    }
}
#[cfg(any(
    test,
    all(
        feature = "cuda-driver",
        any(target_os = "linux", target_os = "windows"),
        target_pointer_width = "64"
    )
))]
impl ModuleHandle {
    pub(in super::super) fn qwen_success(address: usize) -> Result<Self> {
        if address == 0 {
            Err(Error::InvalidDriverValue("cuModuleLoadData"))
        } else {
            Ok(Self(address))
        }
    }
}
#[cfg(test)]
impl ModuleHandle {
    pub(in super::super) fn synthetic(address: usize) -> Self {
        Self(address)
    }
}
