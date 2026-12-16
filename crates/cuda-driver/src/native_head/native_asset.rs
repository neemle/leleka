//! Sealed PTX loading of the native head (pinned native, IQ and sampler images), the Kernels loader, supported kinds,
//! row sizes, geometry and admission checks, and the NativeHeadDispatch defaults with its environment switch.

use super::{
    Arg, Command, Context, DeviceBuffer, Error, IQ_ASSET_PIN, IQ_ENTRIES, Kernels, Module, NATIVE_ASSET_PIN,
    NATIVE_ENTRIES, NativeHeadDispatch, RESERVE, Result, SAMPLER_ASSET_PIN, SAMPLER_ENTRIES, combine,
};

pub(super) fn native_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("../native_head_native.ptx"), "\0").as_bytes(), NATIVE_ASSET_PIN)
}
pub(super) fn iq_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("../native_head_iq.ptx"), "\0").as_bytes(), IQ_ASSET_PIN)
}
pub(super) fn sampler_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("../native_head_sampler.ptx"), "\0").as_bytes(), SAMPLER_ASSET_PIN)
}
impl Default for NativeHeadDispatch {
    fn default() -> Self {
        Self { multi_exact: true, old_iq: false }
    }
}
impl NativeHeadDispatch {
    /// Original's read-once old IQ switch. Multi-exact remains its true default.
    pub fn from_original_environment() -> Self {
        #[cfg(unix)]
        let old_iq = crate::settings::var_os("STRATA_OLD_IQ_MMVQ").is_some_and(|v| {
            use std::os::unix::ffi::OsStrExt;
            let b = v.as_bytes();
            !b.is_empty() && b[0] != b'0'
        });
        #[cfg(not(unix))]
        let old_iq = crate::settings::var_os("STRATA_OLD_IQ_MMVQ").is_some_and(|v| {
            let b = v.to_string_lossy();
            !b.is_empty() && !b.starts_with('0')
        });
        Self { multi_exact: true, old_iq }
    }
}
pub fn native_head_supported(kind: u32) -> bool {
    matches!(kind, 2 | 6 | 7 | 8 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 42)
}
pub fn native_embed_supported(kind: u32) -> bool {
    matches!(kind, 7 | 8 | 11 | 12 | 13 | 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 30 | 42)
}
/// `(kind, elements per block, bytes per block)` of every quantisation kind the native head reads.
const ROW_FORMATS: [(u32, usize, usize); 18] = [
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
    // trellis experts: 96 code bytes and a scale a block; a matrix is all its code blocks, then all its scales, so
    // only its whole size (never a row range) follows from these numbers
    (200, 256, 98),
];
fn row_format(kind: u32) -> Option<(usize, usize)> {
    if kind == 30 {
        return Some((1, 2));
    }
    ROW_FORMATS.iter().find(|f| f.0 == kind).map(|f| (f.1, f.2))
}
pub fn native_head_row_bytes(kind: u32, n: usize) -> Result<usize> {
    let (block, bytes) = row_format(kind).ok_or(Error::UnsupportedQwenOperation)?;
    if n == 0 || !n.is_multiple_of(block) {
        return Err(Error::InvalidQwenShape);
    }
    (n / block).checked_mul(bytes).ok_or(Error::InvalidSize)
}
pub(super) fn geometry(n: usize, v: usize) -> Result<()> {
    if n == 0 || v == 0 || n > i32::MAX as usize || v > i32::MAX as usize || !n.is_multiple_of(256) {
        Err(Error::InvalidQwenShape)
    } else {
        Ok(())
    }
}
pub(super) fn admission(c: &Context<'_>, charge: usize) -> Result<()> {
    let total = charge.checked_add(RESERVE).ok_or(Error::InvalidSize)?;
    if c.allocated_bytes().checked_add(total).is_none_or(|n| n > c.budget) || c.memory_info()?.0 < total {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
pub(super) fn transport(e: &Error) -> bool {
    match e {
        Error::Driver { .. } | Error::ContextPoisoned | Error::UnexpectedContext => true,
        Error::Multiple { primary, secondary } => transport(primary) || transport(secondary),
        _ => false,
    }
}
pub(super) fn address(b: &DeviceBuffer<'_>) -> Result<u64> {
    Ok(b.handle.ok_or(Error::ContextPoisoned)?.qwen_address())
}
pub(super) fn admit(c: &Context<'_>, b: &DeviceBuffer<'_>, bytes: usize) -> Result<()> {
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if b.len() != bytes {
        return Err(Error::ShapeMismatch { expected: bytes, actual: b.len() });
    }
    b.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(bytes, 4)
}
// Original serve allocates all kVerifyMaxT*4096 history slots once, while
// each request lends only its actual contiguous T*h prefix to the sampler.
pub(super) fn admit_history_prefix(c: &Context<'_>, b: &DeviceBuffer<'_>, bytes: usize) -> Result<()> {
    if !std::ptr::eq(c, b.context) {
        return Err(Error::ContextMismatch);
    }
    if bytes == 0 || bytes > b.len() {
        return Err(Error::ShapeMismatch { expected: bytes, actual: b.len() });
    }
    b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(), 0, bytes)?.validate_projection_extent(bytes, 4)
}
pub(super) fn disjoint(a: &DeviceBuffer<'_>, b: &DeviceBuffer<'_>) -> Result<()> {
    if a.handle.ok_or(Error::ContextPoisoned)?.overlaps(a.len(), b.handle.ok_or(Error::ContextPoisoned)?, b.len()) {
        Err(Error::OutputAliasesInput)
    } else {
        Ok(())
    }
}
/// The greedy argmax entry: the Original's, or the load-hoisted chain variant (bit-identical picks) when
/// `LELEKA_CHAIN=head`.
pub(super) fn greedy_entry() -> &'static str {
    if crate::original_verify::chain::flags().head {
        crate::original_verify::chain::E_SAMPLER_GREEDY
    } else {
        "sampler_greedy_kernel"
    }
}
pub(super) fn cmd(name: &'static str, grid: [u32; 3], block: [u32; 3], args: Vec<Arg>) -> Result<Command> {
    Command::new(name, grid, block, 0, args)
}
impl Kernels {
    pub(super) fn load() -> Result<Self> {
        let n = native_asset().ok_or(Error::UnsupportedQwenOperation)?;
        let i = iq_asset().ok_or(Error::UnsupportedQwenOperation)?;
        let s = sampler_asset().ok_or(Error::UnsupportedQwenOperation)?;
        let mut owner = Self { native: None, iq: None, sampler: None, chain: None };
        let op = owner.load_modules([n, i, s]);
        if let Err(primary) = op {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    fn load_modules(&mut self, [n, i, s]: [&'static [u8]; 3]) -> Result<()> {
        self.native = Some(Module::load(n, NATIVE_ENTRIES)?);
        self.iq = Some(Module::load(i, IQ_ENTRIES)?);
        self.sampler = Some(Module::load(s, SAMPLER_ENTRIES)?);
        if crate::original_verify::chain::flags().head {
            let chain = &crate::original_verify::chain::CHAIN;
            self.chain = Some(Module::load(chain.sealed()?, chain.entries)?);
        }
        Ok(())
    }
    pub(super) fn module(&self, name: &str) -> Result<&Module> {
        let m = if name.starts_with("chain_") {
            &self.chain
        } else if name.starts_with("head_n") || name == "head_quant" {
            &self.native
        } else if name.starts_with("head_i") || name.starts_with("head_embed") {
            &self.iq
        } else {
            &self.sampler
        };
        m.as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(super) fn close(mut self) -> Result<()> {
        let c = self.chain.take().map_or(Ok(()), Module::close);
        let s = self.sampler.take().map_or(Ok(()), Module::close);
        let i = self.iq.take().map_or(Ok(()), Module::close);
        let n = self.native.take().map_or(Ok(()), Module::close);
        combine(combine(combine(s, i), n), c)
    }
}
