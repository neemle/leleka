//! The sealed PTX helper artifact of the resident MMQ path (length and sha256 checked), the queued launch commands
//! built from it, and the Context constructors of the MMQ workspace variants (native and original formats).

use super::{Context, Error, MmqWorkspace, QueuedCommand, Result, combine, original_formats_asset};

// PTX is supplied only by ROOT's pinned GPU-hidden compiler. No placeholder artifact.
pub(crate) fn asset() -> Result<&'static [u8]> {
    let b = include_bytes!("../../mmq_resident_helpers.ptx");
    if b.last() != Some(&0) || !b[..b.len() - 1].is_ascii() || b[..b.len() - 1].contains(&0) {
        return Err(Error::InvalidDriverValue("MMQ resident artifact"));
    }
    if b.len() != 4046
        || crate::qwen_ffi::sha256(&b[..b.len() - 1])
            != [
                0x87, 0x0c, 0x6b, 0xc8, 0xa6, 0xec, 0x32, 0x0a, 0x05, 0x9c, 0x50, 0xbe, 0x9d, 0x5c, 0x96, 0x2f, 0xed,
                0xec, 0x86, 0x63, 0x4d, 0x98, 0x8f, 0xc0, 0xe6, 0xb9, 0xd7, 0xed, 0xea, 0x11, 0x8d, 0x89,
            ]
    {
        return Err(Error::InvalidDriverValue("MMQ resident artifact digest"));
    }
    Ok(b)
}
impl QueuedCommand {
    pub(super) fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::OriginalGather(f, words, args) => context.driver.api.launch_mmq_original_gather(*f, *words, args),
            Self::OriginalHelper(f, words, args) => {
                context.driver.api.launch_mmq_original_group_helper(*f, *words, args)
            }
            Self::OriginalSwiglu(f, rows, args) => context.driver.api.launch_mmq_original_swiglu(*f, *rows, args),
            Self::NativeIntegerDot(f, tokens, args) => {
                context.driver.api.launch_iq3_native_integer(*f, *tokens, false, args)
            }
            Self::NativeIntegerReduce(f, tokens, args) => {
                context.driver.api.launch_iq3_native_integer(*f, *tokens, true, args)
            }
            Self::Helper(f, words, args) => context.driver.api.launch_mmq_resident(*f, *words, args),
            _ => self.launch_projection(context),
        }
    }
    fn launch_projection(&mut self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::Quantize(f, layout, args) => context.driver.api.quantize_mmq(*f, *layout, args),
            Self::NativeQuantize(f, grid, args) => context.driver.api.launch_q8_quantize(*f, *grid, args),
            Self::Project(f, layout, grid, args) => context.driver.api.project_mmq(*f, *layout, *grid, args),
            Self::Fixup(f, grid, args) => context.driver.api.fixup_mmq(*f, *grid, args),
            Self::NativeDown(f, tokens, args) => context.driver.api.launch_grouped_projection(*f, 640, *tokens, args),
            Self::Swiglu(f, tokens, args) => context.driver.api.launch_grouped_swiglu(*f, 5, *tokens, args),
            Self::OriginalGather(..)
            | Self::OriginalHelper(..)
            | Self::OriginalSwiglu(..)
            | Self::NativeIntegerDot(..)
            | Self::NativeIntegerReduce(..)
            | Self::Helper(..) => unreachable!("QueuedCommand::launch answers this command"),
        }
    }
}
pub(super) fn commands() -> Result<Vec<QueuedCommand>> {
    let mut result = Vec::new();
    // Closed stages need at most five commands, never an unbounded launch list.
    result.try_reserve_exact(5).map_err(|_| Error::HostAllocation)?;
    Ok(result)
}
impl Context<'_> {
    pub fn mmq_workspace(&self) -> Result<MmqWorkspace<'_>> {
        MmqWorkspace::new(self, false, false)
    }
}
impl Context<'_> {
    /// Explicit experimental native-half-Q8 policy, eagerly charged before cache growth.
    pub fn native_mmq_workspace(&self) -> Result<MmqWorkspace<'_>> {
        MmqWorkspace::new(self, true, false)
    }
}
impl Context<'_> {
    /// Experimental GU18 only: exact native Q8/HALF transport, raw int32 MMA dots,
    /// original integer truncation and warp float reduction. Separately charged 12.5 MiB.
    /// Requires ROOT's sealed PTX and numerical admission; serving never selects this API.
    pub fn native_integer_iq3_mmq_workspace(&self) -> Result<MmqWorkspace<'_>> {
        MmqWorkspace::new(self, true, true)
    }
}
impl Context<'_> {
    /// Explicit Original prompt kernels alongside the unchanged optional native
    /// operators. Unsealed additional templates refuse before any allocation.
    pub fn native_integer_iq3_mmq_original_formats_workspace(&self) -> Result<MmqWorkspace<'_>> {
        original_formats_asset(5)?;
        original_formats_asset(6)?;
        let mut owner = MmqWorkspace::new(self, true, true)?;
        let result = owner.experiment.as_mut().ok_or(Error::ContextPoisoned)?.enable_original_formats();
        if let Err(error) = result {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
}
