//! Shared builders of the MoE prompt device: zeroed host buffers, kernel and GEMM command constructors, span
//! lookups for phase and common prompt-row roles, the dequant kernel index per GDN format, and the Context entry point.

use super::{
    A, BufferHandle, Command, Context, Error, GdnNativeFormat, GemmOperands, GemmSize, KernelArguments,
    OriginalMoePromptDevice, OriginalPromptRows, PrefillPhase, Result, S,
};

pub(super) fn blank(n: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    v.resize(n, 0);
    Ok(v)
}
pub(super) fn kernel(
    commands: &mut Vec<Command>,
    dequant: bool,
    index: usize,
    elements: usize,
    args: Vec<A>,
) -> Result<()> {
    commands.try_reserve(1).map_err(|_| Error::HostAllocation)?;
    commands.push(Command::Kernel {
        dequant,
        index,
        grid: u32::try_from(elements.div_ceil(256).max(1)).map_err(|_| Error::InvalidQwenShape)?,
        args: KernelArguments::new(args),
    });
    Ok(())
}
pub(super) fn gemm(
    commands: &mut Vec<Command>,
    bf16: bool,
    operands: GemmOperands,
    size: GemmSize,
    beta: f32,
) -> Result<()> {
    let GemmOperands { x: input, w: weight, y: output } = operands;
    let GemmSize { tokens: t, outputs: n, depth: k } = size;
    commands.try_reserve(1).map_err(|_| Error::HostAllocation)?;
    commands.push(Command::Gemm {
        bf16,
        input,
        weight,
        output,
        t: i32::try_from(t).map_err(|_| Error::InvalidQwenShape)?,
        n: i32::try_from(n).map_err(|_| Error::InvalidQwenShape)?,
        k: i32::try_from(k).map_err(|_| Error::InvalidQwenShape)?,
        beta,
    });
    Ok(())
}
pub(super) fn phase(rows: &OriginalPromptRows<'_, '_, '_>, name: &str, width: usize) -> Result<BufferHandle> {
    let (h, n) = rows.span(PrefillPhase::Moe, name)?;
    h.checked_subspan(n, 0, rows.rows().checked_mul(width).ok_or(Error::InvalidSize)?)
}
pub(super) fn common(rows: &OriginalPromptRows<'_, '_, '_>, role: S, width: usize) -> Result<BufferHandle> {
    let (h, n) = rows.common_span(role)?;
    h.checked_subspan(n, 0, rows.rows().checked_mul(width).ok_or(Error::InvalidSize)?)
}
pub(super) fn dequant_index(format: GdnNativeFormat) -> usize {
    match format {
        GdnNativeFormat::Q8_0 => 0,
        GdnNativeFormat::Q4K => 1,
        GdnNativeFormat::Q5K => 2,
        GdnNativeFormat::Q6K => 3,
        GdnNativeFormat::Iq4Nl => 4,
        GdnNativeFormat::Iq4Xs => 5,
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_moe_prompt_device(&'ctx self, capacity: usize) -> Result<OriginalMoePromptDevice<'ctx>> {
        OriginalMoePromptDevice::new(self, capacity)
    }
}
