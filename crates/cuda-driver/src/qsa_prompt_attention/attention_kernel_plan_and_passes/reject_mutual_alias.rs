//! Admission checks of QSA prompt attention: no two input buffers may overlap, and the output bank plus status word
//! and a 128 MiB reserve must fit the context budget and the free device memory.

use super::{Context, DeviceBuffer, Error, Result};

/// No two of the inputs overlap.
pub(super) fn reject_mutual_alias(inputs: [&DeviceBuffer<'_>; 3]) -> Result<()> {
    for a in inputs {
        for b in inputs {
            if !std::ptr::eq(a, b)
                && a.handle.ok_or(Error::ContextPoisoned)?.overlaps(
                    a.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                )
            {
                return Err(Error::OutputAliasesInput);
            }
        }
    }
    Ok(())
}

/// The output bank, the status word and the 128 MiB reserve must fit the budget and the free device memory.
pub(in super::super) fn admit_budget(c: &Context<'_>, output_bytes: usize) -> Result<()> {
    let n = output_bytes.checked_add(4 + 128 * 1024 * 1024).ok_or(Error::BudgetExceeded)?;
    if c.allocated_bytes().checked_add(n).is_none_or(|x| x > c.budget) || c.memory_info()?.0 < n {
        return Err(Error::BudgetExceeded);
    }
    Ok(())
}
