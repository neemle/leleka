//! Sealed PTX asset check of the QSA selected-K/V workspace (pinned length, digest, NUL-terminated ASCII) and the
//! Context constructor of the workspace.

use super::{Context, Error, PTX, PTX_BYTES, PTX_SHA, QsaSelectedKvWorkspace, Result, qwen_ffi};

pub(crate) fn asset() -> Result<&'static [u8]> {
    let digest = PTX_SHA.ok_or(Error::UnsupportedQwenOperation)?;
    let bytes = PTX_BYTES.ok_or(Error::UnsupportedQwenOperation)?;
    if bytes.checked_add(1) != Some(PTX.len())
        || PTX.last() != Some(&0)
        || PTX[..bytes].contains(&0)
        || !PTX[..bytes].is_ascii()
        || qwen_ffi::sha256(&PTX[..bytes]) != digest
    {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(PTX)
}

impl Context<'_> {
    pub fn qsa_selected_kv_workspace(&self) -> Result<QsaSelectedKvWorkspace<'_>> {
        QsaSelectedKvWorkspace::new(self)
    }
}
