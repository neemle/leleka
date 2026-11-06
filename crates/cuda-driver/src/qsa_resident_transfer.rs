//! Closed unified CUDA copy ABI for actual private resident checkpoint/stage owners.
//! No public address/range API. All source owners remain borrowed until drain.
use crate::{Context, Error, NativeBatchWorkspace, Result, combine};
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "qsa_resident_transfer/enabled.rs"]
mod enabled;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
mod enabled {
    use super::*;
    pub(crate) struct Transfer;
    impl Transfer {
        pub(crate) fn new() -> Result<Self> {
            Err(Error::LibraryUnavailable)
        }
        pub(crate) fn copy<'ctx>(
            &self,
            _: &'ctx Context<'ctx>,
            _: &mut NativeBatchWorkspace<'ctx>,
            _: &[(u64, u64, usize)],
        ) -> Result<()> {
            Err(Error::LibraryUnavailable)
        }
        pub(crate) fn copy_fenced<'ctx>(
            &self,
            _: &'ctx Context<'ctx>,
            _: &mut NativeBatchWorkspace<'ctx>,
            _: &[(u64, u64, usize)],
        ) -> Result<()> {
            Err(Error::LibraryUnavailable)
        }
        pub(crate) fn can_overlap(&self) -> bool {
            false
        }
        pub(crate) fn is_pending(&self) -> bool {
            false
        }
        pub(crate) fn begin<'ctx>(
            &self,
            _: &'ctx Context<'ctx>,
            _: &mut NativeBatchWorkspace<'ctx>,
            _: &[(u64, u64, usize)],
        ) -> Result<()> {
            Err(Error::LibraryUnavailable)
        }
        pub(crate) fn wait_pending<'ctx>(
            &self,
            _: &'ctx Context<'ctx>,
            _: &mut NativeBatchWorkspace<'ctx>,
        ) -> Result<()> {
            Ok(())
        }
        pub(crate) fn cancel<'ctx>(&self, _: &'ctx Context<'ctx>) -> Result<()> {
            Ok(())
        }
    }
}
pub(crate) use enabled::Transfer;
