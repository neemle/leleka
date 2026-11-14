//! Buffers of `OriginalGdnPromptDevice::produce` (STRA-338): the admitted handles of a run and the binder that admits
//! them (owner, extent, alias and role checks) in the order of the former single function.

use super::{
    Bindings, Context, DeviceBuffer, Error, NativeBatchWorkspace, OriginalPromptSpan, PrefillPhase, Result, Role,
    STATUS_BYTES, ffi,
};
use crate::OriginalPromptRows;

/// How a span is carved out of the prompt arena: a phase span of the GDN layout or a common span, with its row width.
pub(in super::super) enum Carve {
    Phase(&'static str, usize),
    Common(OriginalPromptSpan, usize),
}

/// The phase buffers of the GDN prompt kernels.
#[derive(Clone, Copy)]
pub(in super::super) struct Phase {
    pub(in super::super) qkv: ffi::BufferHandle,
    pub(in super::super) z: ffi::BufferHandle,
    pub(in super::super) ab: ffi::BufferHandle,
    pub(in super::super) gate: ffi::BufferHandle,
    pub(in super::super) beta: ffi::BufferHandle,
    pub(in super::super) h: ffi::BufferHandle,
    pub(in super::super) y: ffi::BufferHandle,
    pub(in super::super) yh: ffi::BufferHandle,
}

/// The spans carved out of the arena.
#[derive(Clone, Copy)]
pub(in super::super) struct Carved {
    pub(in super::super) mixed: ffi::BufferHandle,
    pub(in super::super) high: ffi::BufferHandle,
    pub(in super::super) lower: Option<ffi::BufferHandle>,
    pub(in super::super) p: Phase,
    pub(in super::super) bo: ffi::BufferHandle,
}

/// Every buffer one run reads or writes, after admission.
#[derive(Clone, Copy)]
pub(in super::super) struct Handles {
    pub(in super::super) status: ffi::BufferHandle,
    pub(in super::super) scratch: ffi::BufferHandle,
    pub(in super::super) hin: ffi::BufferHandle,
    pub(in super::super) hout: ffi::BufferHandle,
    pub(in super::super) sin: ffi::BufferHandle,
    pub(in super::super) sout: ffi::BufferHandle,
    pub(in super::super) w: [ffi::BufferHandle; 5],
    pub(in super::super) a: [ffi::BufferHandle; 4],
    pub(in super::super) c: Carved,
}

/// Admits buffers of one run: each is bound to a role and may not overlap the status words or another role.
pub(in super::super) struct Binder<'a, 'ctx> {
    pub(in super::super) context: &'ctx Context<'ctx>,
    pub(in super::super) workspace: &'a NativeBatchWorkspace<'ctx>,
    pub(in super::super) status: ffi::BufferHandle,
    pub(in super::super) bindings: Bindings,
    pub(in super::super) t: usize,
}

impl Binder<'_, '_> {
    pub(in super::super) fn buffer(
        &mut self,
        role: Role,
        b: &DeviceBuffer<'_>,
        bytes: usize,
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(b.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if b.len() != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, 4)?;
        self.workspace.reject_alias(h, bytes)?;
        if h.overlaps(bytes, self.status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        self.bindings.bind(role, h, bytes)?;
        Ok(h)
    }
    pub(in super::super) fn carved(
        &mut self,
        lease: &OriginalPromptRows<'_, '_, '_>,
        role: Role,
        carve: Carve,
    ) -> Result<ffi::BufferHandle> {
        let (h, capacity, bytes) = match carve {
            Carve::Phase(name, width) => {
                let (h, n) = lease.span(PrefillPhase::Gdn, name)?;
                (h, n, self.t * width)
            }
            Carve::Common(span, width) => {
                let (h, n) = lease.common_span(span)?;
                (h, n, self.t * width)
            }
        };
        let h = h.checked_subspan(capacity, 0, bytes)?;
        h.validate_projection_extent(bytes, 2)?;
        self.workspace.reject_alias(h, bytes)?;
        if h.overlaps(bytes, self.status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        self.bindings.bind(role, h, bytes)?;
        Ok(h)
    }
}
