//! One latest device recurrence per layer; immutable host state remains canonical.
use super::{
    BindingIdentity, Context, DeviceBuffer, Error, GdnPending, GdnPrior, GdnStateKey, MirrorAuthority, ReadoutClaim,
    RecurrenceOperands, Result, STATE_ELEMENTS, TokenLayer, VALUES, allocate, download, driver_error, preflight_budget,
    validate_values,
};
use std::{cell::Cell, rc::Rc};
// In-place fused T1 candidate (STRA-169): needs the private resident buffer, key and candidate constructor.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_state_mirror_fused.rs"]
mod fused;

pub(super) const MIRROR_BYTES: usize = STATE_ELEMENTS * 4;
pub(in crate::qwen_forward) const ALL_MIRROR_BYTES: usize = 36 * MIRROR_BYTES;

pub(in crate::qwen_forward) struct GdnStateMirror<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    layer: u32,
    buffer: Option<DeviceBuffer<'ctx>>,
    key: Option<GdnStateKey>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    pub(super) hits: usize,
    #[cfg(test)]
    pub(super) misses: usize,
}

/// Only compute can construct this candidate. Its source stays alive until
/// pending validation, but published mirrors retain only a weak state key.
pub(super) struct MirrorNext<'ctx> {
    context: &'ctx Context<'ctx>,
    source: GdnPrior,
    buffer: DeviceBuffer<'ctx>,
    values: Box<[f32]>,
}

/// The device buffers one mirror step owns until it settles: transient uploads, the candidate state and the readout.
pub(super) struct StepBuffers<'ctx> {
    temporary: Vec<DeviceBuffer<'ctx>>,
    next: Option<DeviceBuffer<'ctx>>,
    output: Option<DeviceBuffer<'ctx>>,
}
impl StepBuffers<'_> {
    /// Empty buffers with room for `temporary_count` transient uploads, reserved up front.
    fn with_capacity(temporary_count: usize) -> Result<Self> {
        let mut temporary = Vec::new();
        temporary.try_reserve_exact(temporary_count).map_err(|_| Error::InputAllocation)?;
        Ok(Self { temporary, next: None, output: None })
    }
}

/// What a published candidate becomes: the token layer it was computed for and the state and history values the
/// pending state is minted from.
struct PendingContents {
    identity: TokenLayer,
    values: Box<[f32]>,
    history: Box<[f32]>,
}

/// Only the recurrence producer can pair this buffer with its finite readback.
pub(super) struct MirrorReadout<'ctx> {
    context: &'ctx Context<'ctx>,
    source: GdnPrior,
    identity: Option<TokenLayer>,
    scope: Option<Rc<()>>,
    buffer: Option<DeviceBuffer<'ctx>>,
    values: Option<Box<[f32]>>,
    failed: Rc<Cell<bool>>,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_state_mirror_gpu.rs"]
mod gpu_tests;

#[path = "gdn_state_mirror/impl_gdnstatemirror.rs"]
mod impl_gdnstatemirror;
#[path = "gdn_state_mirror/impl_mirrorreadout.rs"]
mod impl_mirrorreadout;
#[path = "gdn_state_mirror/upload_checked_fn.rs"]
mod upload_checked_fn;
#[allow(unused_imports)]
use upload_checked_fn::upload_checked;
