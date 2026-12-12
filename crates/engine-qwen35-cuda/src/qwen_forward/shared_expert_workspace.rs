//! Explicit target shared-tail owner. No weights or output certificates are fabricated.
use super::contract::{Error, Result, TokenLayer};
use super::qsa_index::driver_error;
use crate::model_binding::weight_binding::{BindingIdentity, ModelBinding, MoeWeightDescriptor};
use leleka_cuda_driver::Dims;
use leleka_cuda_driver::{
    Context, DeviceBuffer, SharedDownKind, SharedExpertWeights, SharedExpertWorkspace, SharedGuKind, SharedTailRefusal,
};
use std::rc::Rc;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) const ALLOCATED_BYTES: usize = 42_092;

/// What a shared-tail compose is authenticated against: the cache's binding, MMQ owner token and device context.
#[derive(Clone, Copy)]
pub(super) struct WorkspaceOwner<'a, 'c> {
    pub(super) binding: &'a ModelBinding,
    pub(super) owner: &'a Rc<()>,
    pub(super) context: &'a Context<'c>,
}

/// The row a shared tail belongs to and the four descriptors of its shared weights.
#[derive(Clone, Copy)]
pub(super) struct SharedTailKeys<'a> {
    pub(super) identity: TokenLayer,
    pub(super) keys: &'a [MoeWeightDescriptor; 4],
}

/// The activation, the packed routed output and the ten router weights the shared tail combines.
#[derive(Clone, Copy)]
pub(super) struct SharedTailInputs<'a, 'b> {
    pub(super) activation: &'a DeviceBuffer<'b>,
    pub(super) packed: &'a DeviceBuffer<'b>,
    pub(super) route: &'a [f32; 10],
}

pub(super) struct TargetSharedWorkspace<'ctx> {
    binding: BindingIdentity,
    owner: Rc<()>,
    context: &'ctx Context<'ctx>,
    workspace: SharedExpertWorkspace<'ctx>,
}
/// Packed bytes of one row of `columns` values of a GGUF kind a shared expert may use, if it may use it.
fn packed_row_bytes(raw_kind: u32, columns: usize) -> Option<usize> {
    let (elements, bytes) = match raw_kind {
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        20 => (32, 18),
        23 => (256, 136),
        _ => return None,
    };
    columns.is_multiple_of(elements).then_some(columns / elements * bytes)
}
/// A shared gate or up matrix of the model: a kind the shared experts read, `n` columns, `shared_ff` rows.
fn gate_up_off(key: MoeWeightDescriptor, dims: Dims) -> bool {
    let kind_ok = matches!(key.raw_kind, 8 | 12 | 13 | 14 | 23);
    key.expert.is_some()
        || !kind_ok
        || !matches!(key.role, 0 | 1)
        || key.rows != dims.shared_ff
        || key.columns != dims.n
        || packed_row_bytes(key.raw_kind, key.columns).and_then(|row| row.checked_mul(key.rows)) != Some(key.bytes)
}
/// A shared down matrix of the model: a kind the shared experts read, `shared_ff` columns, `n` rows.
fn down_off(key: MoeWeightDescriptor, dims: Dims) -> bool {
    let kind_ok = matches!(key.raw_kind, 8 | 20);
    key.expert.is_some()
        || !kind_ok
        || key.role != 2
        || key.rows != dims.n
        || key.columns != dims.shared_ff
        || packed_row_bytes(key.raw_kind, key.columns).and_then(|row| row.checked_mul(key.rows)) != Some(key.bytes)
}
fn gu_kind(key: MoeWeightDescriptor) -> Result<SharedGuKind> {
    let (kind, bytes) = match key.raw_kind {
        12 => (SharedGuKind::Q4K, 921_600),
        13 => (SharedGuKind::Q5K, 1_126_400),
        14 => (SharedGuKind::Q6K, 1_344_000),
        23 => (SharedGuKind::Iq4Xs, 870_400),
        _ => return Err(Error::InvalidDimension),
    };
    if key.expert.is_some()
        || !matches!(key.role, 0 | 1)
        || key.rows != 640
        || key.columns != 2560
        || key.bytes != bytes
    {
        return Err(Error::InvalidDimension);
    }
    Ok(kind)
}
fn down_kind(key: MoeWeightDescriptor) -> Result<SharedDownKind> {
    let (kind, bytes) = match key.raw_kind {
        8 => (SharedDownKind::Q8_0, 1_740_800),
        20 => (SharedDownKind::Iq4Nl, 921_600),
        _ => return Err(Error::InvalidDimension),
    };
    if key.expert.is_some() || key.role != 2 || key.rows != 2560 || key.columns != 640 || key.bytes != bytes {
        return Err(Error::InvalidDimension);
    }
    Ok(kind)
}
/// The scalar gate is not the `n`-wide BF16 vector of role 3 (an F32 source is delivered as the BF16 it equals).
fn scalar_off(scalar: MoeWeightDescriptor, dims: Dims) -> bool {
    scalar.expert.is_some()
        || scalar.role != 3
        || scalar.raw_kind != 30
        || scalar.rows != 1
        || scalar.columns != dims.n
        || scalar.bytes != dims.n * 2
}
/// The four shared descriptors (gate, up, down, scalar) are the model's shared expert of one layer.
pub(super) fn validate_descriptors(keys: &[MoeWeightDescriptor; 4], dims: Dims) -> Result<()> {
    if gate_up_off(keys[0], dims) || gate_up_off(keys[1], dims) || down_off(keys[2], dims) {
        return Err(Error::InvalidDimension);
    }
    if keys[0].role != 0
        || keys[1].role != 1
        || keys.iter().any(|key| key.layer != keys[0].layer)
        || scalar_off(keys[3], dims)
    {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}
/// The shared-expert weight buffers with the kinds their descriptors name.
fn shared_weights<'a, 'ctx>(
    keys: &[MoeWeightDescriptor; 4],
    buffers: [&'a DeviceBuffer<'ctx>; 4],
) -> Result<SharedExpertWeights<'a, 'ctx>> {
    Ok(SharedExpertWeights {
        gate: buffers[0],
        up: buffers[1],
        down: buffers[2],
        scalar: buffers[3],
        gu_kind: [gu_kind(keys[0])?, gu_kind(keys[1])?],
        down_kind: down_kind(keys[2])?,
    })
}
impl<'ctx> TargetSharedWorkspace<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn new(binding: BindingIdentity, owner: Rc<()>, context: &'ctx Context<'ctx>) -> Result<Self> {
        let workspace = context.shared_expert_workspace().map_err(driver_error)?;
        if workspace.allocated_bytes() != ALLOCATED_BYTES {
            let _ = workspace.close();
            return Err(Error::IdentityMismatch);
        }
        Ok(Self { binding, owner, context, workspace })
    }
    /// The workspace belongs to this binding, owner and context, and the descriptors name `identity`'s layer with
    /// buffers of exactly their sizes.
    fn check_compose(
        &self,
        binding: &ModelBinding,
        (owner, context): (&Rc<()>, &Context<'_>),
        identity: TokenLayer,
        (keys, buffers): (&[MoeWeightDescriptor; 4], &[&DeviceBuffer<'ctx>; 4]),
    ) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !Rc::ptr_eq(&self.owner, owner)
            || !std::ptr::eq(self.context, context)
            || context.is_poisoned()
            || keys.iter().any(|key| key.layer != identity.layer().get())
        {
            return Err(Error::IdentityMismatch);
        }
        validate_descriptors(keys, binding.dims())?;
        for (buffer, key) in buffers.iter().zip(keys) {
            if buffer.len() != key.bytes {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(super) fn compose(
        &mut self,
        authenticated: WorkspaceOwner<'_, '_>,
        keyed: SharedTailKeys<'_>,
        buffers: [&DeviceBuffer<'ctx>; 4],
        inputs: SharedTailInputs<'_, '_>,
    ) -> Result<Box<[f32]>> {
        let WorkspaceOwner { binding, owner, context } = authenticated;
        let SharedTailKeys { identity, keys } = keyed;
        let SharedTailInputs { activation, packed, route } = inputs;
        self.check_compose(binding, (owner, context), identity, (keys, &buffers))?;
        let weights = shared_weights(keys, buffers)?;
        let completion = self.workspace.compose(activation, weights, packed, route).map_err(driver_error)?;
        // All driver numeric refusals retain the original runtime NonFinite class.
        completion.into_final_values().map_err(|refusal| match refusal {
            SharedTailRefusal::InvalidQ8Activation
            | SharedTailRefusal::NonFinite
            | SharedTailRefusal::InvalidScalar => Error::NonFinite,
        })
    }
    pub(super) fn close(self) -> Result<()> {
        self.workspace.close().map_err(driver_error)
    }
}
