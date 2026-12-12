//! What this binary can serve and how a model is recognised.
//!
//! A kernel set is compiled in: a built-in id, the model shape its kernels are compiled for and the GPU generations
//! they exist for. A model profile is an external file: it names a kernel set by id, repeats the shape (checked key by
//! key against the kernel set), pins the files of one model with the form of their data and says on which measured
//! host it applies. A profile is untrusted input: unknown keys are refused, values are bounded, and it cannot supply
//! kernels, paths or environment.

pub mod catalog;
pub mod decode;
pub mod dims;
pub mod draft_pack;
pub mod geometry;
pub mod kernel_set;
pub mod placement;
pub mod profile;
pub mod while_working;
mod yaml;

pub use catalog::{Catalog, MeasuredHost};
pub use decode::DecodeSwitches;
pub use dims::Dims;
pub use draft_pack::{DRAFT_DENSE_TENSORS, DraftKind, DraftShape, DraftTensor};
pub use geometry::{Geometry, ShapeMismatch};
pub use kernel_set::{
    FLASH_NEXT, GpuGeneration, KERNEL_SETS, KernelSet, KernelSetRefusal, MAX_EXPERTS, MAX_LAYERS, MAX_SELECTED,
    QWEN4_35B, SpecialisedKernel,
};
pub use placement::{
    Allocation, Budget, ContextTooLarge, ExpertResidency, KvQuant, KvSpec, KvWindowInputs, Placement, Residency,
    allocate, decide, placement_order,
};
pub use profile::{
    ExpertForm, HostSelector, ModelFiles, ModelProfile, NgramHash, NgramTableForm, ProfileError, Shard, TensorLayout,
};
pub use while_working::WhileWorking;
