//! Plain records shared by the projection code: Q5_K, Q6_K and matvec shapes (byte sizes and launch grids), the
//! CurrentGuard push/pop context guard and DeviceBuffer, the exact byte allocation borrowed from a Context.

use super::{Context, PhantomData, Rc, ffi};

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Q5KShape {
    pub(super) weight_bytes: usize,
    pub(super) activation_bytes: usize,
    pub(super) output_bytes: usize,
    pub(super) scratch_bytes: usize,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) quant_grid: u32,
    pub(super) projection_grid: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Q6KShape {
    pub(super) weight_bytes: usize,
    pub(super) activation_bytes: usize,
    pub(super) output_bytes: usize,
    pub(super) scratch_bytes: usize,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) quant_grid: u32,
    pub(super) projection_grid: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct MatvecShape {
    pub(super) matrix_bytes: usize,
    pub(super) vector_bytes: usize,
    pub(super) output_bytes: usize,
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) grid: u32,
}

/// Push/pop balance with fallible explicit finish and nonpanicking fallback.
pub(super) struct CurrentGuard<'context, 'driver> {
    pub(super) context: &'context Context<'driver>,
    pub(super) active: bool,
}

/// An exact nonempty byte allocation borrowing its owning context.
pub struct DeviceBuffer<'context> {
    pub(super) context: &'context Context<'context>,
    pub(super) handle: Option<ffi::BufferHandle>,
    pub(super) bytes: usize,
    pub(super) _thread: PhantomData<Rc<()>>,
    /// A non-owning alias of memory somebody else owns (a sub-range of a slab, mapped host memory): dropping or
    /// releasing it frees nothing and is never charged to the context. Its owner must outlive every use.
    pub(super) borrowed: bool,
}
