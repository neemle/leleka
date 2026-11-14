//! Actual primary QSA geometry/RoPE borrow for Original MTP. No session or
//! numerical completion is inferred from geometry; Root authenticates its actor.
use super::{
    BufferHandle, Cell, Context, DeviceBuffer, Error, F, FA, FM, LaunchShape, MTP_ORIGINAL_MAX_CELLS,
    MTP_ORIGINAL_WINDOW, OriginalCapture, OriginalGraphResources, Rc, Result, checked, combine,
};
#[derive(Clone, Copy, Debug)]
pub struct OriginalMtpSessionPlan {
    max_cells: usize,
    experts_per_token: usize,
    max_t: usize,
    window: usize,
    ring_cells: usize,
    attention_capacity: usize,
    page_count: usize,
    ring_slots: usize,
    resident_slots: usize,
    shared_rope_bytes: usize,
    canonical_host_bytes: usize,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OriginalMtpRopeForm {
    NativeAnalytic,
    NativeTable,
    LegacyTable,
}
struct SessionOwned<'ctx> {
    context: &'ctx Context<'ctx>,
    plan: OriginalMtpSessionPlan,
    primary: usize,
    form: OriginalMtpRopeForm,
    constants: [f32; 6],
    tables: Rc<DeviceBuffer<'ctx>>,
    table_offsets: [usize; 2],
    mrope: Option<Rc<DeviceBuffer<'ctx>>>,
    module: Option<FM>,
    failed: Cell<bool>,
}
/// Actual primary table and optional positional owners; geometry is a config,
/// never a replacement for Root's real SessionState/binding/epoch authority.
#[derive(Clone)]
pub struct OriginalMtpSessionResources<'ctx> {
    inner: Rc<SessionOwned<'ctx>>,
}
const SESSION_NATIVE_ASSET_PIN: Option<(usize, [u8; 32])> = Some((
    10519,
    [
        133, 183, 239, 124, 165, 148, 61, 189, 113, 7, 16, 107, 48, 41, 213, 2, 123, 70, 68, 20, 141, 112, 5, 164, 125,
        239, 127, 169, 1, 163, 215, 10,
    ],
));
const SESSION_LEGACY_ASSET_PIN: Option<(usize, [u8; 32])> = Some((
    12203,
    [
        155, 186, 59, 53, 133, 12, 227, 134, 158, 50, 197, 108, 157, 230, 106, 6, 82, 105, 17, 136, 244, 199, 255, 29,
        196, 177, 238, 155, 47, 157, 13, 159,
    ],
));
const SESSION_NATIVE_ENTRIES: &[&std::ffi::CStr] = &[c"mtp_session_analytic", c"mtp_session_table"];
const SESSION_LEGACY_ENTRIES: &[&std::ffi::CStr] = &[c"mtp_session_legacy"];
/// Only an actual retained owning plan may enqueue; returns no completion bit.
pub(crate) struct OriginalMtpSessionRopePlan<'ctx> {
    session: Rc<SessionOwned<'ctx>>,
    data: Rc<DeviceBuffer<'ctx>>,
    positions: Rc<DeviceBuffer<'ctx>>,
    args: FA,
    heads: usize,
}

#[path = "mtp_original_session/original_mtp_session_plan.rs"]
mod original_mtp_session_plan;
#[path = "mtp_original_session/original_mtp_session_resources.rs"]
mod original_mtp_session_resources;
#[allow(unused_imports)]
use original_mtp_session_resources::session_legacy_asset;
#[allow(unused_imports)]
use original_mtp_session_resources::session_native_asset;
#[path = "mtp_original_session/session_owned_drop.rs"]
mod session_owned_drop;
#[allow(unused_imports)]
pub(crate) use session_owned_drop::session_assets_sealed;
