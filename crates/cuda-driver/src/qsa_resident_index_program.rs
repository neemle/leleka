//! Same literal index program over real resident image; no prior upload,
//! host final image, raw FP16 round, or selected-ID payload readback.
use super::*;

#[path = "qsa_resident_index_program/impl_qsapromptindexworkspace.rs"]
mod impl_qsapromptindexworkspace;
#[path = "qsa_resident_index_program/impl_qsapromptindexworkspace_2.rs"]
mod impl_qsapromptindexworkspace_2;
#[path = "qsa_resident_index_program/impl_qsapromptindexworkspace_3.rs"]
mod impl_qsapromptindexworkspace_3;
pub(super) use impl_qsapromptindexworkspace_2::ReplayKeySpans;
#[allow(unused_imports)]
use impl_qsapromptindexworkspace_2::launch_label;
#[allow(unused_imports)]
use impl_qsapromptindexworkspace_3::{ArenaCall, ArenaIo, ArenaPlan, LateLaunch, LateQueue};
