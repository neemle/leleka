//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::model_binding::qwen4exp_input::BindingIdentity;
use crate::qwen_forward::contract::Dimension;

fn token(value: u64) -> TokenId {
    TokenId::new(value, Dimension::new(248_320).unwrap()).unwrap()
}

fn position(value: u64) -> Position {
    Position::new(value, crate::qwen_forward::contract::position_dimension()).unwrap()
}

#[path = "tests/retained_gr_handoff_identity.rs"]
mod retained_gr_handoff_identity;
#[path = "tests/gdn_session_commit_advances_all.rs"]
mod gdn_session_commit_advances_all;
