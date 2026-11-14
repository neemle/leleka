//! Unit tests of this module (split out of its file; the test ids are unchanged).

use super::{
    Error, GdnOwner, GdnPending, GdnPrior, InputReady, LayerId, PleOwner, PlePending, PlePrior, Position, QsaIndexPrior,
    QsaOwner, QwenSession, Rc, Stage, TokenId, TokenLayer,
};
use crate::model_binding::qwen4exp_input::BindingIdentity;
use crate::qwen_forward::contract::Dimension;

fn token(value: u64) -> TokenId {
    TokenId::new(value, Dimension::new(248_320).unwrap()).unwrap()
}

fn position(value: u64) -> Position {
    Position::new(value, crate::qwen_forward::contract::position_dimension()).unwrap()
}

mod gdn_session_commit_advances_all;
mod retained_gr_handoff_identity;
