//! STRA-169 owner-thread session interfaces only; no pending/committed state,
//! commit, reset or state publication is implemented by this bootstrap.
#![allow(dead_code)]

use super::contract::{Error, Position, Result, Stage, TokenId};
use std::rc::Rc;

pub(super) struct GdnPrior {
    private: (),
}
pub(super) struct QsaIndexPrior {
    private: (),
}
pub(super) struct QsaAttentionPrior {
    private: (),
}

pub(super) struct QwenStepTxn {
    token: TokenId,
    position: Position,
    owner: Rc<()>,
}

impl QwenStepTxn {
    pub(super) fn token(&self) -> TokenId {
        self.token
    }
    pub(super) fn position(&self) -> Position {
        self.position
    }
}

pub(crate) struct QwenSession {
    owner: Rc<()>,
}

impl QwenSession {
    pub(crate) fn new() -> Result<Self> {
        Err(Error::Unsupported(Stage::Session))
    }

    pub(super) fn begin(&mut self, _token: TokenId, _position: Position) -> Result<QwenStepTxn> {
        Err(Error::Unsupported(Stage::Session))
    }
}
