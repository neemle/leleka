//! Methods of `Collection`: `begin`, `finish`. Methods of `PostcommitCancellation`: `arm`, `cancelled`.
//! Implements `Drop for Collection`, `Drop for PostcommitCancellation`.

use super::{
    COLLECTOR, Collection, Collector, Dimension, Error, Expected, ModelBinding, OutputStage, POSTCOMMIT_CANCEL,
    PathBuf, Position, PostcommitCancellation, QwenSession, ROW_CAP, Rc, Report, ResetReplaySnapshot, Result,
    RowObservation, TargetStepProduct, TokenId, VOCAB, env,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    AssertUnwindSafe, DenseWeightCache, DraftHeadOwners, Driver, InheritedKarArchive, KarPleCache, KnownNext,
    MoeWeightCache, MtpInput, MtpSession, MtpWindowRequest, PrefillStepProduct, Qwen4ExpArtifact, QwenForward,
    ReadyMtpChunk, RefCell, Shared, Stage, StepSessions, VerificationChunk, VerificationSource, VerifiedGgufFile,
    WindowCaches, WindowOwners,
};

impl Collection {
    pub(super) fn begin(count: usize) -> Result<Self> {
        if !(1..=3).contains(&count) {
            return Err(Error::InvalidDimension);
        }
        COLLECTOR.with(|slot| {
            let mut slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            if slot.is_some() {
                return Err(Error::IdentityMismatch);
            }
            let mut rows = Vec::new();
            rows.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
            *slot = Some(Collector { rows, count });
            Ok(Self)
        })
    }
    pub(super) fn finish(self) -> Result<Vec<RowObservation>> {
        COLLECTOR.with(|slot| {
            let collected =
                slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.take().ok_or(Error::IdentityMismatch)?;
            if collected.rows.len() != collected.count
                || collected.rows.iter().any(|r| r.head.is_none() || r.state.is_none() || r.residual.len() != 10240)
            {
                return Err(Error::IdentityMismatch);
            }
            Ok(collected.rows)
        })
    }
}
impl Drop for Collection {
    fn drop(&mut self) {
        COLLECTOR.with(|s| {
            s.borrow_mut().take();
        });
    }
}
impl PostcommitCancellation {
    pub(super) fn arm() -> Result<Self> {
        POSTCOMMIT_CANCEL.with(|slot| {
            let mut slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            if slot.is_some() {
                return Err(Error::IdentityMismatch);
            }
            let latch = Rc::new(std::cell::Cell::new(false));
            *slot = Some(Rc::clone(&latch));
            Ok(Self(latch))
        })
    }
    pub(super) fn cancelled(&self) -> bool {
        self.0.get()
    }
}
impl Drop for PostcommitCancellation {
    fn drop(&mut self) {
        POSTCOMMIT_CANCEL.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}
pub(in crate::qwen_forward) fn after_joint_publish() {
    POSTCOMMIT_CANCEL.with(|slot| {
        if let Some(latch) = slot.borrow().as_ref() {
            latch.set(true);
        }
    });
}

pub(in crate::qwen_forward) fn collecting() -> bool {
    COLLECTOR.with(|slot| slot.borrow().is_some())
}

/// The full finite head of one row: exactly VOCAB words, none non-finite.
fn head_words(words: impl Iterator<Item = u32>) -> Result<Vec<u32>> {
    let mut logits = Vec::new();
    logits.try_reserve_exact(VOCAB).map_err(|_| Error::InputAllocation)?;
    for word in words {
        if logits.len() == VOCAB || !f32::from_bits(word).is_finite() {
            return Err(Error::NonFinite);
        }
        logits.push(word);
    }
    if logits.len() != VOCAB {
        return Err(Error::InvalidDimension);
    }
    Ok(logits)
}
/// The row being completed is the one its head opened, still without a state, and its residual and state fit the cap.
fn admit_row(
    row: &RowObservation,
    (token, position): (TokenId, Position),
    residual: &[f32],
    state: &ResetReplaySnapshot,
) -> Result<()> {
    if row.token != token
        || row.position != position
        || row.state.is_some()
        || residual.len() != 10240
        || residual.iter().any(|v| !v.is_finite())
        || state.retained_bytes().ok_or(Error::InputAllocation)? > ROW_CAP
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

pub(in crate::qwen_forward) fn collect_head(
    token: TokenId,
    position: Position,
    words: impl Iterator<Item = u32>,
) -> Result<()> {
    COLLECTOR.with(|slot| {
        let mut slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let Some(c) = slot.as_mut() else {
            return Ok(());
        };
        if c.rows.len() >= c.count {
            return Err(Error::IdentityMismatch);
        }
        let logits = head_words(words)?;
        c.rows.push(RowObservation {
            token,
            position,
            head: None,
            logits: logits.into_boxed_slice(),
            residual: Box::new([]),
            state: None,
        });
        Ok(())
    })
}
pub(in crate::qwen_forward) fn collect_row(
    token: TokenId,
    position: Position,
    head: TokenId,
    residual: &[f32],
    state: ResetReplaySnapshot,
) -> Result<()> {
    COLLECTOR.with(|slot| {
        let mut slot = slot.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let Some(c) = slot.as_mut() else {
            return Ok(());
        };
        let row = c.rows.last_mut().ok_or(Error::IdentityMismatch)?;
        admit_row(row, (token, position), residual, &state)?;
        let mut bits = Vec::new();
        bits.try_reserve_exact(10240).map_err(|_| Error::InputAllocation)?;
        bits.extend(residual.iter().map(|v| v.to_bits()));
        row.head = Some(head);
        row.residual = bits.into_boxed_slice();
        row.state = Some(state);
        Ok(())
    })
}
pub(super) fn observe(
    binding: &ModelBinding,
    session: &QwenSession<'_>,
    output: &OutputStage<'_, '_>,
    source: &TargetStepProduct,
) -> Expected {
    let (token, position, streams, _) = source.mtp_source(binding, session).expect("actual scalar source refused");
    let state = session.test_reset_replay_snapshot(binding).expect("actual complete scalar state refused");
    let logits = output.test_reset_replay_take_logits().expect("full scalar head absent");
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| f32::from_bits(*v).is_finite()));
    assert_eq!(streams.len(), 10240);
    assert!(state.retained_bytes().unwrap() + logits.len() * 4 + streams.len() * 4 <= ROW_CAP);
    if position.get() == 0 {
        assert!(state.has_prefix(1, [-1, token.get() as i32]));
    }
    Expected {
        token,
        head: source.predicted(session).unwrap(),
        logits,
        residual: streams.iter().map(|v| v.to_bits()).collect(),
        state,
    }
}
pub(super) fn row_matches(actual: &RowObservation, expected: &Expected) -> bool {
    actual.token == expected.token
        && actual.head == Some(expected.head)
        && actual.logits == expected.logits
        && actual.residual == expected.residual
        && actual.state.as_ref().is_some_and(|s| s.numeric_eq(&expected.state))
}
pub(super) fn different_token(excluded: &[TokenId]) -> TokenId {
    (0..4)
        .map(|n| TokenId::new(n, Dimension::new(VOCAB as u64).unwrap()).unwrap())
        .find(|t| !excluded.contains(t))
        .expect("closed nonEOS mismatch unavailable")
}
pub(super) fn path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).expect("missing Root-owned fixture path")
}
impl Report {
    pub(super) fn check(&mut self, ok: bool) {
        self.predicates.push(ok);
    }
}
