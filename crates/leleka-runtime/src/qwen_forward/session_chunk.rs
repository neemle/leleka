//! Private layer-major staging. Original committed owner never advances here.
#![allow(dead_code)]
use super::*;

#[path = "session_chunk_verify.rs"]
mod verify;
pub(in crate::qwen_forward) use verify::{VerifiedDraftPublication, VerifiedTargetPrefix};

// Genuine chunk/layer anchor; ordinary GdnPrior stays at the canonical boundary.
#[derive(Clone)]
pub(in crate::qwen_forward) struct GdnChunkStart(Rc<GdnChunkAnchor>);
struct GdnChunkAnchor {
    binding: BindingIdentity,
    chunk: Rc<()>,
    prior: GdnPrior,
    layer: LayerId,
    first: Position,
    end: u64,
    count: usize,
}
struct GdnChunkJournal {
    start: GdnChunkStart,
    accepted: usize,
}
#[derive(Clone)]
pub(in crate::qwen_forward) struct GdnChunkRow {
    start: GdnChunkStart,
    index: usize,
    identity: TokenLayer,
    proof: Rc<()>,
    window: Option<Rc<()>>,
    key: Rc<()>,
}
pub(in crate::qwen_forward) struct GdnChunkSeal {
    start: GdnChunkStart,
}
/// Authentic current prompt micro-window, minted only from this chunk's
/// registered attention sources. Numerical completion is separate; these
/// identities neither certify finite state nor allow a final state to stand
/// for an earlier row. The capability has no caller constructor or Clone.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) struct GdnChunkMicro {
    start: GdnChunkStart,
    first: usize,
    rows: Vec<GdnChunkRow>,
    reads: Vec<Rc<super::super::gr::DetachedGrRead>>,
}

#[derive(Clone)]
pub(in crate::qwen_forward) struct ChunkRowResidual {
    binding: BindingIdentity,
    chunk: Rc<()>,
    origin: TargetStepOrigin,
    token: TokenId,
    position: Position,
    known_next: Option<TokenId>,
    streams: Rc<Box<[f32]>>,
}

pub(in crate::qwen_forward) struct PreparedLayerRow {
    chunk: Rc<()>,
    proof: Rc<()>,
    index: usize,
    layer: LayerId,
    window: Option<Rc<()>>,
    // Actual registered read retained by this causal completion. This is
    // provenance for a later whole-window Out projection, not a float witness.
    attention_source: Option<Rc<super::super::gr::DetachedGrRead>>,
}

pub(in crate::qwen_forward) struct ChunkFfnRow {
    proof: PreparedLayerRow,
    row: super::super::moe_expert::PreparedMoeRow,
}

pub(in crate::qwen_forward) struct ChunkAttentionRow {
    chunk: Rc<()>,
    proof: Rc<()>,
    index: usize,
    layer: LayerId,
    read: Rc<super::super::gr::DetachedGrRead>,
    window: Option<Rc<()>>,
}
// A one-use capability minted only by its actual outer transaction. The
// global range never changes the identity/position of a kernel column.
pub(in crate::qwen_forward) struct ChunkMicroWindow {
    chunk: Rc<()>,
    proof: Rc<()>,
    layer: LayerId,
    first: usize,
    end: usize,
}
struct ActiveMicroWindow {
    proof: Rc<()>,
    layer: LayerId,
    first: usize,
    end: usize,
}
struct AttentionSource {
    proof: Rc<()>,
    read: Rc<super::super::gr::DetachedGrRead>,
}

struct Row {
    token: TokenId,
    position: Position,
    predecessors: [i32; 2],
    input: Option<Rc<InputReady>>,
    completed: u32,
}

pub(in crate::qwen_forward) trait ChunkDraftPublication {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<()>;
    fn publish(self);
}

pub(in crate::qwen_forward) struct ChunkCommit {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    output: Option<TokenId>,
    streams: Box<[f32]>,
    origin: TargetStepOrigin,
}

pub(in crate::qwen_forward) struct QwenChunkTxn<'session, 'driver> {
    session: &'session mut QwenSession<'driver>,
    origin: TargetStepOrigin,
    chunk: Rc<()>,
    rows: Vec<Row>,
    witnesses: Vec<ChunkRowResidual>,
    verification: Option<verify::VerificationJournal>,
    next_ple: Option<PlePrior>,
    next_gdn: [Option<GdnPrior>; STATE_CAPACITY],
    gdn_chunk: Option<GdnChunkJournal>,
    next_qsa: [Option<QsaIndexPrior>; STATE_CAPACITY],
    next_layer: u32,
    next_row: usize,
    batch_layer: Option<LayerId>,
    batch_rows: Vec<Option<Rc<()>>>,
    batch_completed: usize,
    attention_layer: Option<LayerId>,
    attention_next: usize,
    attention_sources: Vec<Option<AttentionSource>>,
    attention_authorized: Option<usize>,
    known_next: Option<TokenId>,
    output: Option<TokenId>,
    finished: bool,
    aborted: bool,
    end: u64,
    windowed: bool,
    micro_cursor: usize,
    active_micro: Option<ActiveMicroWindow>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    test_micro_width: usize,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    test_window_journal: Vec<(u32, usize, usize)>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    test_partial_words: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunk_incremental_retention_is_bounded_and_refuses_invalid_counts() {
        assert_eq!(host_charge(0, 0), Err(Error::InvalidDimension));
        assert_eq!(host_charge(65, 1), Err(Error::InvalidDimension));
        assert_eq!(host_charge(4, 262145), Err(Error::InvalidDimension));
        assert!(host_charge(64, 190000).unwrap() < 512 * 1024 * 1024);
        assert!(host_charge(64, 190000).unwrap() > host_charge(4, 190000).unwrap());
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::*;
    fn token(n: u64) -> TokenId {
        TokenId::new(n, Dimension::new(248320).unwrap()).unwrap()
    }
    fn fixture<'a>(session: &'a mut QwenSession<'static>) -> QwenChunkTxn<'a, 'static> {
        session.layer_count = 48;
        let origin = session.target_origin().unwrap();
        let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
        QwenChunkTxn {
            verification: None,
            next_ple: None,
            next_gdn: std::array::from_fn(|_| None),
            gdn_chunk: None,
            next_qsa: std::array::from_fn(|_| None),
            session,
            origin,
            chunk: Rc::new(()),
            rows: vec![Row {
                token: token(3),
                position,
                predecessors: [-1, -1],
                input: None,
                completed: 0,
            }],
            witnesses: Vec::new(),
            next_layer: 0,
            next_row: 0,
            batch_layer: None,
            batch_rows: Vec::new(),
            batch_completed: 0,
            attention_layer: None,
            attention_next: 0,
            attention_sources: Vec::new(),
            attention_authorized: None,
            known_next: Some(token(4)),
            output: None,
            finished: false,
            aborted: false,
            end: 1,
            windowed: false,
            micro_cursor: 0,
            active_micro: None,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_micro_width: 64,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_window_journal: Vec::new(),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_partial_words: 0,
        }
    }
    #[test]
    fn chunk_phase_reader_refuses_aborted_and_reset_session_authority() {
        // Existing session-only refusal fixture; no verification journal,
        // model binding or completed numerical producer is fabricated.
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = fixture(&mut session);
        assert_eq!(txn.is_mtp_verification(), Ok(false));
        txn.aborted = true;
        assert_eq!(txn.is_mtp_verification(), Err(Error::Unsupported(Stage::Session)));
        txn.aborted = false;
        txn.session.reset().unwrap();
        assert_eq!(txn.is_mtp_verification(), Err(Error::IdentityMismatch));
    }
    #[test]
    fn chunk_unsealed_attention_phase_refuses_execution_before_cuda() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = fixture(&mut session);
        let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
        assert!(matches!(
            txn.read_attention_column(1, layer, |_| panic!("wrong row must not execute")),
            Err(Error::IdentityMismatch)
        ));
        txn.attention_layer = Some(layer);
        assert!(matches!(
            txn.prepare_layer_batch::<()>(0, layer, |_| panic!("unsealed phase must not execute")),
            Err(Error::IdentityMismatch)
        ));
        assert!(matches!(
            txn.layer(0, layer, |_| panic!("scalar bypass must not execute")),
            Err(Error::IdentityMismatch)
        ));
        drop(txn);
        assert_eq!(session.next_position, 0);
    }
    #[test]
    fn chunk_missing_actual_residual_refuses_completion_and_publication() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = fixture(&mut session);
        // Synthetic counters are only a refusal challenge: no genuine final
        // producer or numerical warm witness is fabricated by this fixture.
        txn.rows[0].completed = 48;
        txn.next_layer = 48;
        assert_eq!(
            txn.finish(&[None], |_, _| panic!("head must not run")),
            Err(Error::Unsupported(Stage::Executor))
        );
        assert!(txn.rows().is_empty());
        assert_eq!(txn.check(), Err(Error::Unsupported(Stage::Session)));
        struct UnreachableDraft;
        impl ChunkDraftPublication for UnreachableDraft {
            fn validate(&self, _: &QwenChunkTxn<'_, '_>) -> Result<()> {
                panic!("draft must not validate")
            }
            fn publish(self) {
                panic!("draft must not publish")
            }
        }
        assert!(matches!(
            txn.publish_joint(UnreachableDraft),
            Err(Error::Unsupported(Stage::Session))
        ));
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    }
    #[test]
    fn chunk_row_order_and_cuda_failure_leave_original_prefix_unchanged() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        {
            let mut txn = fixture(&mut session);
            let wrong = LayerId::new(1, Dimension::new(48).unwrap()).unwrap();
            assert!(matches!(
                txn.layer(0, wrong, |_| panic!("wrong layer executed")),
                Err(Error::IdentityMismatch)
            ));
            assert_eq!(
                txn.input(0, |_| Err(Error::CudaExecution)),
                Err(Error::CudaExecution)
            );
            assert_eq!(txn.check(), Err(Error::CudaExecution));
        }
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert!(session.cuda_failed);
        assert!(matches!(session.target_origin(), Err(Error::CudaExecution)));
    }
    #[test]
    fn chunk_batch_missing_proof_or_wrong_order_refuses_before_cuda() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        {
            let mut txn = fixture(&mut session);
            let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
            assert!(matches!(
                txn.prepare_layer_batch(1, layer, |_| -> Result<()> {
                    panic!("wrong row executes")
                }),
                Err(Error::IdentityMismatch)
            ));
            assert!(matches!(
                txn.batch_outputs(|_| -> Result<()> { panic!("unprepared batch executes") }),
                Err(Error::IdentityMismatch)
            ));
            // A synthetic phase flag is a negative challenge only, never a
            // fabricated actual pending producer or completed residual.
            txn.batch_layer = Some(layer);
            assert!(matches!(
                txn.layer(0, layer, |_| panic!("mixed scalar completes")),
                Err(Error::IdentityMismatch)
            ));
            txn.next_row = 1;
            txn.batch_rows = vec![None];
            assert!(matches!(
                txn.batch_outputs(|_| -> Result<()> { panic!("missing proof executes") }),
                Err(Error::IdentityMismatch)
            ));
            assert_eq!(txn.rows[0].completed, 0);
        }
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert!(!session.cuda_failed);
    }
}

// Component-only tagged capabilities. These cannot attest a real completed
// QwenChunkTxn, actual attention provider, micro-window closure or all48 FFN.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) struct TestGdnComponentRows {
    start: GdnChunkStart,
    windows: [Rc<()>; 2],
}

#[path = "session_chunk/impl_gdnchunkstart.rs"]
mod impl_gdnchunkstart;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(unused_imports)]
use impl_gdnchunkstart::same_window_proof;
#[allow(unused_imports)]
use impl_gdnchunkstart::host_charge;
#[path = "session_chunk/host_charge_bounded_fn.rs"]
mod host_charge_bounded_fn;
#[allow(unused_imports)]
use host_charge_bounded_fn::host_charge_bounded;
#[path = "session_chunk/impl_qwenchunktxn.rs"]
mod impl_qwenchunktxn;
#[path = "session_chunk/impl_testgdncomponentrows.rs"]
mod impl_testgdncomponentrows;
