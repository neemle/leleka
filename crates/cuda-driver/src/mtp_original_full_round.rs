//! Literal MTP round/step capture ordering from core/mtp.cpp629–676.
//! The mapped R window is a real owned SessionState-style staging allocation.
//! VerifyWindow's device alias is never relabelled as mapped memory.
use super::{
    Context, Error, F, FA, FullCommand, FullOwned, LaunchShape, MTP_ORIGINAL_MAX_CELLS, MtpOriginalInt8,
    OriginalCapture, OriginalGraphResources, OriginalMtpForwardProgram, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpNativeGather, OriginalMtpScalarPrefill, OriginalMtpStepOutput, PrefixRows, Rc, Result, SamplerParams,
    ScalarCommand, ScalarPrefixPlan, combine, full_mapped, push,
};
use crate::{NativeHeadSelection, OriginalVerifyWindow};

pub(super) struct StagedSource<'ctx> {
    pub(super) window: Rc<OriginalVerifyWindow<'ctx>>,
    pub(super) selection: NativeHeadSelection,
    pub(super) accepted_row: usize,
    pub(super) next_j: usize,
    pub(super) ready: bool,
    pub(super) rows: usize,
    first_repeat: bool,
}
/// Private stable capture resources retain the actual verifier arena, sampled
/// output receipt, whole model buffers, physical ring and all ABI storage.
pub struct OriginalMtpDraftProgram<'ctx> {
    program: OriginalMtpForwardProgram<'ctx>,
    rows: usize,
    j: usize,
    before: Vec<FullCommand>,
    after: Vec<FullCommand>,
    post: Vec<FullCommand>,
    catchup: Vec<ScalarCommand>,
    catchup_embed: Option<OriginalMtpNativeGather<'ctx>>,
    coupled_stage: Option<FA>,
    direct_window: Option<Rc<OriginalVerifyWindow<'ctx>>>,
}

/// The tables the MTP selection kernel reads: the window residual rows, their token ids and the selected-row index.
struct SelectionSource {
    residual_rows: u64,
    token_ids: u64,
    row_index: u64,
}

/// Where the selection kernel copies the chosen row to: the one-row residual and the token the draft step reads.
struct SelectionTarget {
    residual: u64,
    token: u64,
}

/// What the selection kernel reports for draft step `step`: the mapped token, the probability scratch and the mapped
/// probability the host reads back.
struct SelectionReadback {
    mapped_token: u64,
    step: usize,
    probability: u64,
    mapped_probability: u64,
}

/// The verifier-window rows a direct round copies its residual from: the window, the row count and whether this is
/// the staged single-row first repeat.
pub(super) struct DirectVerifierRows<'ctx> {
    pub(super) window: Rc<OriginalVerifyWindow<'ctx>>,
    pub(super) rows: usize,
    pub(super) first_repeat: bool,
}

/// Bytes of one verifier residual row (10240 f32).
const RESIDUAL_ROW_BYTES: usize = 40960;

#[cfg(test)]
mod stage_fence_tests {
    use super::*;
    #[test]
    fn the_fence_comes_after_the_last_copy_and_only_once() {
        let log = std::cell::RefCell::new(Vec::<String>::new());
        copy_rows_then_fence(
            3,
            0x1000,
            0x2000,
            &mut |d, s, n| {
                log.borrow_mut().push(format!("copy {d:#x}<-{s:#x} {n}"));
                Ok(())
            },
            &mut || {
                log.borrow_mut().push("fence".into());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            *log.borrow(),
            vec!["copy 0x1000<-0x2000 40960", "copy 0xb000<-0x2000 40960", "copy 0x15000<-0x2000 40960", "fence"]
        );
    }
    #[test]
    fn a_failed_copy_skips_the_fence_and_a_failed_fence_is_an_error() {
        let fenced = std::cell::Cell::new(0);
        let r = copy_rows_then_fence(
            4,
            1,
            2,
            &mut |d, _, _| if d > 1 + 40960 { Err(Error::InvalidSize) } else { Ok(()) },
            &mut || {
                fenced.set(fenced.get() + 1);
                Ok(())
            },
        );
        assert!(r.is_err() && fenced.get() == 0, "no fence after a failed copy");
        let r = copy_rows_then_fence(1, 1, 2, &mut |_, _, _| Ok(()), &mut || Err(Error::InvalidProjectionShape));
        assert!(matches!(r, Err(Error::InvalidProjectionShape)), "a failed fence must not read as success");
        let r = copy_rows_then_fence(0, 1, 2, &mut |_, _, _| panic!("no rows, no copies"), &mut || Ok(()));
        assert!(r.is_ok());
    }
}

#[path = "mtp_original_full_round/staged_source.rs"]
mod staged_source;
#[allow(unused_imports)]
use staged_source::mapped_i32;
#[allow(unused_imports)]
use staged_source::mtp_select;
#[path = "mtp_original_full_round/post_select.rs"]
mod post_select;
#[allow(unused_imports)]
use post_select::post_select;
#[path = "mtp_original_full_round/original_mtp_draft_program.rs"]
mod original_mtp_draft_program;
#[path = "mtp_original_full_round/put.rs"]
mod put;
#[allow(unused_imports)]
use put::copy_rows_then_fence;
#[allow(unused_imports)]
use put::overlap;
#[allow(unused_imports)]
use put::put;
