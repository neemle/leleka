//! Literal Original MTP INT8 ring and record_forward(full=false) attention tail.
//! Input/GR and runtime causal authority are separate genuine producer obligations.
//! No F16 ring, whole warm_step, prompt-attention, or host-float readiness substitute.
#[path = "mtp_original_int8_ffi.rs"]
#[allow(unsafe_code)]
mod abi;
#[path = "mtp_original_ring_state.rs"]
mod ring_state;
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};
use abi::{Arg, Arguments, LaunchDims, MappedOwner, Module};
use std::{
    cell::{Cell, Ref, RefCell, RefMut},
    rc::Rc,
};

pub const MTP_ORIGINAL_WINDOW: usize = 32768;
/// The MTP drafter bank is FROZEN at the trained 262144-cell geometry (its mapped host image, page table and
/// ring layouts are literal). It is deliberately NOT derived from the serving context:
/// `validate_existing_int8_bank` refuses any other session geometry, and the runtime refuses the MTP modes for a
/// context past the trained one. Re-deriving and qualifying it is a separate piece of work.
pub const MTP_ORIGINAL_MAX_CELLS: usize = 262144;
pub const MTP_ORIGINAL_PINNED_HOST_BYTES: usize = 276825088;
pub const MTP_ORIGINAL_SNAPSHOT_PAYLOAD_BYTES: usize = 276824064;
const RESERVE: usize = 128 * 1024 * 1024;
const PAGE_BYTES: [usize; 4] = [2048, 2048, 64, 64];
const HOST_RUNS: [usize; 4] = [134217728, 134217728, 4194304, 4194304];
const HOST_OFFSETS: [usize; 4] = [0, 134217728, 268435456, 272629760];
const CHUNKS: usize = 512;
const SCRATCH_FLOATS: usize = CHUNKS * 24 * (256 + 2);
const STATUS_WORDS: usize = 21; // four leading stages, two per real row, final scale scan
const TAIL_ENTRIES: &[&std::ffi::CStr] = &[
    c"mtp_original_quantize",
    c"mtp_original_q80_1",
    c"mtp_original_q80_2",
    c"mtp_original_q80_3",
    c"mtp_original_q80_4",
    c"mtp_original_q80_5",
    c"mtp_original_q80_6",
    c"mtp_original_q80_7",
    c"mtp_original_q80_8",
    c"mtp_original_knorm",
    c"mtp_original_krope",
    c"mtp_original_finite",
    c"mtp_original_q8_guard",
];
const KV_ENTRIES: &[&std::ffi::CStr] =
    &[c"mtp_original_append", c"mtp_original_ring_table", c"mtp_original_window_ids", c"mtp_original_encoded_guard"];
const ATTN_ENTRIES: &[&std::ffi::CStr] = &[
    c"leleka_qsa_prompt_guard",
    c"leleka_qsa_decode_chunk",
    c"leleka_qsa_decode_merge",
    c"leleka_qsa_prompt_output_guard",
];
struct Origin;
#[derive(Clone)]
pub struct MtpInt8OwnerId(Rc<Origin>);

#[path = "mtp_original_logical_prefix.rs"]
mod logical_prefix;
pub use logical_prefix::{OriginalMtpSkipPrior, OriginalMtpSkippedPrefix};
// The literal prefill producer is an MTP child because it borrows this
// owner's private ring/state types.  Its public contracts are re-exported by
// the crate integration point below.
#[path = "mtp_original_prefill.rs"]
mod prefill;
pub(crate) use prefill::session_assets_sealed;
pub use prefill::{
    CompletedDraftKv, CompletedOriginalMtpDraft, CompressedEmbedding, DraftKvFallback, DraftKvOutcome, DraftKvPolicy,
    DraftKvSources, OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpEmbedding, OriginalMtpForwardProgram,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpGrVariant, OriginalMtpPrefill, OriginalMtpPrefillWeights,
    OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix, OriginalMtpRetainedScalarWeights,
    OriginalMtpScalarPolicy, OriginalMtpScalarPrefill, OriginalMtpStepOutput, PrefillRows, RecordRun,
    ScalarDraftKvSources,
};
struct Page {
    runs: [Box<[u8]>; 4],
}
/// The immutable page list of a snapshot, in chunks of `PAGES_PER_CHUNK` so that the next snapshot of a speculation
/// round shares every chunk the round did not touch: the page list is O(context / 4) long (65,536 pages at 256k) and
/// the round changes its last few entries only.
#[derive(Clone)]
struct Pages {
    chunks: Rc<Vec<Rc<Vec<Rc<Page>>>>>,
    len: usize,
}
const PAGES_PER_CHUNK: usize = 256;
struct Snapshot {
    origin: Rc<Origin>,
    pages: Pages,
    end: usize,
    /// The pages up to `end` were checked to have the exact run sizes (`validate_snapshot`). The snapshot is immutable,
    /// so the answer cannot change; the scan is O(context / 4) and ran several times per speculation round.
    checked: Cell<bool>,
}
/// Immutable actual encoded bytes; runtime binds these to its genuine MTP epoch.
#[derive(Clone)]
pub struct MtpInt8Snapshot(Rc<Snapshot>);
/// Created only inside the actual driver input+fused-GR producer integration.
/// Public constructors accepting arbitrary floats or a caller readiness bit do not exist.
pub struct MtpOriginalMixed<'loan, 'buffers> {
    mixed: &'loan DeviceBuffer<'buffers>,
    first: usize,
    rows: usize,
}
/// Real native normalized/RoPE query, minted by the actual scalar full-draft producer.
pub struct MtpOriginalQuery<'loan, 'buffers> {
    query: &'loan DeviceBuffer<'buffers>,
}
/// Replay completion retains actual ring and immutable whole-weight/input loans.
pub struct CompletedMtpKvReplay<'loan, 'ctx, 'buffers, 'weights> {
    owner: &'loan mut MtpOriginalInt8<'ctx>,
    snapshot: MtpInt8Snapshot,
    _mixed: &'loan MtpOriginalMixed<'loan, 'buffers>,
    _weights: [&'loan DeviceBuffer<'weights>; 3],
    first: usize,
    rows: usize,
}
pub struct CompletedMtpAttention<'loan, 'ctx, 'buffers> {
    owner: &'loan mut MtpOriginalInt8<'ctx>,
    _snapshot: &'loan MtpInt8Snapshot,
    _query: &'loan MtpOriginalQuery<'loan, 'buffers>,
}
enum Command {
    Kernel { asset: usize, index: usize, grid: [u32; 3], block: [u32; 3], args: Arguments },
    Copy { dst: u64, src: u64, bytes: usize },
}
/// Actual model-lifetime physical allocations. Causal current/generation lives
/// only on MtpOriginalInt8. Graph resources retain this Rc without a RefCell loan.
/// Only bounded CPU mapped-page accesses take short exclusive mapped borrows.
struct PhysicalRing<'ctx> {
    context: &'ctx Context<'ctx>,
    origin: Rc<Origin>,
    sizes: [usize; 15],
    buffers: [Option<DeviceBuffer<'ctx>>; 15],
    modules: [Option<Module>; 3],
    mapped: RefCell<Option<MappedOwner>>,
    selected: Option<ring_state::Selected<'ctx>>,
    failed: Cell<bool>,
    active: Cell<bool>,
}
/// Opaque genuine physical retention minted only by this ring. No caller pointer,
/// bytes or ready marker can construct a token. It is not a causal state proof.
pub struct MtpOriginalRingResources<'ctx> {
    physical: Rc<PhysicalRing<'ctx>>,
}
/// One Context-affine model owner. The literal selected plain INT8, unrotated
/// 32K-window profile is explicit. Other Original formats/options remain separate.
pub struct MtpOriginalInt8<'ctx> {
    context: &'ctx Context<'ctx>,
    origin: Rc<Origin>,
    max_t: usize,
    slots: usize,
    sizes: [usize; 15],
    physical: Option<Rc<PhysicalRing<'ctx>>>,
    current: Option<MtpInt8Snapshot>,
    failed: bool,
    generation: u64,
}

#[cfg(test)]
mod pages_tests {
    use super::*;

    fn page(tag: u8) -> Rc<Page> {
        Rc::new(Page { runs: std::array::from_fn(|_| vec![tag].into_boxed_slice()) })
    }
    fn tags(pages: &Pages) -> Vec<u8> {
        pages.iter().map(|p| p.runs[0][0]).collect()
    }

    #[test]
    fn a_page_list_reads_like_the_vector_it_was_built_from() {
        for n in [0usize, 1, 255, 256, 257, 511, 512, 513, 1000] {
            let v: Vec<Rc<Page>> = (0..n).map(|i| page(i as u8)).collect();
            let pages = Pages::from_vec(v.clone());
            assert_eq!(pages.len(), n);
            assert_eq!(tags(&pages), (0..n).map(|i| i as u8).collect::<Vec<_>>());
            for i in 0..n {
                assert!(Rc::ptr_eq(pages.get(i).unwrap(), &v[i]));
            }
            assert!(pages.get(n).is_none());
        }
    }

    #[test]
    fn with_tail_keeps_the_prefix_replaces_the_rest_and_shares_whole_chunks() {
        let v: Vec<Rc<Page>> = (0..1000).map(|i| page(i as u8)).collect();
        let base = Pages::from_vec(v.clone());
        for keep in [0usize, 1, 255, 256, 257, 512, 700, 999, 1000] {
            let tail: Vec<Rc<Page>> = (0..5).map(|i| page(200 + i)).collect();
            let next = base.with_tail(keep, tail.clone());
            assert_eq!(next.len(), keep + 5);
            for i in 0..keep {
                assert!(Rc::ptr_eq(next.get(i).unwrap(), &v[i]), "keep {keep} page {i}");
            }
            for (i, t) in tail.iter().enumerate() {
                assert!(Rc::ptr_eq(next.get(keep + i).unwrap(), t));
            }
            assert!(next.get(keep + 5).is_none());
            for c in 0..keep / PAGES_PER_CHUNK {
                assert!(Rc::ptr_eq(&next.chunks[c], &base.chunks[c]), "chunk {c} shared at keep {keep}");
            }
        }
        // a base is unchanged by the snapshots made from it
        assert_eq!(base.len(), 1000);
        assert_eq!(tags(&base), (0..1000).map(|i| i as u8).collect::<Vec<_>>());
    }
}

#[path = "mtp_original_int8/impl_mtpint8ownerid.rs"]
mod impl_mtpint8ownerid;
#[allow(unused_imports)]
use impl_mtpint8ownerid::snapshot_memo;
#[path = "mtp_original_int8/impl_physicalring.rs"]
mod impl_physicalring;
#[allow(unused_imports)]
use impl_physicalring::checked;
#[allow(unused_imports)]
use impl_physicalring::layout;
#[allow(unused_imports)]
use impl_physicalring::rows_range;
#[allow(unused_imports)]
use impl_physicalring::zero_bytes;
#[path = "mtp_original_int8/impl_drop_for_mtporiginalint8.rs"]
mod impl_drop_for_mtporiginalint8;
#[path = "mtp_original_int8/impl_mtporiginalint8.rs"]
mod impl_mtporiginalint8;
