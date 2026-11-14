//! Original positional mapped KV is one authoritative initialized-address owner.
//! Prefix checkpoints are coverage, not byte copies or finite certificates.
use super::{
    Arg, Arguments, Context, DeviceBuffer, Error, LaunchGeometry, NativeBatchWorkspace, OriginalQsaResidentTransport,
    PoolAddresses, QSA_PROMPT_HOST_PAGE_BYTES, QsaKvOwnerId, QsaPromptKv, Rc, Result, SelectedRows, checked,
    stage_runs,
};
#[cfg(test)]
use super::PAGE;
use crate::OriginalDeviceGrRead;
use std::cell::Cell;
struct Coverage {
    end: Cell<usize>,
}
#[derive(Clone)]
pub struct OriginalQsaMappedPrefix {
    origin: QsaKvOwnerId,
    epoch: u64,
    coverage: Rc<Coverage>,
    end: usize,
}
pub struct OriginalQsaMappedAppend {
    first: usize,
    rows: usize,
    final_prefix: OriginalQsaMappedPrefix,
}
pub struct OriginalQsaMappedJournal<'ctx> {
    owner: QsaPromptKv<'ctx>,
    epoch: u64,
    coverage: Rc<Coverage>,
    end: usize,
    stage_table: Option<u64>,
    stage_addresses: Option<[u64; 4]>,
    resolver_ready: bool,
    failed: bool,
}

/// Model-free GPU proof of the one-token-prompt fix: a journal no prompt append has touched refuses the window
/// capture until `ensure_resolver`, which initialises the resolver WITHOUT changing the epoch (prefixes minted
/// before stay valid, unlike `reset`) and is idempotent.
#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod resolver_tests {
    use super::*;

    /// A fresh journal has no resolver, and the window capture refuses it.
    fn assert_no_resolver(journal: &OriginalQsaMappedJournal<'_>) {
        assert!(!journal.resolver_ready());
        assert!(
            matches!(journal.window_kv_addresses(), Err(Error::InvalidDriverValue(_))),
            "a one-token prompt reaches the window capture with no resolver"
        );
    }

    #[test]
    #[ignore = "GPU: one bounded context, no model"]
    fn a_fresh_journal_needs_the_resolver_before_the_window_and_ensure_keeps_the_epoch() {
        let driver = crate::Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(4 << 30).unwrap();
        {
            let mut ws = context.native_batch_workspace().unwrap();
            let mut journal = context.qsa_prompt_kv().unwrap().into_original_mapped_journal().unwrap();
            let empty = journal.empty_prefix().unwrap();
            assert_no_resolver(&journal);
            journal.ensure_resolver(&mut ws).unwrap();
            assert!(journal.resolver_ready());
            let (_, table, _, resolver, _) = journal.window_kv_addresses().unwrap();
            assert_ne!(table, 0);
            assert!(resolver.iter().all(|&a| a != 0));
            // the epoch did not move: the prefix minted before is still this journal's own
            journal.validate_prefix(&empty).unwrap();
            assert_eq!(journal.next_position(), 0);
            // idempotent, and `reset` (the epoch-changing path) would invalidate the old prefix
            journal.ensure_resolver(&mut ws).unwrap();
            journal.validate_prefix(&empty).unwrap();
            journal.reset(&mut ws).unwrap();
            assert!(journal.validate_prefix(&empty).is_err(), "reset changes the epoch");
            journal.close().unwrap();
            drop(ws);
        }
        context.close().unwrap();
    }
}

/// Model-free GPU proof of the prefix-cache transfer (`docs/prefix-cache.md`): parked host K/V pages and index rows
/// written back into a journal / index come out byte for byte, the ends and coverage follow, the resolver is reset
/// when cells were written, and a span can be written back in pieces.
#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod parked_tests {
    use super::*;
    use crate::OriginalQsaResidentIndex;

    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 56) as u8
            })
            .collect()
    }

    /// The run-major bytes of pages `from..to` of a run-major span covering pages `0..pages`.
    fn sub_span(all: &[u8], pages: usize, from: usize, to: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = 0;
        for page in super::PAGE {
            out.extend_from_slice(&all[at + from * page..at + to * page]);
            at += pages * page;
        }
        out
    }

    /// Nothing reachable yet, then everything written back at once, a sub-range and the end of the reachable cells.
    fn kv_write_back_whole<'c>(
        journal: &mut OriginalQsaMappedJournal<'c>,
        ws: &mut NativeBatchWorkspace<'c>,
        kv: &[u8],
        out: &mut Vec<u8>,
    ) {
        let (cells, pages) = (2048usize, 512usize);
        // nothing reachable yet: nothing to export
        assert!(journal.export_pages(0, 1, out).is_err());
        // write everything back at once
        let prefix = journal.import_pages(ws, &[(0, kv)], cells).unwrap();
        assert_eq!((journal.next_position(), prefix.next_position()), (cells, cells));
        journal.validate_prefix(&prefix).unwrap();
        journal.export_pages(0, pages, out).unwrap();
        assert_eq!(out, kv, "the whole span comes back byte for byte");
        // a sub-range exports the matching sub-span
        journal.export_pages(100, 50, out).unwrap();
        assert_eq!(*out, sub_span(kv, pages, 100, 150));
        // beyond the reachable end is refused
        assert!(journal.export_pages(500, 13, out).is_err());
        // the fast export (drained context, no zero fill) returns the same bytes and refuses the same spans
        let mut fast = vec![7u8; 3];
        journal.export_pages_fast(0, pages, &mut fast).unwrap();
        assert_eq!(fast, kv, "the fast export is byte for byte the export");
        journal.export_pages_fast(100, 50, &mut fast).unwrap();
        assert_eq!(fast, sub_span(kv, pages, 100, 150));
        assert!(journal.export_pages_fast(500, 13, &mut fast).is_err());
        assert!(journal.export_pages_fast(0, 0, &mut fast).is_err());
    }

    /// Rolled back, the image is written back in two pieces, and malformed spans are refused.
    fn kv_write_back_in_pieces<'c>(
        journal: &mut OriginalQsaMappedJournal<'c>,
        ws: &mut NativeBatchWorkspace<'c>,
        kv: &[u8],
        out: &mut Vec<u8>,
    ) {
        let (cells, pages) = (2048usize, 512usize);
        // roll back, then write it back in two pieces (the second at an offset), as a restore of a partly live
        // buffer does
        let empty = journal.empty_prefix();
        let _ = empty;
        journal.import_pages(ws, &[], 1000).unwrap();
        assert_eq!(journal.next_position(), 1000, "no span: only the end moves (the cells are the caller's claim)");
        let head = sub_span(kv, pages, 0, 256);
        let tail = sub_span(kv, pages, 256, 512);
        let prefix = journal.import_pages(ws, &[(0, &head), (256, &tail)], cells).unwrap();
        journal.validate_prefix(&prefix).unwrap();
        journal.export_pages(0, pages, out).unwrap();
        assert_eq!(out, kv, "two pieces make the same image");
        // malformed spans are refused and touch nothing
        assert!(journal.import_pages(ws, &[(0, &kv[..100])], cells).is_err());
        assert!(journal.import_pages(ws, &[(pages, &head)], cells).is_err(), "a span beyond the end");
        journal.export_pages(0, pages, out).unwrap();
        assert_eq!(out, kv);
    }

    /// The fast export of the index image returns the rows of the export and refuses the same spans.
    fn fast_rows_match(index: &OriginalQsaResidentIndex<'_>, rows: &[u8]) {
        let (row, mut fast) = (OriginalQsaResidentIndex::ROW_BYTES, vec![7u8; 3]);
        index.export_rows_fast(0, rows.len() / row, &mut fast).unwrap();
        assert_eq!(fast, rows, "the fast export is byte for byte the export");
        index.export_rows_fast(10, 20, &mut fast).unwrap();
        assert_eq!(fast, rows[10 * row..30 * row]);
        assert!(index.export_rows_fast(rows.len() / row, 1, &mut fast).is_err(), "rows beyond end / 4 are refused");
    }

    /// The index: pooled rows below end/4 plus a 2564-byte tail, written back whole and then in part.
    fn index_round_trip<'c>(
        index: &mut OriginalQsaResidentIndex<'c>,
        ws: &mut NativeBatchWorkspace<'c>,
        out: &mut Vec<u8>,
    ) {
        let cells = 2048usize;
        // the index: pooled rows below end/4 plus a 2564-byte tail
        let rows = bytes(2, (cells / 4) * OriginalQsaResidentIndex::ROW_BYTES);
        let tail_bytes = bytes(3, OriginalQsaResidentIndex::TAIL_BYTES);
        assert!(index.export_rows(0, 1, out).is_err(), "an empty image has no rows");
        let checkpoint = index.import(ws, &[(0, &rows)], &tail_bytes, cells).unwrap();
        assert_eq!((index.next_position(), checkpoint.next_position()), (cells, cells));
        index.validate_checkpoint(&checkpoint).unwrap();
        index.export_rows(0, cells / 4, out).unwrap();
        assert_eq!(*out, rows, "the pooled rows come back");
        fast_rows_match(index, &rows);
        assert_eq!(index.export_tail(&checkpoint).unwrap(), tail_bytes, "the tail round-trips through the image");
        // partial write-back: only the second half of the rows, on top of an image that already holds the first
        let second = rows[(cells / 8) * OriginalQsaResidentIndex::ROW_BYTES..].to_vec();
        let checkpoint2 = index.import(ws, &[(cells / 8, &second)], &tail_bytes, cells).unwrap();
        index.export_rows(0, cells / 4, out).unwrap();
        assert_eq!(*out, rows);
        assert_eq!(index.export_tail(&checkpoint2).unwrap(), tail_bytes);
        // a restore to the minted checkpoint works like any other
        index.restore(ws, &checkpoint2).unwrap();
        assert!(
            index.import(ws, &[(cells / 4, &second)], &tail_bytes, cells).is_err(),
            "rows beyond end / 4 are refused"
        );
    }

    #[test]
    #[ignore = "GPU: one bounded context, no model"]
    fn parked_pages_and_index_rows_round_trip_through_the_owners() {
        let driver = crate::Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(4 << 30).unwrap();
        {
            let mut ws = context.native_batch_workspace().unwrap();
            let mut journal = context.qsa_prompt_kv().unwrap().into_original_mapped_journal().unwrap();
            let mut index = context.original_qsa_resident_index().unwrap();
            let kv = bytes(1, 512 * QSA_PROMPT_HOST_PAGE_BYTES);
            let mut out = Vec::new();
            kv_write_back_whole(&mut journal, &mut ws, &kv, &mut out);
            kv_write_back_in_pieces(&mut journal, &mut ws, &kv, &mut out);
            index_round_trip(&mut index, &mut ws, &mut out);

            journal.close().unwrap();
            drop(index);
            drop(ws);
        }
        context.close().unwrap();
    }
}

#[path = "qsa_mapped_journal/original_qsa_mapped_journal.rs"]
mod original_qsa_mapped_journal;
#[path = "qsa_mapped_journal/original_qsa_mapped_prefix.rs"]
mod original_qsa_mapped_prefix;
