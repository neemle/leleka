//! `LELEKA_SM120_ACCEPT_ON_DEVICE`: the finite verdict of the verify window's head logits, decided inside the graph.
//!
//! Literal order (switch off): after the window graph drains, the host launches `verify_clear_status` and
//! `verify_scan_logits` over all `T x vocab` logits, synchronises the stream, copies the 4-byte status back with
//! `cuMemcpyDtoH` and synchronises the context. Three blocking waits sit between the end of the graph and the host
//! reading the picked ids.
//!
//! Vanilla records the same check into the window's own stream after the greedy pick (`logits_nonfinite_rows`,
//! `verify.cpp:2380`) and reads the mapped flags after the window's one synchronisation. This module is that order:
//! the same two kernels of the sealed `original_verify.ptx` end the graph, then one store moves the status word into
//! the host-mapped verdict word of the head rows (a plain store, as the greedy kernel stores its ids: no atomics on
//! mapped memory). The post-drain code reads that word and launches and synchronises nothing. The status is the same
//! integer exponent scan, so the verdict and the error it raises are the literal ones; no number of the model changes.

use super::{Arg, Command, Error, Result};

/// The error label of a non-finite logit, the same one the post-drain scan has always raised.
pub(crate) const NON_FINITE_LABEL: &str = "Original Verifier full logits";

/// What the verdict word holds before the graph stores into it: neither 0 (finite) nor 1 (non-finite).
pub(crate) const VERDICT_PENDING: i32 = 0x5a5a_5a5a;

/// The operands of the finite scan: the head logits, their word count and the device status word the scan ORs into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScanOperands {
    pub logits: u64,
    pub words: u64,
    pub status: u64,
}

/// The two scan kernels of the literal post-drain check: clear the status, then OR a bit for every non-finite logit.
pub(crate) fn scan_commands(scan: ScanOperands) -> Result<Vec<Command>> {
    let ScanOperands { logits, words, status } = scan;
    Ok(vec![
        Command::new("verify_clear_status", [1, 1, 1], [32, 1, 1], 0, vec![Arg::Address(status)])?,
        Command::new(
            "verify_scan_logits",
            [words.div_ceil(256).min(65535) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![Arg::Address(logits), Arg::U64(words), Arg::Address(status)],
        )?,
    ])
}

/// The tail of the verify graph with the verdict in it: the scan, then the store of the status into the mapped word
/// (`verify_copy_i32_from_mapped_kernel`: `dst[i] = src[i]` for one word).
pub(crate) fn tail_commands(scan: ScanOperands, verdict: u64) -> Result<Vec<Command>> {
    let mut commands = scan_commands(scan)?;
    commands.push(Command::new(
        "verify_copy_i32_from_mapped_kernel",
        [1, 1, 1],
        [32, 1, 1],
        0,
        vec![Arg::Address(verdict), Arg::Address(scan.status), Arg::I32(1)],
    )?);
    Ok(commands)
}

/// The verdict word after the drain: 0 every logit finite, 1 a non-finite one (the literal error), anything else means
/// the graph did not store it.
pub(crate) fn decode_verdict(word: i32) -> Result<()> {
    match word {
        0 => Ok(()),
        1 => Err(Error::NonFiniteMmqOutput(NON_FINITE_LABEL)),
        _ => Err(Error::InvalidDriverValue("Original Verifier finite verdict was not stored by the graph")),
    }
}

/// The post-drain finite check. With the verdict in the graph only `graph_verdict` runs (a read of mapped memory);
/// otherwise `scan` runs: the launch, the stream synchronisation, the copy back and the context synchronisation.
pub(crate) fn post_drain_check(
    verdict_in_graph: bool,
    scan: impl FnOnce() -> Result<()>,
    graph_verdict: impl FnOnce() -> Result<()>,
) -> Result<()> {
    if verdict_in_graph { graph_verdict() } else { scan() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    const OPERANDS: ScanOperands = ScanOperands { logits: 0x1000, words: 8 * 248_320, status: 0x2000 };

    fn names(commands: &[Command]) -> Vec<&'static str> {
        commands.iter().map(|c| c.name).collect()
    }

    #[test]
    fn the_literal_scan_is_a_clear_then_a_scan_over_every_logit_word() {
        let commands = scan_commands(OPERANDS).unwrap();
        assert_eq!(names(&commands), ["verify_clear_status", "verify_scan_logits"]);
        assert_eq!(commands[0].grid, [1, 1, 1]);
        assert_eq!(commands[1].grid, [7760, 1, 1]);
        assert_eq!(commands[1].block, [256, 1, 1]);
        let huge = scan_commands(ScanOperands { words: 1 << 26, ..OPERANDS }).unwrap();
        assert_eq!(huge[1].grid, [65535, 1, 1]);
        let small = scan_commands(ScanOperands { words: 300, ..OPERANDS }).unwrap();
        assert_eq!(small[1].grid, [2, 1, 1]);
    }

    #[test]
    fn the_graph_tail_is_the_two_scan_kernels_and_then_the_store_to_the_mapped_word() {
        let tail = tail_commands(OPERANDS, 0x3000).unwrap();
        assert_eq!(names(&tail), ["verify_clear_status", "verify_scan_logits", "verify_copy_i32_from_mapped_kernel"]);
        // the scan is the literal one: the same two commands, in the same order, with the same launch shape
        let literal = scan_commands(OPERANDS).unwrap();
        for (a, b) in literal.iter().zip(&tail) {
            assert_eq!((a.name, a.grid, a.block, a.shared), (b.name, b.grid, b.block, b.shared));
        }
        // one word, one block: the store is not an atomic and not a second scan
        assert_eq!((tail[2].grid, tail[2].block), ([1, 1, 1], [32, 1, 1]));
    }

    #[test]
    fn the_verdict_word_reads_finite_non_finite_or_never_stored() {
        assert!(decode_verdict(0).is_ok());
        assert_eq!(decode_verdict(1), Err(Error::NonFiniteMmqOutput("Original Verifier full logits")));
        for stale in [VERDICT_PENDING, 2, -1, i32::MAX] {
            assert!(matches!(decode_verdict(stale), Err(Error::InvalidDriverValue(_))), "{stale}");
        }
        const { assert!(VERDICT_PENDING != 0 && VERDICT_PENDING != 1) };
    }

    #[test]
    fn with_the_verdict_in_the_graph_the_post_drain_code_launches_copies_and_synchronises_nothing() {
        let (scan_calls, read_calls) = (Cell::new(0), Cell::new(0));
        let scan = || {
            scan_calls.set(scan_calls.get() + 1);
            Ok(())
        };
        let read = || {
            read_calls.set(read_calls.get() + 1);
            Ok(())
        };
        assert!(post_drain_check(true, scan, read).is_ok());
        assert_eq!((scan_calls.get(), read_calls.get()), (0, 1));
    }

    #[test]
    fn with_the_switch_off_the_literal_scan_runs_and_the_verdict_word_is_not_read() {
        let (scan_calls, read_calls) = (Cell::new(0), Cell::new(0));
        let scan = || {
            scan_calls.set(scan_calls.get() + 1);
            Ok(())
        };
        let read = || {
            read_calls.set(read_calls.get() + 1);
            Ok(())
        };
        assert!(post_drain_check(false, scan, read).is_ok());
        assert_eq!((scan_calls.get(), read_calls.get()), (1, 0));
    }

    #[test]
    fn a_non_finite_verdict_is_the_same_error_on_both_paths() {
        let literal = Err(Error::NonFiniteMmqOutput(NON_FINITE_LABEL));
        assert_eq!(post_drain_check(false, || literal.clone(), || Ok(())), literal);
        assert_eq!(post_drain_check(true, || Ok(()), || decode_verdict(1)), literal);
    }
}
