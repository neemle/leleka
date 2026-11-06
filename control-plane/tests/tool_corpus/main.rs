//! The upstream tool-call corpus (49 specimens) and the quoted-call value shapes, run against `tool_output`.
//!
//! The specimens are a port of `serve/test_tool_corpus.py` and `serve/test_quoted_call_values.py` of the Strata
//! upstream (MIT licence, Copyright (c) 2026 Niko1221 and the Strata contributors; see
//! `tests/fixtures/tool_corpus/NOTICE.md`).
//!
//! Each specimen is read whole (`parse_complete`, the path of every request that reasons) and, when the request does
//! not reason, streamed (`Incremental`, fed in pieces of 1, 3 and 7 characters and cut in two at every character
//! boundary). The outcome must be the same for every cut, and it is compared with what upstream expects a client to
//! get.
//!
//! Every specimen is read twice: with the default options and with the experimental `tool_call_recovery` on
//! (`Options::recovery`).
//! `KNOWN_FAILURES` lists the specimens this parser does not read as upstream does by default,
//! `KNOWN_FAILURES_WITH_RECOVERY` the ones it still does not read with recovery on. The test is strict both ways: a
//! specimen that fails and is not listed fails the test, and so does a listed specimen that now passes (remove it from
//! the list and update `docs/tool-call-corpus.md`). Set `TOOL_CORPUS_TABLE=1` and run with `--nocapture` to print the
//! table.

mod corpus;
mod quoted_values;
