//! Moved out of the parent module by STRA-338: impl OriginalQsaMappedPrefix, impl OriginalQsaMappedAppend, impl
//! QsaPromptKv, impl OriginalQsaMappedJournal, impl OriginalQsaMappedJournal.

#[allow(unused_imports)]
use super::*;

#[path = "original_qsa_mapped_prefix/qsa_mapped_journal_append_and_resolve.rs"]
mod qsa_mapped_journal_append_and_resolve;
#[path = "original_qsa_mapped_prefix/qsa_mapped_journal_prefix_and_prefetch.rs"]
mod qsa_mapped_journal_prefix_and_prefetch;
