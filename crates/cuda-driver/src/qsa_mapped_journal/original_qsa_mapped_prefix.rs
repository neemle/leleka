//! Groups the submodules `qsa_mapped_journal_append_and_resolve`, `qsa_mapped_journal_prefix_and_prefetch`.
//! Split out of `mapped_journal` to keep its files under the line limit.

use super::{
    Cell, Context, Coverage, DeviceBuffer, Error, NativeBatchWorkspace, OriginalDeviceGrRead, OriginalQsaMappedAppend,
    OriginalQsaMappedJournal, OriginalQsaMappedPrefix, OriginalQsaResidentTransport, PoolAddresses, QsaKvOwnerId,
    QsaPromptKv, Rc, Result, SelectedRows, checked, stage_runs,
};

#[path = "original_qsa_mapped_prefix/qsa_mapped_journal_append_and_resolve.rs"]
mod qsa_mapped_journal_append_and_resolve;
#[path = "original_qsa_mapped_prefix/qsa_mapped_journal_prefix_and_prefetch.rs"]
mod qsa_mapped_journal_prefix_and_prefetch;
