//! `leleka logs` and `leleka report`: reading the service's own logs back, and bundling the facts a person needs to attach to feedback.
//!
//! The logs are the files `STATE/logs/{leleka,engine,gateway,api,requests}.log` (+ the rotated generations `.1`..`.N`), written by
//! the processes as one JSON object per line (`leleka-obs`). A line that is not JSON (an engine start-up line, a library message,
//! a line of an older build) is kept as free text of its source. Nothing here writes to the logs, contacts a network or
//! sends anything: `report` produces one local file, and only when asked to with `--yes`.
use crate::cli::UpOptions;
use leleka_obs::{Level, format_utc_ms, now_ms, parse_duration_ms, parse_utc_ms, redact};
use serde_json::{Map, Value, json};
use std::{
    collections::VecDeque,
    io::{BufRead, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

/// The log sources, in the order `leleka logs` lists them.
pub const SOURCES: [&str; 5] = ["leleka", "engine", "gateway", "api", "requests"];
/// Never read more than this from the end of one file for a plain tail (a request search reads the whole file).
const TAIL_SCAN_BYTES: u64 = 8 << 20;
/// A request record is ~0.6 KB: this many bytes of `requests.log` hold several thousand of them.
const RECORDS_SCAN_BYTES: u64 = 6 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub ts_ms: Option<u64>,
    pub level: Level,
    pub comp: String,
    pub ev: String,
    pub fields: Map<String, Value>,
    pub raw: String,
    pub source: String,
}

#[derive(Clone, Debug)]
pub struct Filter {
    pub since_ms: Option<u64>,
    pub min_level: Level,
    pub component: Option<String>,
    pub source: Option<String>,
    /// A request id or a prefix of one (at least 6 characters).
    pub request: Option<String>,
    pub tail: usize,
}

// ---------------------------------------------------------------------------------------------------------------
// leleka logs

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LogsArgs {
    pub tail: Option<usize>,
    pub since: Option<String>,
    pub level: Option<String>,
    pub component: Option<String>,
    pub source: Option<String>,
    pub request: Option<String>,
    pub follow: bool,
}

// ---------------------------------------------------------------------------------------------------------------
// leleka report

#[derive(Clone, Debug, PartialEq)]
pub struct ReportArgs {
    /// Where to write; `-` for standard output. Default: `STATE/reports/leleka-report-<UTC>.json`.
    pub out: Option<String>,
    /// Request records to include.
    pub last: usize,
    /// The explicit opt-in. Without it `report` only shows what it would contain.
    pub yes: bool,
}

/// Everything that makes a report, gathered without contacting any network service.
pub struct ReportInputs {
    pub now_ms: u64,
    pub version: String,
    pub config: Option<Value>,
    pub expert_tier: Option<Value>,
    pub host: Value,
    pub service: Option<Value>,
    pub recent: Vec<Value>,
    pub warnings: Vec<Entry>,
    pub log_files: Vec<(String, u64)>,
}

#[cfg(test)]
mod tests;

mod legacy_level_fn;
#[allow(unused_imports)]
pub use legacy_level_fn::for_each_line;
#[allow(unused_imports)]
pub use legacy_level_fn::generations;
#[allow(unused_imports)]
use legacy_level_fn::legacy_level;
#[allow(unused_imports)]
pub use legacy_level_fn::parse_line;
#[allow(unused_imports)]
pub use legacy_level_fn::render_entry;
#[allow(unused_imports)]
pub use legacy_level_fn::sources_in;
mod collect_fn;
#[allow(unused_imports)]
pub use collect_fn::collect;
#[allow(unused_imports)]
pub use collect_fn::join_requests;
#[allow(unused_imports)]
use collect_fn::merge_fields;
#[allow(unused_imports)]
use collect_fn::number_list;
#[allow(unused_imports)]
pub use collect_fn::parse_since;
#[allow(unused_imports)]
use collect_fn::percentile;
#[allow(unused_imports)]
pub use collect_fn::recent_requests;
#[allow(unused_imports)]
pub use collect_fn::recent_requests_line;
#[allow(unused_imports)]
pub use collect_fn::summarize;
mod filter_from_fn;
#[allow(unused_imports)]
pub use filter_from_fn::build_report;
#[allow(unused_imports)]
pub use filter_from_fn::filter_from;
#[allow(unused_imports)]
use filter_from_fn::follow;
#[allow(unused_imports)]
use filter_from_fn::print_entries;
#[allow(unused_imports)]
pub use filter_from_fn::run_logs;
#[allow(unused_imports)]
pub use filter_from_fn::sanitize;
mod host_facts_fn;
#[allow(unused_imports)]
pub use host_facts_fn::gather_report;
#[allow(unused_imports)]
use host_facts_fn::host_facts;
#[allow(unused_imports)]
use host_facts_fn::install_summary;
#[allow(unused_imports)]
use host_facts_fn::register_local_secrets;
#[allow(unused_imports)]
pub use host_facts_fn::run_report;
#[allow(unused_imports)]
use host_facts_fn::service_summary;
#[allow(unused_imports)]
use host_facts_fn::write_report;
