//! Groups the submodules `qsa_window_prelude_rows`, `qsa_window_query_key_paths`, `qsa_window_select_and_attend`.
//! Split out of `qsa` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "qsa_window/qsa_window_prelude_rows.rs"]
mod qsa_window_prelude_rows;
#[path = "qsa_window/qsa_window_query_key_paths.rs"]
mod qsa_window_query_key_paths;
#[path = "qsa_window/qsa_window_select_and_attend.rs"]
mod qsa_window_select_and_attend;
