//! Model-free GPU preflight of `OriginalServeStack::open` / `serve()` (bring-up debugging).
//!
//! Every test builds device objects the serve path constructs WITHOUT needing model weights, one per step, and
//! prints `PREFLIGHT <step> ok|ERR: <driver error>` (no panic on the first refusal, so one run reports every
//! trap). A pin mismatch on a sealed asset only shows when the owning object is first constructed, which is what
//! these steps do. Nothing here is a numerical check; no model, shard, capture or credential is read.
//!
//! Run (one thread, or the process-wide GPU lock below serializes them anyway):
//!   cargo test --locked --release -p leleka-cuda-driver --features cuda-driver --test original_serve_preflight_probe \
//!     -- --ignored --nocapture --test-threads=1
//!
//! Environment overrides (all optional):
//!   PROBE_BUDGET_GIB       context budget in GiB                            (default 6)
//!   PROBE_CAPACITY         prompt chunk capacity of the prefill arena       (default 1024)
//!   PROBE_VERIFY_MAX_T     verifier window width (`settings.max_t` = SPEC+2)  (default 6)
//!   PROBE_MTP_MAX_T        MTP `max_t` = `settings.mtp_load_t()` = verify width     (default 6)
//!                          (4 reproduces the T=6 draft failure)
//!   PROBE_MAX_T            max_t of the lazy-constructor sweep               (default 8)
//!   PROBE_CELLS            serving cell count `max_cells`                   (default 262144, the trained context)
//!   PROBE_GU_MAX/DOWN_MAX/MAX_BLOB   per-expert byte sizes the arena is carved from
//!                          (defaults: IQ3_S gate+up 1408000, IQ4_NL down 921600, blob 2329600)
//!   PROBE_HEAD_KIND        ggml type id of the native output head           (default 14, Q6_K)
//!   PROBE_VOCAB            vocabulary                                       (default 248320)
use leleka_cuda_driver::*;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

macro_rules! step {
    ($name:expr, $e:expr) => {{
        match $e {
            Ok(v) => {
                eprintln!("PREFLIGHT {} ok", $name);
                Some(v)
            }
            Err(e) => {
                eprintln!("PREFLIGHT {} ERR: {e:?}", $name);
                None
            }
        }
    }};
}

macro_rules! need {
    ($name:expr, $e:expr) => {
        match step!($name, $e) {
            Some(v) => v,
            None => return,
        }
    };
}

#[path = "original_serve_preflight_probe/preflight_00_sealed_asset_report.rs"]
mod preflight_00_sealed_asset_report;

#[path = "original_serve_preflight_probe/synthetic_mtp_owner.rs"]
mod synthetic_mtp_owner;
#[allow(unused_imports)]
use synthetic_mtp_owner::budget;
#[allow(unused_imports)]
use synthetic_mtp_owner::embed_row_bytes;
#[allow(unused_imports)]
use synthetic_mtp_owner::env_list;
#[allow(unused_imports)]
use synthetic_mtp_owner::env_usize;
#[allow(unused_imports)]
use synthetic_mtp_owner::geometry;
#[allow(unused_imports)]
use synthetic_mtp_owner::layout_options;
#[allow(unused_imports)]
use synthetic_mtp_owner::{MtpShape, synthetic_mtp};
#[path = "original_serve_preflight_probe/synthetic_verifier.rs"]
mod synthetic_verifier;
#[allow(unused_imports)]
use synthetic_verifier::{Drafting, Sizes, synthetic_verifier};
