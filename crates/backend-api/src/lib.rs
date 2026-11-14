//! Versioned, runtime-independent contract between Leleka and inference backends.
//!
//! This crate deliberately contains no CUDA, model loader, Strata, or Python
//! dependency. It defines the boundary those implementations must satisfy.

use std::fmt;
use std::sync::mpsc::{self, Receiver, RecvError, SendError, Sender, SyncSender, TrySendError};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

mod load_mode;
mod recent_ids;
#[cfg(feature = "scripted")]
pub mod scripted;
pub use load_mode::{InferenceMode, KarExpertLoad, KarPrefillMode, LOAD_CONFIG_VERSION};
pub use recent_ids::{DEFAULT_RECENT_IDS, RecentIds};

#[cfg(test)]
mod tests;

mod backend_contract;
#[allow(unused_imports)]
pub use backend_contract::BACKEND_API_VERSION;
#[allow(unused_imports)]
pub use backend_contract::Backend;
#[allow(unused_imports)]
pub use backend_contract::BackendCapabilities;
#[allow(unused_imports)]
pub use backend_contract::BackendError;
#[allow(unused_imports)]
pub use backend_contract::BackendIdentity;
#[allow(unused_imports)]
pub use backend_contract::ContractError;
#[allow(unused_imports)]
pub use backend_contract::ErrorCode;
#[allow(unused_imports)]
pub use backend_contract::FinishReason;
#[allow(unused_imports)]
pub use backend_contract::GenerationEvent;
#[allow(unused_imports)]
pub use backend_contract::GenerationRequest;
#[allow(unused_imports)]
pub use backend_contract::GenerationSink;
#[allow(unused_imports)]
pub use backend_contract::GenerationTerminal;
#[allow(unused_imports)]
pub use backend_contract::LoadedModel;
#[allow(unused_imports)]
pub use backend_contract::MAX_OUTPUT_TOKENS;
#[allow(unused_imports)]
pub use backend_contract::ModelDescriptor;
#[allow(unused_imports)]
pub use backend_contract::RuntimeConfig;
#[allow(unused_imports)]
pub use backend_contract::SamplingOptions;
#[allow(unused_imports)]
pub use backend_contract::SupportedModelTuple;
#[allow(unused_imports)]
pub use backend_contract::Usage;
mod generation_stream;
#[allow(unused_imports)]
use generation_stream::EventSender;
#[allow(unused_imports)]
pub use generation_stream::GenerationStream;
#[allow(unused_imports)]
pub use generation_stream::StreamError;

mod backend_identity;
