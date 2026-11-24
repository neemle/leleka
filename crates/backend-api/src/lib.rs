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
pub use backend_contract::BACKEND_API_VERSION;
pub use backend_contract::Backend;
pub use backend_contract::BackendCapabilities;
pub use backend_contract::BackendError;
pub use backend_contract::BackendIdentity;
pub use backend_contract::ContractError;
pub use backend_contract::ErrorCode;
pub use backend_contract::FinishReason;
pub use backend_contract::GenerationEvent;
pub use backend_contract::GenerationRequest;
pub use backend_contract::GenerationSink;
pub use backend_contract::GenerationTerminal;
pub use backend_contract::LoadedModel;
pub use backend_contract::MAX_OUTPUT_TOKENS;
pub use backend_contract::ModelDescriptor;
pub use backend_contract::RuntimeConfig;
pub use backend_contract::SamplingOptions;
pub use backend_contract::SupportedModelTuple;
pub use backend_contract::Usage;
mod generation_stream;
use generation_stream::EventSender;
pub use generation_stream::GenerationStream;
pub use generation_stream::StreamError;

mod contract_rules;
