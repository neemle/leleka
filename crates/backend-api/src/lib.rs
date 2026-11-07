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

mod max_output_tokens_types;
#[allow(unused_imports)]
pub use max_output_tokens_types::BACKEND_API_VERSION;
#[allow(unused_imports)]
pub use max_output_tokens_types::Backend;
#[allow(unused_imports)]
pub use max_output_tokens_types::BackendCapabilities;
#[allow(unused_imports)]
pub use max_output_tokens_types::BackendError;
#[allow(unused_imports)]
pub use max_output_tokens_types::BackendIdentity;
#[allow(unused_imports)]
pub use max_output_tokens_types::ContractError;
#[allow(unused_imports)]
pub use max_output_tokens_types::ErrorCode;
#[allow(unused_imports)]
pub use max_output_tokens_types::FinishReason;
#[allow(unused_imports)]
pub use max_output_tokens_types::GenerationEvent;
#[allow(unused_imports)]
pub use max_output_tokens_types::GenerationRequest;
#[allow(unused_imports)]
pub use max_output_tokens_types::GenerationSink;
#[allow(unused_imports)]
pub use max_output_tokens_types::GenerationTerminal;
#[allow(unused_imports)]
pub use max_output_tokens_types::LoadedModel;
#[allow(unused_imports)]
pub use max_output_tokens_types::MAX_OUTPUT_TOKENS;
#[allow(unused_imports)]
pub use max_output_tokens_types::ModelDescriptor;
#[allow(unused_imports)]
pub use max_output_tokens_types::RuntimeConfig;
#[allow(unused_imports)]
pub use max_output_tokens_types::SamplingOptions;
#[allow(unused_imports)]
pub use max_output_tokens_types::SupportedModelTuple;
#[allow(unused_imports)]
pub use max_output_tokens_types::Usage;
mod event_sender_types;
#[allow(unused_imports)]
use event_sender_types::EventSender;
#[allow(unused_imports)]
pub use event_sender_types::GenerationStream;
#[allow(unused_imports)]
pub use event_sender_types::StreamError;

mod impl_backendidentity;
