//! What the model produced, as the response builder takes it: output items and token usage.

use serde::Deserialize;

#[derive(Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputItem {
    Reasoning {
        deltas: Vec<String>,
        complete: bool,
    },
    Text {
        deltas: Vec<String>,
    },
    FunctionCall {
        name: String,
        call_id: String,
        argument_deltas: Vec<String>,
    },
}

#[derive(Clone, Copy, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cached_tokens: u64,
}
