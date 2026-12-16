//! The Responses request as the gateway reads it: the wire type, the sampling view of it, the tool-choice rules and
//! the server defaults that fill what the client left out.

use leleka_serving_policy::shared::{MergedDefaults, SharedDefaults};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateRequest {
    pub model: String,
    pub input: Value,
    #[serde(default)]
    pub stream: bool,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub previous_response_id: Option<String>,
    pub parallel_tool_calls: Option<bool>,
    pub reasoning: Option<Value>,
    pub text: Option<TextOptions>,
    #[serde(default)]
    pub tools: Vec<Value>,
    pub tool_choice: Option<Value>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    /// Original-server sampling extensions (top level, like `serve/server.py`): see `sampling`.
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub penalty_last_n: Option<i64>,
    pub seed: Option<u64>,
    pub engine_tune: Option<crate::sampling::Tune>,
    pub experimental_speed_projection: Option<bool>,
    pub reasoning_budget_tokens: Option<Value>,
    pub truncation: Option<String>,
    pub metadata: Option<Map<String, Value>>,
    pub store: Option<bool>,
    #[serde(default)]
    pub include: Vec<String>,
    pub prompt_cache_key: Option<String>,
    pub client_metadata: Option<HashMap<String, String>>,
    /// Hosted-service routing hints Codex may send. They select nothing on a local single-model
    /// server: validated, accepted, and not forwarded to the model.
    pub service_tier: Option<String>,
    pub user: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TextOptions {
    /// Absent means plain text (Codex sends `text: {"verbosity": ...}` with no format).
    #[serde(default)]
    pub format: TextFormat,
    /// A GPT-5 style hint (`low`, `medium`, `high`); the Qwen template has no such control, so it is
    /// accepted and has no effect.
    #[serde(default, skip_serializing)]
    pub verbosity: Option<String>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TextFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        strict: Option<bool>,
    },
}

impl CreateRequest {
    /// The request's sampling fields as the Original's serving layer reads them.
    pub fn sampling(&self) -> leleka_sampler_ref::RequestSampling {
        leleka_sampler_ref::RequestSampling {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            penalty_last_n: self.penalty_last_n,
            seed: self.seed,
        }
    }

    /// Fill what the request left out from the server defaults: the config's `sampling` block,
    /// then the shared Chat settings (`{**config, **shared}`, request fields win, an explicit
    /// `temperature: 0` stays greedy), the shared `max_tokens`, and the shared reasoning effort.
    pub fn apply_defaults(&mut self, merged: &MergedDefaults, shared: &SharedDefaults) {
        let effective =
            leleka_sampler_ref::RequestSampling::overlay(&merged.sampling, &self.sampling());
        self.temperature = effective.temperature;
        self.top_p = effective.top_p;
        self.top_k = effective.top_k;
        self.min_p = effective.min_p;
        self.repetition_penalty = effective.repetition_penalty;
        self.frequency_penalty = effective.frequency_penalty;
        self.presence_penalty = effective.presence_penalty;
        self.penalty_last_n = effective.penalty_last_n;
        self.seed = effective.seed;
        self.experimental_speed_projection = self
            .experimental_speed_projection
            .or(merged.experimental_speed_projection);
        if self.max_output_tokens.is_none()
            && let Some(limit) = shared.max_tokens
        {
            self.max_output_tokens = Some(limit.min(u64::from(u32::MAX)) as u32);
        }
        if self.reasoning.is_none()
            && let Some(effort) = &shared.reasoning_effort
        {
            self.reasoning = Some(json!({"effort": effort}));
        }
    }

    pub fn forced_tool(&self) -> Option<&str> {
        self.tool_choice
            .as_ref()
            .filter(|choice| choice["type"] == "function" || choice["type"] == "custom")?
            .get("name")?
            .as_str()
    }

    pub fn allowed_tools(&self) -> Option<&Vec<Value>> {
        self.tool_choice
            .as_ref()
            .filter(|choice| choice["type"] == "allowed_tools")?
            .get("tools")?
            .as_array()
    }

    pub fn declared_selector(&self, choice: &Value) -> bool {
        choice.as_object().is_some_and(|fields| fields.len() == 2)
            && (choice["type"] == "function" || choice["type"] == "custom")
            && choice["name"].is_string()
            && self
                .tools
                .iter()
                .any(|tool| tool["type"] == choice["type"] && tool["name"] == choice["name"])
    }

    pub fn validate_tool_name(&self, name: &str) -> Result<(), String> {
        if self.forced_tool().is_some_and(|forced| forced != name) {
            return Err("generated tool does not match forced tool choice".into());
        }
        if self
            .allowed_tools()
            .is_some_and(|allowed| !allowed.iter().any(|tool| tool["name"] == name))
        {
            return Err("generated tool is not in allowed_tools".into());
        }
        Ok(())
    }

    pub fn tools_required(&self) -> bool {
        self.tool_choice.as_ref().is_some_and(|choice| {
            choice == "required"
                || (choice["type"] == "allowed_tools" && choice["mode"] == "required")
        }) || self.forced_tool().is_some()
    }

    pub fn tools_disabled(&self) -> bool {
        self.tool_choice
            .as_ref()
            .is_some_and(|choice| choice == "none")
    }

    pub fn validate_tool_count(&self, count: usize) -> Result<(), String> {
        if self.tools_disabled() && count > 0 {
            return Err("tool_choice none forbids tool calls".into());
        }
        if self.parallel_tool_calls == Some(false) && count > 1 {
            return Err("parallel_tool_calls false permits at most one tool call".into());
        }
        if self.forced_tool().is_some() && count > 1 {
            return Err("forced tool choice permits exactly one tool call".into());
        }
        Ok(())
    }
}
