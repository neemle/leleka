use axum::{
    Json,
    extract::{Path, Query, RawQuery, State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event as SseEvent, Sse},
    },
};
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    convert::Infallible,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::{RwLock, mpsc, oneshot};

use crate::{
    app::AppState,
    codec::{Family, TextCodec, decode_all},
    prompt::{self, Effort, Message, Part, Role},
    response_tools::Catalog,
    tokenizer::{LiteralMarks, Tokenizer},
    tool_output::{self, Incremental, Segment},
    wire::{Event, Finish, Generate},
    worker::{GenerationCommand, GenerationResult, WorkerState},
};

static NEXT_RESPONSE_ID: AtomicU64 = AtomicU64::new(0);
/// EXPERIMENTAL `tool_call_recovery` (config key or `STRATA_TOOL_CALL_RECOVERY`): off unless `main` turns it on at start.
static TOOL_CALL_RECOVERY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn the experimental recovery of drifted tool-call forms on or off for the rest of the process.
pub fn set_tool_call_recovery(on: bool) {
    TOOL_CALL_RECOVERY.store(on, Ordering::Relaxed);
}

/// How tool calls are read: `natural_stop` as the generation ended, recovery as configured.
fn tool_options(natural_stop: bool) -> tool_output::Options {
    tool_output::Options {
        natural_stop,
        recovery: TOOL_CALL_RECOVERY.load(Ordering::Relaxed),
    }
}

mod harmony_prompt;
pub use harmony_prompt::{PromptDate, set_prompt_date};
const MAX_STORED_RESPONSES: usize = 64;
const MAX_HISTORY_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Default)]
pub struct ResponseHistory {
    entries: HashMap<String, Arc<StoredResponse>>,
    order: VecDeque<String>,
    bytes: usize,
    store: Option<Arc<crate::history_store::Store>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredResponse {
    model: String,
    transcript: Vec<Value>,
    input_len: usize,
    response: Value,
    bytes: usize,
}

impl ResponseHistory {
    /// Call before worker acquisition/start. Payloads are never included in errors.
    pub fn open(directory: Option<&std::path::Path>) -> Result<Self, &'static str> {
        let Some(directory) = directory else {
            return Ok(Self::default());
        };
        let store = Arc::new(crate::history_store::Store::open(directory)?);
        let mut history = Self::default();
        if let Some(bytes) = store.read()? {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Snapshot {
                schema: u32,
                sha256: String,
                entries: Vec<StoredResponse>,
            }
            let snapshot: Snapshot =
                serde_json::from_slice(&bytes).map_err(|_| "invalid history snapshot")?;
            if snapshot.schema != 1 || snapshot.entries.len() > MAX_STORED_RESPONSES {
                return Err("unsupported history snapshot schema or entry count");
            }
            use sha2::Digest;
            let encoded =
                serde_json::to_vec(&snapshot.entries).map_err(|_| "invalid history snapshot")?;
            if hex::encode(sha2::Sha256::digest(&encoded)) != snapshot.sha256 {
                return Err("history snapshot checksum mismatch");
            }
            drop(encoded);
            for entry in snapshot.entries {
                let id = entry.response["id"]
                    .as_str()
                    .ok_or("invalid stored response ID")?;
                if !id.starts_with("resp_")
                    || id.len() > 180
                    || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    || entry.model.is_empty()
                    || entry.model.len() > 180
                    || entry.input_len > entry.transcript.len()
                    || entry.response["object"] != "response"
                    || !matches!(
                        entry.response["status"].as_str(),
                        Some("completed" | "incomplete")
                    )
                {
                    return Err("invalid stored response metadata");
                }
                let input = Value::Array(entry.transcript[..entry.input_len].to_vec());
                if !input.as_array().unwrap().iter().all(Value::is_object) {
                    return Err("invalid stored response input");
                }
                // Rebuild and compare, never trust persisted size or transcript bounds.
                let count = history.entries.len();
                history.insert(id, &entry.model, &input, &entry.response)?;
                let rebuilt = &history.entries[id];
                if history.entries.len() != count + 1
                    || rebuilt.bytes != entry.bytes
                    || rebuilt.transcript != entry.transcript
                {
                    return Err("inconsistent or oversized history snapshot");
                }
            }
        }
        history.store = Some(store);
        Ok(history)
    }

    fn persist(&self) -> Result<(), &'static str> {
        if let Some(store) = &self.store {
            #[derive(Serialize)]
            struct Snapshot<'a> {
                schema: u32,
                sha256: String,
                entries: Vec<&'a StoredResponse>,
            }
            use sha2::Digest;
            let entries: Vec<_> = self
                .order
                .iter()
                .map(|id| self.entries[id].as_ref())
                .collect();
            let encoded =
                serde_json::to_vec(&entries).map_err(|_| "cannot encode history snapshot")?;
            let sha256 = hex::encode(sha2::Sha256::digest(&encoded));
            drop(encoded);
            let snapshot = Snapshot {
                schema: 1,
                sha256,
                entries,
            };
            let bytes =
                serde_json::to_vec(&snapshot).map_err(|_| "cannot encode history snapshot")?;
            store.write(&bytes)?;
        }
        Ok(())
    }

    fn get(&self, id: &str, model: &str) -> Option<&[Value]> {
        let response = self.entries.get(id)?;
        (response.model == model).then_some(response.transcript.as_slice())
    }

    fn insert(
        &mut self,
        id: &str,
        model: &str,
        input: &Value,
        response: &Value,
    ) -> Result<(), &'static str> {
        if self.store.is_none() {
            return self.insert_with_limit(id, model, input, response, MAX_HISTORY_BYTES);
        }
        let mut candidate = self.clone();
        candidate.insert_with_limit(id, model, input, response, MAX_HISTORY_BYTES)?;
        candidate.persist()?;
        *self = candidate;
        Ok(())
    }

    fn insert_with_limit(
        &mut self,
        id: &str,
        model: &str,
        input: &Value,
        response: &Value,
        limit: usize,
    ) -> Result<(), &'static str> {
        if response["id"] != id || response["model"] != model {
            return Err("stored response identity mismatch");
        }
        let mut transcript = Vec::new();
        append_input(&mut transcript, input);
        let input_len = transcript.len();
        if let Some(items) = response["output"].as_array() {
            transcript.extend(items.iter().cloned());
        }
        let bytes = serde_json::to_vec(&transcript)
            .map_err(|_| "response transcript cannot be serialized")?
            .len()
            .checked_add(
                serde_json::to_vec(response)
                    .map_err(|_| "response cannot be serialized")?
                    .len(),
            )
            .ok_or("response storage size overflow")?;
        if bytes > limit {
            return Err("response and transcript exceed the in-memory history limit");
        }
        if self.entries.contains_key(id) {
            return Err("response ID already exists in history");
        }
        while self.entries.len() >= MAX_STORED_RESPONSES || self.bytes.saturating_add(bytes) > limit
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.bytes -= removed.bytes;
            }
        }
        self.bytes += bytes;
        self.order.push_back(id.to_owned());
        self.entries.insert(
            id.to_owned(),
            Arc::new(StoredResponse {
                model: model.to_owned(),
                transcript,
                input_len,
                response: response.clone(),
                bytes,
            }),
        );
        Ok(())
    }

    fn delete_committed(&mut self, id: &str) -> Result<bool, &'static str> {
        let mut candidate = self.clone();
        if !candidate.remove(id) {
            return Ok(false);
        }
        candidate.persist()?;
        *self = candidate;
        Ok(true)
    }

    fn remove(&mut self, id: &str) -> bool {
        let Some(removed) = self.entries.remove(id) else {
            return false;
        };
        self.bytes -= removed.bytes;
        self.order.retain(|entry| entry != id);
        true
    }
}

async fn store_response(
    history: &Arc<RwLock<ResponseHistory>>,
    id: &str,
    model: &str,
    input: &Value,
    response: &Value,
) -> Result<(), &'static str> {
    let mut guard = history.clone().write_owned().await;
    if guard.store.is_none() {
        return guard.insert(id, model, input, response);
    }
    let (id, model, input, response) = (
        id.to_owned(),
        model.to_owned(),
        input.clone(),
        response.clone(),
    );
    tokio::task::spawn_blocking(move || guard.insert(&id, &model, &input, &response))
        .await
        .map_err(|_| "history storage task failed")?
}

fn resource_not_found() -> Response {
    api_error(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "response_not_found",
        Some("response_id"),
        "the stored response is unavailable",
    )
}

fn resource_query_error(query: Option<String>) -> Option<Response> {
    query.filter(|value| !value.is_empty()).map(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "unsupported_query",
            None,
            "stored response query options and stream resumption are not supported",
        )
    })
}

pub async fn retrieve(
    State(state): State<AppState>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Response {
    if let Some(error) = resource_query_error(query) {
        return error;
    }
    let history = state.response_history.read().await;
    let Some(entry) = history.entries.get(&id) else {
        return resource_not_found();
    };
    let response = entry.response.clone();
    drop(history);
    Json(response).into_response()
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct InputItemsQuery {
    after: Option<String>,
    limit: Option<usize>,
    order: Option<String>,
}

impl InputItemsQuery {
    fn parse(query: Option<&str>) -> Result<Self, &'static str> {
        let uri = format!("/?{}", query.unwrap_or(""))
            .parse::<axum::http::Uri>()
            .map_err(|_| "invalid input-items query")?;
        let Query(options) = Query::<Self>::try_from_uri(&uri)
            .map_err(|_| "only single after, limit and order query parameters are supported")?;
        if options.limit.is_some_and(|n| !(1..=100).contains(&n))
            || options
                .order
                .as_deref()
                .is_some_and(|s| s != "asc" && s != "desc")
            || options
                .after
                .as_ref()
                .is_some_and(|s| s.is_empty() || s.len() > 256)
        {
            return Err("limit must be 1..100, order asc|desc and after a nonempty item ID");
        }
        Ok(options)
    }
}

impl StoredResponse {
    fn input_page(&self, id: &str, options: &InputItemsQuery) -> Result<Value, &'static str> {
        let descending = options.order.as_deref().unwrap_or("desc") == "desc";
        let prefix = format!("input_{id}_");
        let start = match options.after.as_deref() {
            None => 0,
            Some(cursor) => {
                let index = cursor
                    .strip_prefix(&prefix)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|i| *i < self.input_len && format!("{prefix}{i}") == cursor)
                    .ok_or("after does not identify an input item of this response")?;
                if descending {
                    self.input_len - index
                } else {
                    index + 1
                }
            }
        };
        let limit = options.limit.unwrap_or(20);
        let count = self.input_len.saturating_sub(start).min(limit);
        let mut data = Vec::with_capacity(count);
        for position in start..start + count {
            let index = if descending {
                self.input_len - 1 - position
            } else {
                position
            };
            // Project rather than mutate the transcript used for prompt replay.
            // IDs identify occurrences in this response, so repeated client IDs
            // cannot make a pagination cursor ambiguous. call_id stays intact.
            let mut item = self.transcript[index].clone();
            item.as_object_mut()
                .ok_or("stored input item is not an object")?
                .insert("id".into(), json!(format!("{prefix}{index}")));
            if item.get("role").is_some()
                && (item.get("type").is_none() || item["type"] == "message")
            {
                item["type"] = json!("message");
                if let Some(text) = item["content"].as_str() {
                    item["content"] = if item["role"] == "assistant" {
                        json!([{"type":"output_text","text":text,"annotations":[]}])
                    } else {
                        json!([{"type":"input_text","text":text}])
                    };
                }
                let assistant = item["role"] == "assistant";
                if let Some(parts) = item["content"].as_array_mut() {
                    for part in parts {
                        if part["type"] == "input_text" || part["type"] == "output_text" {
                            part["type"] = json!(if assistant {
                                "output_text"
                            } else {
                                "input_text"
                            });
                            if assistant && part.get("annotations").is_none() {
                                part["annotations"] = json!([]);
                            }
                        }
                    }
                }
                if item.get("status").is_none() {
                    item["status"] = json!("completed");
                }
            }
            data.push(item);
        }
        Ok(
            json!({"object":"list", "first_id":data.first().map(|item| &item["id"]),
            "last_id":data.last().map(|item| &item["id"]),
            "has_more":self.input_len.saturating_sub(start) > count,"data":data}),
        )
    }
}

pub async fn input_items(
    State(state): State<AppState>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Response {
    let invalid = |message| {
        api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_input_items_query",
            None,
            message,
        )
    };
    let options = match InputItemsQuery::parse(query.as_deref()) {
        Ok(options) => options,
        Err(message) => return invalid(message),
    };
    let history = state.response_history.read().await;
    let Some(entry) = history.entries.get(&id) else {
        return resource_not_found();
    };
    let page = entry.input_page(&id, &options);
    drop(history);
    match page {
        Ok(page) => Json(page).into_response(),
        Err(message) => invalid(message),
    }
}

pub async fn delete(
    State(state): State<AppState>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Response {
    if let Some(error) = resource_query_error(query) {
        return error;
    }
    let mut guard = state.response_history.clone().write_owned().await;
    let target = id.clone();
    let result = tokio::task::spawn_blocking(move || guard.delete_committed(&target)).await;
    match result {
        Ok(Ok(true)) => (),
        Ok(Ok(false)) => return resource_not_found(),
        _ => {
            return api_error(
                StatusCode::INSUFFICIENT_STORAGE,
                "server_error",
                "response_storage_failed",
                None,
                "cannot commit response deletion; inspect storage and restart",
            );
        }
    }
    Json(json!({"id":id,"object":"response.deleted","deleted":true})).into_response()
}

fn append_input(transcript: &mut Vec<Value>, input: &Value) {
    if let Some(items) = input.as_array() {
        transcript.extend(items.iter().cloned());
    } else if let Some(text) = input.as_str() {
        transcript.push(json!({"role":"user","content":text}));
    }
}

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
    pub strata_tune: Option<crate::sampling::Tune>,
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
    pub fn apply_defaults(&mut self, settings: &crate::settings::Settings) {
        let merged = settings.merged();
        let shared = settings.shared();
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

    fn forced_tool(&self) -> Option<&str> {
        self.tool_choice
            .as_ref()
            .filter(|choice| choice["type"] == "function" || choice["type"] == "custom")?
            .get("name")?
            .as_str()
    }

    fn allowed_tools(&self) -> Option<&Vec<Value>> {
        self.tool_choice
            .as_ref()
            .filter(|choice| choice["type"] == "allowed_tools")?
            .get("tools")?
            .as_array()
    }

    fn declared_selector(&self, choice: &Value) -> bool {
        choice.as_object().is_some_and(|fields| fields.len() == 2)
            && (choice["type"] == "function" || choice["type"] == "custom")
            && choice["name"].is_string()
            && self
                .tools
                .iter()
                .any(|tool| tool["type"] == choice["type"] && tool["name"] == choice["name"])
    }

    fn validate_tool_name(&self, name: &str) -> Result<(), String> {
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

    fn tools_required(&self) -> bool {
        self.tool_choice.as_ref().is_some_and(|choice| {
            choice == "required"
                || (choice["type"] == "allowed_tools" && choice["mode"] == "required")
        }) || self.forced_tool().is_some()
    }

    fn tools_disabled(&self) -> bool {
        self.tool_choice
            .as_ref()
            .is_some_and(|choice| choice == "none")
    }

    fn validate_tool_count(&self, count: usize) -> Result<(), String> {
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

    pub fn validate(&self) -> Result<(), (&'static str, &'static str)> {
        if self.model.trim().is_empty() {
            return Err(("model", "model must be a nonempty string"));
        }
        if !self.input.is_string() && !self.input.is_array() {
            return Err(("input", "input must be a string or an array"));
        }
        if self.input.as_str().is_some_and(str::is_empty)
            || self.input.as_array().is_some_and(Vec::is_empty)
        {
            return Err(("input", "input cannot be empty"));
        }
        if self.max_output_tokens == Some(0) {
            return Err(("max_output_tokens", "max_output_tokens must be positive"));
        }
        crate::sampling::validate(&self.sampling())?;
        if let Some(tune) = &self.strata_tune {
            crate::sampling::validate_tune(tune)?;
        }
        if leleka_serving_policy::reasoning::parse_budget(
            self.reasoning_budget_tokens.as_ref(),
            None,
        )
        .is_err()
        {
            return Err((
                "reasoning_budget_tokens",
                "reasoning_budget_tokens must be a whole number of tokens (0: no budget)",
            ));
        }
        if let Some(TextOptions {
            format: TextFormat::JsonSchema { name, schema, .. },
            ..
        }) = &self.text
            && (name.is_empty() || schema.get("type").and_then(Value::as_str) != Some("object"))
        {
            return Err((
                "text.format",
                "json_schema needs a name and a root schema of type object",
            ));
        }
        if let Some(TextOptions {
            format: TextFormat::JsonSchema { schema, .. },
            ..
        }) = &self.text
        {
            if reject_remote_refs(schema).is_err() {
                return Err((
                    "text.format",
                    "schema cannot use external $ref/$dynamicRef/$recursiveRef",
                ));
            }
            if jsonschema::validator_for(schema).is_err() {
                return Err(("text.format", "json_schema needs a valid local schema"));
            }
        }
        reasoning_effort(self)?;
        if self
            .service_tier
            .as_deref()
            .is_some_and(|tier| !matches!(tier, "auto" | "default" | "flex" | "priority" | "scale"))
        {
            return Err(("service_tier", "unsupported service tier"));
        }
        if self
            .text
            .as_ref()
            .and_then(|text| text.verbosity.as_deref())
            .is_some_and(|level| !matches!(level, "low" | "medium" | "high"))
        {
            return Err(("text.verbosity", "use low, medium or high"));
        }
        if self.user.as_ref().is_some_and(|user| user.len() > 512) {
            return Err(("user", "user exceeds 512 bytes"));
        }
        if self
            .include
            .iter()
            .any(|field| field != "reasoning.encrypted_content")
        {
            return Err(("include", "unsupported optional response field"));
        }
        if self
            .prompt_cache_key
            .as_ref()
            .is_some_and(|key| key.len() > 512)
        {
            return Err(("prompt_cache_key", "cache key exceeds 512 bytes"));
        }
        let catalog = Catalog::new(&self.tools).map_err(|message| ("tools", message))?;
        if self.tools_required() && catalog.flat.is_empty() {
            return Err((
                "tool_choice",
                "required tool choice needs at least one callable tool",
            ));
        }
        if let Some(choice) = &self.tool_choice
            && (choice["type"] == "function" || choice["type"] == "custom")
            && !self.declared_selector(choice)
        {
            return Err((
                "tool_choice",
                "forced tool needs only type and the name of a declared top-level tool of the same type",
            ));
        }
        if let Some(choice) = &self.tool_choice
            && choice["type"] == "allowed_tools"
        {
            let allowed = self
                .allowed_tools()
                .ok_or(("tool_choice", "allowed_tools needs a tools array"))?;
            if choice.as_object().is_none_or(|fields| fields.len() != 3)
                || (choice["mode"] != "auto" && choice["mode"] != "required")
                || (choice["mode"] == "required" && allowed.is_empty())
            {
                return Err((
                    "tool_choice",
                    "allowed_tools needs only type, mode auto|required and tools; required needs at least one tool",
                ));
            }
            let mut seen = HashSet::new();
            for selector in allowed {
                if !self.declared_selector(selector) || !seen.insert(selector["name"].as_str()) {
                    return Err((
                        "tool_choice",
                        "allowed_tools needs unique declared top-level function/custom type and name selectors",
                    ));
                }
            }
        }
        let mut names = HashSet::new();
        for tool in &catalog.flat {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                return Err(("tools", "only named function tools are supported"));
            };
            if tool.get("type").and_then(Value::as_str) != Some("function")
                || name.is_empty()
                || name.len() > 64
                || !name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
                || !names.insert(name)
            {
                return Err((
                    "tools",
                    "function names must be unique ASCII letters, digits, hyphens or underscores (up to 64 bytes)",
                ));
            }
            if let Some(parameters) = tool.get("parameters")
                && !tool_schema_accepted(parameters)
            {
                return Err((
                    "tools",
                    "function parameters need a local, valid object schema",
                ));
            }
        }
        Ok(())
    }
}

/// `Json<Value>` with the body read and parse timed as the stage `http_body_json`; same rejections.
pub struct TracedJson(pub Json<Value>);

impl<S: Send + Sync> axum::extract::FromRequest<S> for TracedJson {
    type Rejection = JsonRejection;

    async fn from_request(
        request: axum::extract::Request,
        state: &S,
    ) -> Result<Self, Self::Rejection> {
        let _span = crate::stage_trace::span("http_body_json");
        Json::<Value>::from_request(request, state).await.map(Self)
    }
}

fn parse_request(
    state: &AppState,
    body: Result<Json<Value>, JsonRejection>,
) -> Result<CreateRequest, Box<Response>> {
    let Json(body) = match body {
        Ok(body) => body,
        Err(error) => {
            return Err(Box::new(api_error(
                error.status(),
                "invalid_request_error",
                "invalid_json",
                None,
                &error.to_string(),
            )));
        }
    };
    let decode = crate::stage_trace::span("request_decode");
    let request: CreateRequest = match serde_json::from_value(body) {
        Ok(request) => request,
        Err(error) => {
            return Err(Box::new(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                None,
                &error.to_string(),
            )));
        }
    };
    drop(decode);
    let validated = crate::stage_trace::time("request_validate", || request.validate());
    if let Err((param, message)) = validated {
        return Err(Box::new(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            Some(param),
            message,
        )));
    }
    if state
        .model
        .as_ref()
        .is_some_and(|model| model != &request.model && !state.aliases.contains(&request.model))
    {
        return Err(Box::new(api_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            Some("model"),
            "the requested model is not served by this runtime",
        )));
    }
    Ok(request)
}

/// A request's prompt as the engine reads it: token ids (every image already expanded to its rows) and, with
/// pictures, the embeddings file `GENI` takes.
struct Prepared {
    token_ids: Vec<u32>,
    /// What `token_ids` is the encoding of (absent once pictures were expanded into the ids). Control-token text inside the
    /// messages is still marked (`LiteralMarks`); a consumer that tokenizes it again must use `Tokenizer::encode_marked`.
    prompt_text: Option<Arc<str>>,
    embeddings: Option<String>,
    keep: crate::vision::Keep,
}

const IMAGE_PAD: &str = "<|image_pad|>";
const VISION_START: &str = "<|vision_start|>";

fn vision_error(error: crate::vision::VisionError) -> Box<Response> {
    Box::new(match error {
        crate::vision::VisionError::Invalid(message) => api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_image",
            Some("input"),
            &message,
        ),
        crate::vision::VisionError::Failed(message) => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "vision_encoder_failed",
            None,
            &message,
        ),
    })
}

/// `Service.prepare`'s image branch: encode the pictures (in turn with the engine), then turn each
/// `<|image_pad|>` the template wrote for one into one pad per image token.
async fn expand_images(
    state: &AppState,
    tokenizer: &Tokenizer,
    ids: Vec<u32>,
    images: &[String],
) -> Result<Prepared, Box<Response>> {
    let Some(vision) = &state.vision else {
        return Err(Box::new(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "images_unsupported",
            Some("input"),
            "this server was started without the vision encoder (run setup again and choose 'vision'), so it cannot read images",
        )));
    };
    let first = |text: &str, special: bool| {
        tokenizer
            .encode(text, special)
            .map_err(|e| e.to_string())
            .and_then(|ids| {
                ids.first()
                    .copied()
                    .ok_or_else(|| format!("{text} has no token"))
            })
    };
    let internal = |message: String| {
        Box::new(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "tokenization_failed",
            None,
            &message,
        ))
    };
    let pad = first(IMAGE_PAD, true).map_err(internal)?;
    let start = first(VISION_START, true).map_err(internal)?;
    let literal = tokenizer
        .encode(IMAGE_PAD, false)
        .map_err(|e| internal(e.to_string()))?;
    // Encode only while the engine is idle: the engine and the image encoder are separate processes that must
    // not run on the GPU at the same time.
    let encoded = {
        let _turn = vision.gate.lock().await;
        let mut encoded = Vec::with_capacity(images.len());
        for source in images {
            encoded.push(vision.encode(source).await.map_err(vision_error)?);
        }
        encoded
    };
    let counts: Vec<usize> = encoded.iter().map(|image| image.tokens).collect();
    let token_ids =
        leleka_serving_policy::vision::expand_image_pads(&ids, pad, start, &literal, &counts)
            .map_err(|message| {
                Box::new(api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_prompt",
                    Some("input"),
                    &message,
                ))
            })?;
    let (path, keep) = vision.combine(&encoded).await.map_err(vision_error)?;
    Ok(Prepared {
        token_ids,
        prompt_text: None,
        embeddings: Some(path.to_string_lossy().into_owned()),
        keep,
    })
}

// Both endpoints must encode the same expanded transcript and chat template. `encode_images: false` (the token
// counters) leaves one pad per picture, as the Python server's count does: nothing is sent to the encoder.
async fn prepare_input_tokens(
    state: &AppState,
    request: &mut CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    encode_images: bool,
) -> Result<Prepared, Box<Response>> {
    if let Some(previous) = &request.previous_response_id {
        let history = state.response_history.read().await;
        let Some(saved) = history.get(previous, &request.model) else {
            return Err(Box::new(api_error(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "response_not_found",
                Some("previous_response_id"),
                "the previous response is unavailable or belongs to a different model",
            )));
        };
        let mut transcript = saved.to_vec();
        append_input(&mut transcript, &request.input);
        request.input = Value::Array(transcript);
    }
    // The Qwen path renders through the chat template with the control-token marks and may carry pictures; the
    // Harmony renderer of gpt-oss has no pictures.
    let rendered = crate::stage_trace::time("render", || match tokenizer.family() {
        Family::Qwen35 => {
            let qwen = tokenizer
                .qwen()
                .ok_or_else(|| "the Qwen family needs the Qwen tokenizer".to_owned())?;
            render_request(request, qwen.marks())
        }
        Family::GptOss => harmony_prompt::render(request).map(|prompt| (prompt, Vec::new())),
    });
    let (prompt, images) = match rendered {
        Ok(rendered) => rendered,
        Err(message) => {
            return Err(Box::new(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_prompt",
                Some("input"),
                &message,
            )));
        }
    };
    let tokenizer_for_encode = tokenizer.clone();
    let tokenize_span = crate::stage_trace::span("tokenize");
    let (token_ids, prompt) = match tokio::task::spawn_blocking(move || {
        // The one tokenization of a prompt, for generation and for counting: the template's own markers are special
        // tokens, the control-token text inside the messages (marked by `render_request`) is ordinary text.
        tokenizer_for_encode
            .encode_prompt(&prompt)
            .map(|ids| (ids, prompt))
    })
    .await
    {
        Ok(Ok(encoded)) => encoded,
        Ok(Err(message)) => {
            return Err(Box::new(api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "tokenization_failed",
                Some("input"),
                &message,
            )));
        }
        Err(error) => {
            return Err(Box::new(api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "tokenization_failed",
                None,
                &error.to_string(),
            )));
        }
    };
    drop(tokenize_span);
    if images.is_empty() || !encode_images {
        return Ok(Prepared {
            token_ids,
            prompt_text: Some(Arc::from(prompt)),
            embeddings: None,
            keep: Default::default(),
        });
    }
    let Some(qwen) = tokenizer.qwen() else {
        return Err(Box::new(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "images_unsupported",
            Some("input"),
            "this model family cannot read images",
        )));
    };
    expand_images(state, qwen, token_ids, &images).await
}

pub async fn count_input_tokens(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let mut request = match parse_request(&state, body) {
        Ok(request) => request,
        Err(error) => return *error,
    };
    if let Err((param, message)) = validate_live_subset(&request) {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "invalid_request_error",
            "unsupported_live_feature",
            Some(param),
            message,
        );
    }
    let Some(tokenizer) = &state.tokenizer else {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "server_error",
            "inference_adapter_missing",
            None,
            "configure tokenizer_dir to enable input token counting",
        );
    };
    match prepare_input_tokens(&state, &mut request, tokenizer.clone(), false).await {
        Ok(prepared) => Json(
            json!({"object": "response.input_tokens", "input_tokens": prepared.token_ids.len()}),
        )
        .into_response(),
        Err(error) => *error,
    }
}

/// Every failed generation leaves one line in the log (the message is the one the client gets: no prompt or output text).
/// With `STRATA_DEBUG_FAILED_OUTPUT=1` the generated text of a failed streaming tool turn is logged too: operator debugging
/// only, because it is model output.
fn log_generation_failure(message: &str) {
    crate::elog!("generation failed: {message}");
}

fn debug_failed_output() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_DEBUG_FAILED_OUTPUT").is_some_and(|v| v == "1"))
}

/// The engines refuse a request unless `prompt + max_new + 8 <= context`.
const CONTEXT_MARGIN_TOKENS: usize = 8;

fn queue_error(error: crate::queue::Error) -> Response {
    match error {
        crate::queue::Error::Expired => api_error(
            StatusCode::GATEWAY_TIMEOUT,
            "server_error",
            "queue_timeout",
            None,
            "request exceeded the configured queue deadline before worker claim; generation was not started",
        ),
        crate::queue::Error::Closed => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "worker_not_ready",
            None,
            "the Strata worker command queue closed before request claim",
        ),
    }
}

/// The `/v1/responses` route: [`create`] with the body read and parse timed.
pub async fn create_route(
    state: State<AppState>,
    body: Result<TracedJson, JsonRejection>,
) -> Response {
    create(state, body.map(|traced| traced.0)).await
}

pub async fn create(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let mut request = match parse_request(&state, body) {
        Ok(request) => request,
        Err(error) => return *error,
    };
    if let Err(response) = crate::server_api::ensure_loaded(&state).await {
        return *response;
    }
    if state.worker.read().await.state != WorkerState::Ready {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "worker_not_ready",
            None,
            "the Strata worker is not ready",
        );
    }
    // The engine's memory governor says the host is at its hard floor: refuse now, with Retry-After, instead of queueing
    // work that would push it into swap or the OOM killer (`docs/memory-safety.md`).
    if let Some(closed) = state.memory.closed() {
        return crate::memory_view::refusal_response(closed.retry_after_secs, &closed.reason);
    }
    let (Some(tokenizer), Some(generation)) = (&state.tokenizer, &state.generation) else {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "server_error",
            "inference_adapter_missing",
            None,
            "configure tokenizer_dir to enable the text inference preview",
        );
    };
    if let Err((param, message)) = validate_live_subset(&request) {
        return api_error(
            StatusCode::NOT_IMPLEMENTED,
            "invalid_request_error",
            "unsupported_live_feature",
            Some(param),
            message,
        );
    }
    if tokenizer.family() == Family::GptOss {
        // The gpt-oss CPU worker's `GEN` line takes temperature, top_p and seed only. An explicit request for a
        // sampler it does not have is a client error; defaults from the config or the shared settings are dropped.
        if let Some(param) = unsupported_gptoss_sampling(&request.sampling()) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_parameter",
                Some(param),
                "the gpt-oss family supports temperature, top_p and seed only",
            );
        }
    }
    request.apply_defaults(&state.settings);
    if tokenizer.family() == Family::GptOss {
        request.top_k = None;
        request.min_p = None;
        request.repetition_penalty = None;
        request.frequency_penalty = None;
        request.presence_penalty = None;
        request.penalty_last_n = None;
    }
    let Prepared {
        token_ids,
        prompt_text,
        embeddings,
        keep,
    } = match prepare_input_tokens(&state, &mut request, tokenizer.clone(), true).await {
        Ok(prepared) => prepared,
        Err(error) => return *error,
    };
    let (max_context, output_cap, text_level_engine) = {
        let worker = state.worker.read().await;
        (
            worker.max_context,
            worker.output_cap.unwrap_or(u32::MAX),
            worker.text_level_engine,
        )
    };
    // The worker refuses `prompt + max_new + 8 > context` and an output budget above the runtime's cap, but only after the
    // request was queued, as a 502. These are client errors: answer them here, as 400, before anything is queued.
    let prompt_tokens = token_ids.len();
    let remaining = max_context
        .map(|context| {
            context
                .saturating_sub(prompt_tokens)
                .saturating_sub(CONTEXT_MARGIN_TOKENS)
                .min(u32::MAX as usize) as u32
        })
        .unwrap_or(32768);
    if let Some(context) = max_context
        && (remaining == 0
            || request
                .max_output_tokens
                .is_some_and(|new| u64::from(new) > u64::from(remaining)))
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            Some("input"),
            &format!(
                "the prompt has {prompt_tokens} tokens and the output budget is {}; the model's context is {context} tokens                  (prompt + output budget + {CONTEXT_MARGIN_TOKENS} tokens of margin must fit)",
                request
                    .max_output_tokens
                    .map_or_else(|| "unset".to_owned(), |n| n.to_string()),
            ),
        );
    }
    if request
        .max_output_tokens
        .is_some_and(|new| new > output_cap)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_output_limit",
            Some("max_output_tokens"),
            &format!(
                "max_output_tokens {} exceeds the runtime's limit of {output_cap}",
                request.max_output_tokens.unwrap_or_default()
            ),
        );
    }
    let generate = Generate {
        token_ids,
        max_new: request
            .max_output_tokens
            .unwrap_or(32768.min(remaining).min(output_cap).max(1)),
        sampling: request.sampling(),
        tune: request.strata_tune.map(Into::into),
        cvec: request.experimental_speed_projection,
        embeddings,
        keep,
        reasoning: reasoning_plan(&request, &state, tokenizer),
        prompt_text,
        obs: {
            let obs = crate::request_log::ObsHandle::current();
            obs.set_stream(request.stream);
            obs
        },
    };
    if text_level_engine {
        // What the text-level engine contract cannot carry is the client's error to hear about now, not a 502 after queueing.
        let unsupported = if generate.reasoning.is_some() {
            Some((
                "reasoning_budget_tokens",
                "reasoning_budget_tokens needs token-level continuation, which the text-level engine contract does not provide",
            ))
        } else if generate.tune.is_some() {
            Some((
                "strata_tune",
                "strata_tune is an engine-process setting and is not part of the engine contract",
            ))
        } else if generate.cvec.is_some() {
            Some((
                "experimental_speed_projection",
                "experimental_speed_projection (control vectors) is not part of the engine contract",
            ))
        } else {
            None
        };
        if let Some((param, message)) = unsupported {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_request_field",
                Some(param),
                message,
            );
        }
        // The text contract carries sampling as thousandths / millionths; anything finer cannot be served as asked.
        if let Err(error) = leleka_serving_policy::fixed::to_fixed_point(&generate.sampling) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_sampling_precision",
                None,
                &format!("sampling: {error}"),
            );
        }
    }
    if request.stream {
        let (events, received) = mpsc::channel(16);
        let enqueue_span = crate::stage_trace::span("enqueue");
        let enqueued = crate::queue::enqueue(
            generation,
            GenerationCommand {
                queue: None,
                activity: Some(state.lifecycle.generation()),
                request: generate,
                result: GenerationResult::Streaming(events),
            },
            state.queue_timeout,
        )
        .await;
        drop(enqueue_span);
        if let Err(error) = enqueued {
            return queue_error(error);
        }
        return stream_live_text(
            request,
            tokenizer.clone(),
            received,
            Some(state.response_history.clone()),
        );
    }
    let (result, received) = oneshot::channel();
    let command = GenerationCommand {
        queue: None,
        activity: Some(state.lifecycle.generation()),
        request: generate,
        result: GenerationResult::Buffered(result),
    };
    if let Err(error) = crate::queue::enqueue(generation, command, state.queue_timeout).await {
        return queue_error(error);
    }
    let events = match received.await {
        Ok(Ok(events)) => events,
        Ok(Err(message)) => {
            if let Some(retry_after) = crate::memory_view::parse_refusal(&message) {
                return crate::memory_view::refusal_response(retry_after, &message);
            }
            log_generation_failure(&message);
            return api_error(
                StatusCode::BAD_GATEWAY,
                "server_error",
                "generation_failed",
                None,
                &message,
            );
        }
        Err(_) => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "worker_not_ready",
                None,
                "the Strata worker stopped before completing the request",
            );
        }
    };
    let Some(Event::Done(done)) = events.last() else {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "missing_terminal_event",
            None,
            "the Strata worker did not report DONE",
        );
    };
    if done.finish == Finish::Cancel {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "unsupported_finish",
            None,
            "the text inference preview requires a stop finish",
        );
    }
    let output_ids = events
        .iter()
        .filter_map(|event| match event {
            Event::Token(id) => Some(*id),
            _ => None,
        })
        .collect::<Vec<_>>();
    let terminal = tokenizer.terminal_ids();
    let output_ids = output_ids
        .split(|id| terminal.contains(id))
        .next()
        .unwrap_or(&[])
        .to_vec();
    let tokenizer_for_decode = tokenizer.clone();
    let thinking = reasoning_enabled(&request, tokenizer.family());
    let finish = done.finish;
    let flat_tools = flat_tools(&request);
    let output = match tokio::task::spawn_blocking(move || {
        decode_generation_with(
            tokenizer_for_decode.as_ref(),
            &output_ids,
            thinking,
            finish,
            &flat_tools,
        )
    })
    .await
    {
        Ok(Ok(text)) => text,
        Ok(Err(message)) => {
            return api_error(
                StatusCode::BAD_GATEWAY,
                "server_error",
                "detokenization_failed",
                None,
                &message,
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "detokenization_failed",
                None,
                &error.to_string(),
            );
        }
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let id = format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    );
    let debug_copy = debug_failed_output().then(|| {
        format!(
            "reasoning={:?} answer={:?}",
            output.reasoning.as_ref().map(|(text, _)| text),
            output.answer
        )
    });
    let (items, reasoning_tokens) =
        match decoded_items(&request, output, &id, finish != Finish::Length) {
            Ok(items) => items,
            Err(message) => {
                log_generation_failure(&message);
                if let Some(text) = &debug_copy {
                    crate::elog!("failed output (STRATA_DEBUG_FAILED_OUTPUT): {text:?}");
                }
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    "server_error",
                    "tool_call_parse_failed",
                    None,
                    &message,
                );
            }
        };
    let usage = Usage {
        input_tokens: done.prompt_tokens,
        output_tokens: done.generated,
        // Counted from the ids that were decoded; a text-level engine reports its own total, which
        // this count must never exceed (equal on the stdio wire, where each id is one T line).
        reasoning_tokens: reasoning_tokens.min(done.generated),
        cached_tokens: done.reused.unwrap_or(0),
    };
    match ResponseTrace::build_with_terminal(
        &request,
        &items,
        usage,
        &id,
        now.as_secs(),
        now.as_secs(),
        done.finish == Finish::Length,
    ) {
        Ok(trace) => {
            if request.store != Some(false)
                && let Err(message) = store_response(
                    &state.response_history,
                    &id,
                    &request.model,
                    &request.input,
                    &trace.response,
                )
                .await
            {
                return api_error(
                    StatusCode::INSUFFICIENT_STORAGE,
                    "server_error",
                    "response_storage_failed",
                    None,
                    message,
                );
            }
            Json(trace.response).into_response()
        }
        Err(message) => api_error(
            StatusCode::BAD_GATEWAY,
            "server_error",
            "response_assembly_failed",
            None,
            &message,
        ),
    }
}

#[cfg(test)]
fn parse_output_items(
    request: &CreateRequest,
    output: String,
    id: &str,
) -> Result<Vec<OutputItem>, String> {
    parse_output_items_after(request, output, id, false)
}

/// `natural_stop`: the generation ended by itself and not at the token limit, so a call that ends the text on `</function>` is whole.
fn parse_output_items_after(
    request: &CreateRequest,
    output: String,
    id: &str,
    natural_stop: bool,
) -> Result<Vec<OutputItem>, String> {
    if request.tools.is_empty() {
        return Ok(vec![OutputItem::Text {
            deltas: vec![output],
        }]);
    }
    let catalog = Catalog::new(&request.tools)?;
    let parsed = tool_output::parse_with(&output, &catalog.flat, tool_options(natural_stop))?;
    log_tool_notes(&parsed.notes);
    let mut items = parsed
        .segments
        .into_iter()
        .enumerate()
        .map(|(index, segment)| match segment {
            Segment::Text(text) => OutputItem::Text { deltas: vec![text] },
            Segment::Call { name, arguments } => OutputItem::FunctionCall {
                name,
                call_id: format!("call_{}_{}", &id[5..], index),
                argument_deltas: vec![arguments.to_string()],
            },
        })
        .collect::<Vec<_>>();
    if items.is_empty() {
        items.push(OutputItem::Text {
            deltas: vec![String::new()],
        });
    }
    Ok(items)
}

/// The request's tool declarations in the form the parser reads; none when the request declares no tools.
fn flat_tools(request: &CreateRequest) -> Vec<Value> {
    Catalog::new(&request.tools)
        .map(|catalog| catalog.flat)
        .unwrap_or_default()
}

/// A tool call that was accepted although the template form was not followed is never silent: it is logged here.
fn log_tool_notes(notes: &tool_output::Notes) {
    if !notes.is_empty() {
        crate::elog!("tool call accepted beyond the template form ({notes})");
    }
}

fn reasoning_effort(request: &CreateRequest) -> Result<Effort, (&'static str, &'static str)> {
    let Some(value) = &request.reasoning else {
        return Ok(Effort::XHigh);
    };
    let fields = value
        .as_object()
        .ok_or(("reasoning", "reasoning must be an object"))?;
    if fields
        .keys()
        .any(|key| !matches!(key.as_str(), "effort" | "summary"))
    {
        return Err(("reasoning", "only effort and summary are supported"));
    }
    if fields
        .get("summary")
        .is_some_and(|value| !value.is_null() && value != "auto" && value != "none")
    {
        return Err((
            "reasoning.summary",
            "only auto, none or null is supported; this runtime returns raw reasoning content with an empty summary",
        ));
    }
    match fields.get("effort") {
        None | Some(Value::Null) => Ok(Effort::XHigh),
        Some(Value::String(effort)) => match effort.as_str() {
            "none" => Ok(Effort::None),
            // The template has no "minimal"; the closest instruction it has is the brief one.
            "minimal" | "low" => Ok(Effort::Low),
            "medium" => Ok(Effort::Medium),
            "high" => Ok(Effort::High),
            "xhigh" => Ok(Effort::XHigh),
            _ => Err((
                "reasoning.effort",
                "use none, minimal, low, medium, high or xhigh",
            )),
        },
        _ => Err(("reasoning.effort", "effort must be a string or null")),
    }
}

/// Whether the output starts inside a reasoning block that ends with `</think>`. gpt-oss always reasons.
fn reasoning_enabled(request: &CreateRequest, family: Family) -> bool {
    family == Family::GptOss || reasoning_effort(request).is_ok_and(|effort| effort != Effort::None)
}

struct DecodedGeneration {
    answer: String,
    reasoning: Option<(String, bool)>,
    reasoning_tokens: u64,
}

#[cfg(test)]
fn decode_generation(
    tokenizer: &dyn TextCodec,
    ids: &[u32],
    reasoning: bool,
    finish: Finish,
) -> Result<DecodedGeneration, String> {
    decode_generation_with(tokenizer, ids, reasoning, finish, &[])
}

/// `tools`: the flat declarations of the request, to tell a call the reasoning ends on from one it only quotes.
fn decode_generation_with(
    tokenizer: &dyn TextCodec,
    ids: &[u32],
    reasoning: bool,
    finish: Finish,
    tools: &[Value],
) -> Result<DecodedGeneration, String> {
    let bytes = decode_all(tokenizer, ids)?;
    if !reasoning {
        return Ok(DecodedGeneration {
            answer: String::from_utf8_lossy(&bytes).into_owned(),
            reasoning: None,
            reasoning_tokens: 0,
        });
    }
    let marker = b"</think>";
    let boundary = bytes.windows(marker.len()).position(|part| part == marker);
    let Some(boundary) = boundary else {
        if finish != Finish::Length {
            // The model stopped by itself without closing its reasoning. If the text ends on whole tool calls of declared
            // tools, the reasoning is what comes before them and they are the answer; otherwise the turn is malformed.
            // (The calls were already streamed as reasoning text; the reasoning item here ends before them.)
            let text = String::from_utf8_lossy(&bytes);
            if let Some(at) = tool_output::calls_at_end(&text, tools, tool_options(true)) {
                crate::elog!(
                    "tool call accepted beyond the template form (written inside the reasoning, no </think>)"
                );
                let mut consumed = 0;
                let mut reasoning_tokens = 0;
                let mut decoder = tokenizer.decoder();
                for id in ids {
                    if consumed >= at {
                        break;
                    }
                    consumed += decoder.push(*id)?.len();
                    reasoning_tokens += 1;
                }
                return Ok(DecodedGeneration {
                    answer: text[at..].to_owned(),
                    reasoning: Some((text[..at].to_owned(), true)),
                    reasoning_tokens,
                });
            }
            return Err("reasoning ended without </think>".into());
        }
        return Ok(DecodedGeneration {
            answer: String::new(),
            reasoning: Some((String::from_utf8_lossy(&bytes).into_owned(), false)),
            reasoning_tokens: ids.len() as u64,
        });
    };
    let mut consumed = 0;
    let mut reasoning_tokens = 0;
    let mut decoder = tokenizer.decoder();
    for id in ids {
        consumed += decoder.push(*id)?.len();
        reasoning_tokens += 1;
        if consumed >= boundary + marker.len() {
            break;
        }
    }
    Ok(DecodedGeneration {
        answer: String::from_utf8_lossy(&bytes[boundary + marker.len()..])
            .trim_start_matches('\n')
            .to_owned(),
        reasoning: Some((
            String::from_utf8_lossy(&bytes[..boundary]).into_owned(),
            true,
        )),
        reasoning_tokens,
    })
}

fn decoded_items(
    request: &CreateRequest,
    decoded: DecodedGeneration,
    id: &str,
    natural_stop: bool,
) -> Result<(Vec<OutputItem>, u64), String> {
    let mut items = Vec::new();
    let mut reasoning_incomplete = false;
    if let Some((text, complete)) = decoded.reasoning {
        items.push(OutputItem::Reasoning {
            deltas: vec![text],
            complete,
        });
        reasoning_incomplete = !complete;
    }
    if !reasoning_incomplete {
        items.extend(parse_output_items_after(
            request,
            decoded.answer,
            id,
            natural_stop,
        )?);
    }
    Ok((items, decoded.reasoning_tokens))
}

#[derive(Default)]
struct ReasoningStream {
    pending: Vec<u8>,
    ended: bool,
}

impl ReasoningStream {
    fn push(&mut self, bytes: &[u8]) -> String {
        if self.ended {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let marker = b"</think>";
        if let Some(at) = self
            .pending
            .windows(marker.len())
            .position(|part| part == marker)
        {
            let text = String::from_utf8_lossy(&self.pending[..at]).into_owned();
            self.pending.clear();
            self.ended = true;
            return text;
        }
        let keep = (1..marker.len())
            .rev()
            .find(|n| self.pending.ends_with(&marker[..*n]))
            .unwrap_or(0);
        let tail = self.pending.split_off(self.pending.len() - keep);
        let text = drain_utf8(&mut self.pending, false);
        self.pending.extend_from_slice(&tail);
        text
    }

    fn finish(&mut self) -> String {
        drain_utf8(&mut self.pending, true)
    }
}

/// The first sampler the request sets that the gpt-oss worker's `GEN` line cannot carry.
fn unsupported_gptoss_sampling(
    sampling: &leleka_sampler_ref::RequestSampling,
) -> Option<&'static str> {
    if sampling.top_k.is_some() {
        Some("top_k")
    } else if sampling.min_p.is_some() {
        Some("min_p")
    } else if sampling.repetition_penalty.is_some_and(|v| v != 1.0) {
        Some("repetition_penalty")
    } else if sampling.frequency_penalty.is_some_and(|v| v != 0.0) {
        Some("frequency_penalty")
    } else if sampling.presence_penalty.is_some_and(|v| v != 0.0) {
        Some("presence_penalty")
    } else {
        None
    }
}

/// The reasoning-budget wrap-up for this request, if thinking is on and a budget is set (the
/// request's `reasoning_budget_tokens`, else the config's).
fn reasoning_plan(
    request: &CreateRequest,
    state: &AppState,
    codec: &Arc<dyn TextCodec>,
) -> Option<crate::wire::ReasoningPlan> {
    // The wrap-up and the byte accounting are the Qwen path's; the Harmony family has no reasoning budget.
    let tokenizer = codec.qwen()?;
    if !reasoning_enabled(request, codec.family()) {
        return None;
    }
    let budget = leleka_serving_policy::reasoning::parse_budget(
        request.reasoning_budget_tokens.as_ref(),
        state.settings.reasoning_budget_default(),
    )
    .ok()??;
    let wrap_up = tokenizer
        .encode(leleka_serving_policy::reasoning::WRAP_UP, true)
        .ok()?;
    let stop_ids = ["<|im_end|>", "<|endoftext|>"]
        .into_iter()
        .filter_map(|name| tokenizer.special_id(name))
        .collect();
    let bytes_of = tokenizer.clone();
    Some(crate::wire::ReasoningPlan {
        budget,
        wrap_up,
        stop_ids,
        token_bytes: Arc::new(move |id| bytes_of.decode_bytes(&[id]).unwrap_or_default()),
    })
}

fn is_structured(request: &CreateRequest) -> bool {
    request
        .text
        .as_ref()
        .is_some_and(|text| !matches!(text.format, TextFormat::Text))
}

/// The prompt text, for tests and callers that do not read pictures.
#[cfg(test)]
fn render_request_prompt(request: &CreateRequest) -> Result<String, String> {
    render_request(request, &tests::test_marks()).map(|(prompt, _)| prompt)
}

/// One message of the request while the prompt is assembled.
struct Owned {
    role: Role,
    content: String,
    reasoning: Option<String>,
    /// Set for a user message that carries pictures.
    parts: Option<Vec<Part>>,
}

impl Owned {
    fn new(role: Role, content: String, reasoning: Option<String>) -> Self {
        Self {
            role,
            content,
            reasoning,
            parts: None,
        }
    }
}

/// Every string of a JSON value (keys too) through [`LiteralMarks::mark`]: a tool's description and parameter schema.
fn mark_json(marks: &LiteralMarks, value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(marks.mark(text).into_owned()),
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| mark_json(marks, item)).collect())
        }
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, item)| (marks.mark(key).into_owned(), mark_json(marks, item)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The rendered prompt and the sources of its pictures, in prompt order.
///
/// Control-token text inside a message is text: every string that comes from the client (instructions, message text, reasoning,
/// tool-call arguments, tool outputs, tool descriptions and schemas) goes through [`LiteralMarks::mark`] before the template
/// runs, and the tokenizer encodes the marks as ordinary text ([`Tokenizer::encode_marked`]). The markers this function and the
/// template write themselves (`<tool_call>`, `<tool_response>`, the template's turn and `<think>` markers) stay literal.
fn render_request(
    request: &CreateRequest,
    marks: &LiteralMarks,
) -> Result<(String, Vec<String>), String> {
    let mark = |text: &str| marks.mark(text).into_owned();
    let mut owned = Vec::<Owned>::new();
    if let Some(instructions) = &request.instructions {
        owned.push(Owned::new(Role::System, mark(instructions), None));
    }
    if let Some(name) = request.forced_tool() {
        let kind = if request
            .tool_choice
            .as_ref()
            .is_some_and(|choice| choice["type"] == "custom")
        {
            "custom tool"
        } else {
            "function"
        };
        owned.push(Owned::new(
            Role::System,
            mark(&format!(
                "Call exactly one {kind} in this response: {name}. Do not call any other tool."
            )),
            None,
        ));
    } else if request.tools_required() {
        owned.push(Owned::new(
            Role::System,
            "Call at least one tool in this response.".to_owned(),
            None,
        ));
    }
    if let Some(allowed) = request.allowed_tools() {
        owned.push(Owned::new(Role::System, if allowed.is_empty() {
            "Do not call any tools in this response.".to_owned()
        } else {
            mark(&format!("Only these tools may be called in this response: {}. Do not call any other tool.", serde_json::to_string(allowed).expect("selector serialization")))
        }, None));
    }
    if request.parallel_tool_calls == Some(false)
        && !request.tools_disabled()
        && !request.tools.is_empty()
    {
        owned.push(Owned::new(
            Role::System,
            "Use at most one tool call in this response.".to_owned(),
            None,
        ));
    }
    if let Some(options) = &request.text {
        let instruction = match &options.format {
            TextFormat::Text => None,
            TextFormat::JsonObject => Some("Return exactly one JSON object as your final text response. Do not add Markdown fences or commentary.".to_owned()),
            TextFormat::JsonSchema { schema, .. } => Some(format!("Return exactly one JSON object matching this JSON Schema as your final text response. Do not add Markdown fences or commentary.\nJSON Schema: {schema}")),
        };
        if let Some(mut instruction) = instruction {
            if !request.tools_disabled() && !request.tools.is_empty() {
                instruction.push_str(" Function calls still use the tool-call format; this JSON requirement applies to your final text answer after any necessary tool results.");
            }
            owned.push(Owned::new(Role::System, mark(&instruction), None));
        }
    }
    if let Some(input) = request.input.as_str() {
        owned.push(Owned::new(Role::User, mark(input), None));
    } else {
        let items = request
            .input
            .as_array()
            .ok_or("input must be a string or array")?;
        let mut calls = Vec::<(String, String)>::new();
        let mut outputs = Vec::<(String, String)>::new();
        let mut custom_calls = HashSet::<String>::new();
        let mut reasoning = None::<String>;
        for item in items {
            let kind = item
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("message");
            match kind {
                "reasoning" => {
                    if reasoning.is_some() || !calls.is_empty() {
                        return Err(
                            "reasoning must precede its assistant message or tool calls".into()
                        );
                    }
                    if item.get("encrypted_content").is_some_and(|v| !v.is_null()) {
                        return Err("encrypted reasoning replay is not supported".into());
                    }
                    let parts = item
                        .get("content")
                        .and_then(Value::as_array)
                        .ok_or("reasoning replay requires raw reasoning_text content")?;
                    let mut text = String::new();
                    for part in parts {
                        if part.get("type").and_then(Value::as_str) != Some("reasoning_text") {
                            return Err("reasoning replay requires reasoning_text parts".into());
                        }
                        text.push_str(
                            part.get("text")
                                .and_then(Value::as_str)
                                .ok_or("reasoning_text needs text")?,
                        );
                    }
                    reasoning = Some(mark(&text));
                }
                "message" => {
                    if !calls.is_empty() {
                        return Err(
                            "every replayed function call needs an output before the next message"
                                .into(),
                        );
                    }
                    let role = match item.get("role").and_then(Value::as_str) {
                        Some("system") => Role::System,
                        Some("developer") => Role::Developer,
                        Some("user") => Role::User,
                        Some("assistant") => Role::Assistant,
                        _ => return Err("unsupported input message role".into()),
                    };
                    let mut pictures: Option<Vec<Part>> = None;
                    let content = match item.get("content") {
                        Some(Value::String(text)) => mark(text),
                        Some(Value::Array(parts)) => {
                            let mut text = String::new();
                            let mut listed = Vec::new();
                            for part in parts {
                                match part.get("type").and_then(Value::as_str) {
                                    Some("input_text" | "output_text") => {
                                        let piece = mark(
                                            part.get("text")
                                                .and_then(Value::as_str)
                                                .ok_or("text part needs text")?,
                                        );
                                        text.push_str(&piece);
                                        listed.push(Part::Text(piece));
                                    }
                                    Some("input_image") => {
                                        listed.push(Part::Image(
                                            leleka_serving_policy::vision::image_source(part),
                                        ));
                                    }
                                    _ => {
                                        return Err(
                                            "only text and image content parts are supported"
                                                .into(),
                                        );
                                    }
                                }
                            }
                            if listed.iter().any(|part| matches!(part, Part::Image(_))) {
                                match role {
                                    Role::User => pictures = Some(listed),
                                    Role::System | Role::Developer => {
                                        return Err("System message cannot contain images.".into());
                                    }
                                    Role::Assistant => {
                                        return Err(
                                            "images are only supported in user messages".into()
                                        );
                                    }
                                }
                            }
                            text
                        }
                        _ => return Err("input message needs text content".into()),
                    };
                    if role != Role::Assistant
                        && let Some(thought) = reasoning.take()
                    {
                        owned.push(Owned::new(Role::Assistant, String::new(), Some(thought)));
                    }
                    if role == Role::Assistant
                        && let Some(Owned {
                            role: Role::Assistant,
                            content: previous,
                            reasoning: thought,
                            parts: None,
                        }) = owned.last_mut()
                    {
                        if !previous.is_empty() && !content.is_empty() {
                            previous.push('\n');
                        }
                        previous.push_str(&content);
                        if let Some(next) = reasoning.take() {
                            let current = thought.get_or_insert_with(String::new);
                            current.push_str(&next);
                        }
                    } else {
                        let mut message = Owned::new(role, content, reasoning.take());
                        message.parts = pictures;
                        owned.push(message);
                    }
                }
                "function_call" | "custom_tool_call" => {
                    if !outputs.is_empty() {
                        return Err("new function calls cannot interrupt tool outputs".into());
                    }
                    let call_id = item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .ok_or("function call needs call_id")?;
                    let name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or("function call needs name")?;
                    let namespace = match item.get("namespace") {
                        None | Some(Value::Null) => None,
                        Some(Value::String(value)) => Some(value.as_str()),
                        _ => return Err("function namespace must be a string".into()),
                    };
                    let name = crate::response_tools::alias(name, namespace)?;
                    if call_id.is_empty()
                        || name.is_empty()
                        || !name.bytes().all(|byte| {
                            byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
                        })
                        || calls.iter().any(|(id, _)| id == call_id)
                    {
                        return Err("function call has an invalid or duplicate identity".into());
                    }
                    let custom = kind == "custom_tool_call";
                    let arguments: Value = if custom {
                        if item.get("arguments").is_some() {
                            return Err("custom tool call uses input, not arguments".into());
                        }
                        custom_calls.insert(call_id.to_owned());
                        json!({"input":item["input"].as_str().ok_or("custom tool call needs text input")?})
                    } else {
                        if item.get("input").is_some() {
                            return Err("function call uses arguments, not input".into());
                        }
                        let arguments = item["arguments"]
                            .as_str()
                            .ok_or("function call needs JSON arguments")?;
                        serde_json::from_str(arguments)
                            .map_err(|_| "function call arguments are not JSON")?
                    };
                    let properties = arguments
                        .as_object()
                        .ok_or("function call arguments must be an object")?;
                    let mut markup = format!("<tool_call>\n<function={name}>\n");
                    for (parameter, value) in properties {
                        if parameter.is_empty()
                            || !parameter.bytes().all(|byte| {
                                byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
                            })
                        {
                            return Err("function argument name cannot be rendered safely".into());
                        }
                        markup.push_str("<parameter=");
                        markup.push_str(parameter);
                        markup.push_str(">\n");
                        if let Some(text) = value.as_str() {
                            markup.push_str(&mark(text));
                        } else {
                            markup.push_str(&mark(&value.to_string()));
                        }
                        markup.push_str("\n</parameter>\n");
                    }
                    markup.push_str("</function>\n</tool_call>");
                    calls.push((call_id.to_owned(), markup));
                }
                "function_call_output" | "custom_tool_call_output" => {
                    let call_id = item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .ok_or("tool output needs call_id")?;
                    if custom_calls.contains(call_id) != (kind == "custom_tool_call_output") {
                        return Err("tool output kind must match its preceding call".into());
                    }
                    let output = match item.get("output") {
                        Some(Value::String(text)) => mark(text),
                        Some(Value::Array(parts)) => parts
                            .iter()
                            .map(|part| {
                                if part["type"] != "input_text" {
                                    return Err(
                                        "tool output supports only input_text content parts",
                                    );
                                }
                                part["text"].as_str().ok_or("tool output part needs text")
                            })
                            .collect::<Result<Vec<_>, _>>()?
                            .into_iter()
                            .map(mark)
                            .collect::<Vec<_>>()
                            .join("\n"),
                        _ => return Err("tool output needs text or input_text parts".into()),
                    };
                    if !calls.iter().any(|(id, _)| id == call_id)
                        || outputs.iter().any(|(id, _)| id == call_id)
                    {
                        return Err(
                            "tool output must match one preceding unresolved call_id".into()
                        );
                    }
                    outputs.push((call_id.to_owned(), output.to_owned()));
                    if outputs.len() == calls.len() {
                        let call_text = calls
                            .iter()
                            .map(|(_, markup)| markup.as_str())
                            .collect::<Vec<_>>()
                            .join("\n");
                        // Qwen's tool_response blocks carry no call_id. Restore
                        // call order so parallel results cannot change identity.
                        let output_text = calls
                            .iter()
                            .map(|(call_id, _)| {
                                let (_, value) = outputs
                                    .iter()
                                    .find(|(id, _)| id == call_id)
                                    .expect("all distinct call IDs have an output");
                                format!("<tool_response>\n{value}\n</tool_response>")
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        if let Some(Owned {
                            role: Role::Assistant,
                            content,
                            reasoning: thought,
                            parts: None,
                        }) = owned.last_mut()
                        {
                            content.truncate(content.trim_end().len());
                            if !content.is_empty() {
                                content.push_str("\n\n");
                            }
                            content.push_str(&call_text);
                            if let Some(next) = reasoning.take() {
                                thought.get_or_insert_with(String::new).push_str(&next);
                            }
                        } else {
                            owned.push(Owned::new(Role::Assistant, call_text, reasoning.take()));
                        }
                        owned.push(Owned::new(Role::User, output_text, None));
                        calls.clear();
                        outputs.clear();
                        custom_calls.clear();
                    }
                }
                _ => return Err("unsupported Responses input item".into()),
            }
        }
        if !calls.is_empty() {
            return Err("replayed function calls need all tool outputs".into());
        }
        if reasoning.is_some() {
            return Err(
                "reasoning replay needs a following assistant message, tool call, or user turn"
                    .into(),
            );
        }
    }
    // The pinned Qwen template only accepts leading instruction messages.
    // Keep all instruction text and its order/authority; never demote a late
    // developer instruction (including approval criteria) into user content.
    owned.sort_by_key(|o| !matches!(o.role, Role::System | Role::Developer));
    let messages = owned
        .iter()
        .map(|o| Message {
            role: o.role,
            content: &o.content,
            reasoning: o.reasoning.as_deref(),
            parts: o.parts.as_deref(),
        })
        .collect::<Vec<_>>();
    let catalog = Catalog::new(&request.tools)?;
    let flat: Vec<Value> = if request.tools_disabled() {
        Vec::new()
    } else {
        catalog
            .flat
            .iter()
            .map(|tool| mark_json(marks, tool))
            .collect()
    };
    let _template = crate::stage_trace::span("render_template");
    prompt::render_with_images(
        &messages,
        reasoning_effort(request).map_err(|(_, message)| message.to_owned())?,
        &flat,
    )
}

fn stream_live_text(
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    mut source: mpsc::Receiver<Result<Event, String>>,
    history: Option<Arc<RwLock<ResponseHistory>>>,
) -> Response {
    if is_structured(&request) || reasoning_enabled(&request, tokenizer.family()) {
        return stream_live_buffered(request, tokenizer, source, history);
    }
    if !request.tools.is_empty() {
        return stream_live_tools(request, tokenizer, source, history);
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let id = format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    );
    let created_at = now.as_secs();
    let initial = ResponseTrace::build(
        &request,
        &[OutputItem::Text { deltas: vec![] }],
        Usage {
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cached_tokens: 0,
        },
        &id,
        created_at,
        created_at,
    )
    .expect("validated text request has a valid initial trace");
    let pending_response = initial.events[0]["response"].clone();
    let item_id = initial.events[2]["item"]["id"].as_str().unwrap().to_owned();
    let (sender, receiver) = mpsc::channel::<Value>(16);
    tokio::spawn(async move {
        let mut sequence = 0usize;
        for event in initial.events.into_iter().take(4) {
            if sender.send(event).await.is_err() {
                return;
            }
            sequence += 1;
        }
        let terminal = tokenizer.terminal_ids();
        let mut decoder = tokenizer.decoder();
        let mut output = String::new();
        let mut pending_bytes = Vec::new();
        let mut text_ended = false;
        let mut done = None;
        let mut failure = None;
        while let Some(result) = tokio::select! {
            biased;
            _ = sender.closed() => return,
            result = source.recv() => result,
        } {
            match result {
                Ok(Event::Token(id_token)) if !text_ended => {
                    if terminal.contains(&id_token) {
                        text_ended = true;
                        continue;
                    }
                    let decoded = decoder.push(id_token);
                    match decoded {
                        Ok(bytes) => {
                            pending_bytes.extend_from_slice(&bytes);
                            let delta = drain_utf8(&mut pending_bytes, false);
                            if !delta.is_empty() {
                                output.push_str(&delta);
                                if !send_stream_event(&sender, &mut sequence, "response.output_text.delta", json!({"response_id": id, "item_id": item_id, "output_index": 0, "content_index": 0, "delta": delta, "logprobs": []})).await { return; }
                            }
                        }
                        Err(error) => {
                            failure = Some(error);
                            break;
                        }
                    }
                }
                Ok(Event::Done(value)) => {
                    done = Some(value);
                    break;
                }
                Ok(Event::Error(message)) | Err(message) => {
                    failure = Some(message);
                    break;
                }
                _ => {}
            }
        }
        if let Some(value) = done.filter(|value| value.finish != Finish::Cancel) {
            let delta = drain_utf8(&mut pending_bytes, true);
            if !delta.is_empty() {
                output.push_str(&delta);
                if !send_stream_event(&sender, &mut sequence, "response.output_text.delta", json!({"response_id": id, "item_id": item_id, "output_index": 0, "content_index": 0, "delta": delta, "logprobs": []})).await { return; }
            }
            let completed_at = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let usage = Usage {
                input_tokens: value.prompt_tokens,
                output_tokens: value.generated,
                reasoning_tokens: 0,
                cached_tokens: value.reused.unwrap_or(0),
            };
            match ResponseTrace::build_with_terminal(
                &request,
                &[OutputItem::Text {
                    deltas: vec![output],
                }],
                usage,
                &id,
                created_at,
                completed_at,
                value.finish == Finish::Length,
            ) {
                Ok(trace) => {
                    if request.store != Some(false)
                        && let Some(history) = &history
                        && let Err(error) = store_response(
                            history,
                            &id,
                            &request.model,
                            &request.input,
                            &trace.response,
                        )
                        .await
                    {
                        failure = Some(error.to_owned());
                    }
                    if failure.is_none() {
                        for mut event in trace.events.into_iter().skip(5) {
                            event["sequence_number"] = json!(sequence);
                            if sender.send(event).await.is_err() {
                                return;
                            }
                            sequence += 1;
                        }
                        return;
                    }
                }
                Err(message) => failure = Some(message),
            }
        }
        let message = failure
            .unwrap_or_else(|| "the worker stopped without a supported DONE event".to_owned());
        log_generation_failure(&message);
        let mut failed = pending_response;
        failed["status"] = json!("failed");
        failed["error"] =
            json!({"code": crate::memory_view::failure_code(&message), "message": message});
        let _ = send_stream_event(
            &sender,
            &mut sequence,
            "response.failed",
            json!({"response": failed}),
        )
        .await;
    });
    Sse::new(ResponseEventStream { receiver })
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}

// Structured output is withheld until DONE so schema-invalid text cannot be
// mistaken for a successful result by a streaming client. Disconnect still
// drops the live engine receiver immediately.
fn stream_live_buffered(
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    mut source: mpsc::Receiver<Result<Event, String>>,
    history: Option<Arc<RwLock<ResponseHistory>>>,
) -> Response {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let id = format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    );
    let created_at = now.as_secs();
    let thinking = reasoning_enabled(&request, tokenizer.family());
    let initial_item = if thinking {
        OutputItem::Reasoning {
            deltas: vec![],
            complete: false,
        }
    } else {
        OutputItem::Text { deltas: vec![] }
    };
    let reasoning_id = format!("rs_{}_0", &id[5..]);
    // An incomplete trace permits empty text; only its in-progress envelope
    // is sent here. Completed output is validated separately below.
    let initial = ResponseTrace::build_with_terminal(
        &request,
        &[initial_item],
        Usage {
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cached_tokens: 0,
        },
        &id,
        created_at,
        created_at,
        true,
    )
    .expect("validated structured request has a valid initial envelope");
    let pending = initial.events[0]["response"].clone();
    let (sender, receiver) = mpsc::channel(16);
    tokio::spawn(async move {
        let mut sequence = 0;
        for event in initial
            .events
            .into_iter()
            .take(if thinking { 4 } else { 2 })
        {
            if sender.send(event).await.is_err() {
                return;
            }
            sequence += 1;
        }
        let terminal = tokenizer.terminal_ids();
        let mut decoder = tokenizer.decoder();
        let mut reasoning_stream = ReasoningStream::default();
        let mut tokens = Vec::new();
        let mut ended = false;
        let mut done = None;
        let mut failure = None;
        while let Some(event) = tokio::select! {
            biased;
            _ = sender.closed() => return,
            event = source.recv() => event,
        } {
            match event {
                Ok(Event::Token(token)) if !ended => {
                    if terminal.contains(&token) {
                        ended = true;
                    } else {
                        if thinking {
                            let bytes = match decoder.push(token) {
                                Ok(bytes) => bytes,
                                Err(error) => {
                                    failure = Some(error);
                                    break;
                                }
                            };
                            let delta = reasoning_stream.push(&bytes);
                            if !delta.is_empty() && !send_stream_event(&sender, &mut sequence, "response.reasoning_text.delta", json!({"response_id":id,"item_id":reasoning_id,"output_index":0,"content_index":0,"delta":delta})).await { return; }
                        }
                        tokens.push(token);
                    }
                }
                Ok(Event::Done(value)) => {
                    done = Some(value);
                    break;
                }
                Ok(Event::Error(message)) | Err(message) => {
                    failure = Some(message);
                    break;
                }
                _ => {}
            }
        }
        if let Some(done) = done.filter(|done| done.finish != Finish::Cancel) {
            if thinking && done.finish == Finish::Length {
                let delta = reasoning_stream.finish();
                if !delta.is_empty() && !send_stream_event(&sender, &mut sequence, "response.reasoning_text.delta", json!({"response_id":id,"item_id":reasoning_id,"output_index":0,"content_index":0,"delta":delta})).await { return; }
            }
            let post_decode = crate::stage_trace::span("post_decode");
            let flat_tools = flat_tools(&request);
            let decoded = tokio::task::spawn_blocking(move || {
                decode_generation_with(
                    tokenizer.as_ref(),
                    &tokens,
                    thinking,
                    done.finish,
                    &flat_tools,
                )
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|result| result);
            drop(post_decode);
            let post_assemble = crate::stage_trace::span("post_assemble");
            let assembled = decoded
                .and_then(|output| {
                    decoded_items(&request, output, &id, done.finish != Finish::Length)
                })
                .and_then(|(items, reasoning_tokens)| {
                    ResponseTrace::build_with_terminal(
                        &request,
                        &items,
                        Usage {
                            input_tokens: done.prompt_tokens,
                            output_tokens: done.generated,
                            reasoning_tokens: reasoning_tokens.min(done.generated),
                            cached_tokens: done.reused.unwrap_or(0),
                        },
                        &id,
                        created_at,
                        SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs(),
                        done.finish == Finish::Length,
                    )
                });
            drop(post_assemble);
            match assembled {
                Ok(trace) => {
                    let _post_store = crate::stage_trace::span("post_store");
                    if request.store != Some(false)
                        && let Some(history) = &history
                        && let Err(error) = store_response(
                            history,
                            &id,
                            &request.model,
                            &request.input,
                            &trace.response,
                        )
                        .await
                    {
                        failure = Some(error.to_owned());
                    }
                    if failure.is_none() {
                        for mut event in trace.events.into_iter().skip(if thinking { 4 } else { 2 })
                        {
                            if thinking && event["type"] == "response.reasoning_text.delta" {
                                continue;
                            }
                            event["sequence_number"] = json!(sequence);
                            if sender.send(event).await.is_err() {
                                return;
                            }
                            sequence += 1;
                        }
                        return;
                    }
                }
                Err(error) => failure = Some(error),
            }
        }
        let failure = failure
            .unwrap_or_else(|| "the worker stopped without a supported DONE event".to_owned());
        log_generation_failure(&failure);
        let mut failed = pending;
        failed["status"] = json!("failed");
        failed["error"] = json!({"code":"generation_failed", "message":failure});
        let _ = send_stream_event(
            &sender,
            &mut sequence,
            "response.failed",
            json!({"response":failed}),
        )
        .await;
    });
    Sse::new(ResponseEventStream { receiver })
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}

struct ToolStream {
    sender: mpsc::Sender<Value>,
    sequence: usize,
    response_id: String,
    items: Vec<OutputItem>,
}

impl ToolStream {
    async fn event(&mut self, kind: &'static str, fields: Value) -> Result<(), String> {
        if send_stream_event(&self.sender, &mut self.sequence, kind, fields).await {
            Ok(())
        } else {
            Err("stream client disconnected".into())
        }
    }

    async fn text(&mut self, delta: String) -> Result<(), String> {
        if !matches!(self.items.last(), Some(OutputItem::Text { .. })) {
            let index = self.items.len();
            let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
            self.event("response.output_item.added", json!({"response_id":self.response_id,"output_index":index,"item":{"id":item_id,"type":"message","status":"in_progress","role":"assistant","content":[]}})).await?;
            self.event("response.content_part.added", json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"content_index":0,"part":text_part("")})).await?;
            self.items.push(OutputItem::Text { deltas: Vec::new() });
        }
        let index = self.items.len() - 1;
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        if !delta.is_empty() {
            self.event("response.output_text.delta", json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"content_index":0,"delta":delta,"logprobs":[]})).await?;
            if let Some(OutputItem::Text { deltas }) = self.items.last_mut() {
                deltas.push(delta);
            }
        }
        Ok(())
    }

    async fn finish_text(&mut self, incomplete: bool) -> Result<(), String> {
        let Some(OutputItem::Text { deltas }) = self.items.last() else {
            return Ok(());
        };
        let text = deltas.concat();
        let index = self.items.len() - 1;
        let item_id = format!("msg_{}_{}", &self.response_id[5..], index);
        self.event("response.output_text.done", json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"content_index":0,"text":text,"logprobs":[]})).await?;
        self.event("response.content_part.done", json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"content_index":0,"part":text_part(&text)})).await?;
        self.event("response.output_item.done", json!({"response_id":self.response_id,"output_index":index,"item":{"id":item_id,"type":"message","status":if incomplete { "incomplete" } else { "completed" },"role":"assistant","content":[text_part(&text)]}})).await
    }

    async fn segment(
        &mut self,
        request: &CreateRequest,
        segment: Segment,
        created_at: u64,
    ) -> Result<(), String> {
        match segment {
            Segment::Text(text) => self.text(text).await,
            Segment::Call { name, arguments } => {
                request.validate_tool_count(
                    self.items
                        .iter()
                        .filter(|item| matches!(item, OutputItem::FunctionCall { .. }))
                        .count()
                        + 1,
                )?;
                let index = self.items.len();
                let call_id = format!("call_{}_{}", &self.response_id[5..], index);
                let arguments = arguments.to_string();
                let item = OutputItem::FunctionCall {
                    name: name.clone(),
                    call_id: call_id.clone(),
                    argument_deltas: vec![arguments.clone()],
                };
                // Validate the complete arguments before exposing a callable item to clients.
                ResponseTrace::build(
                    request,
                    &[item],
                    Usage {
                        input_tokens: 0,
                        output_tokens: 0,
                        reasoning_tokens: 0,
                        cached_tokens: 0,
                    },
                    &self.response_id,
                    created_at,
                    created_at,
                )?;
                self.finish_text(false).await?;
                let index = self.items.len();
                let catalog = Catalog::new(&request.tools)?;
                let custom = catalog.is_custom(&name);
                let prefix = if custom { "ctc" } else { "fc" };
                let item_id = format!("{prefix}_{}_{}", &self.response_id[5..], index);
                let mut completed = json!({"id":item_id,"type":"function_call","status":"completed","call_id":call_id,"name":name,"arguments":arguments});
                catalog.restore(&mut completed)?;
                let mut pending = json!({"id":item_id,"type":"function_call","status":"in_progress","call_id":call_id,"name":name,"arguments":""});
                catalog.restore(&mut pending)?;
                self.event(
                    "response.output_item.added",
                    json!({"response_id":self.response_id,"output_index":index,"item":pending}),
                )
                .await?;
                let field = if custom { "input" } else { "arguments" };
                let (delta_event, done_event) = crate::response_tools::input_events(custom);
                self.event(delta_event, json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,"delta":completed[field]})).await?;
                self.event(done_event, json!({"response_id":self.response_id,"item_id":item_id,"output_index":index,field:completed[field]})).await?;
                self.event(
                    "response.output_item.done",
                    json!({"response_id":self.response_id,"output_index":index,"item":completed}),
                )
                .await?;
                self.items.push(OutputItem::FunctionCall {
                    name,
                    call_id,
                    argument_deltas: vec![arguments],
                });
                Ok(())
            }
        }
    }
}

fn stream_live_tools(
    request: CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    mut source: mpsc::Receiver<Result<Event, String>>,
    history: Option<Arc<RwLock<ResponseHistory>>>,
) -> Response {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let id = format!(
        "resp_{:x}_{:x}",
        now.as_nanos(),
        NEXT_RESPONSE_ID.fetch_add(1, Ordering::Relaxed)
    );
    let created_at = now.as_secs();
    let initial = ResponseTrace::build_with_terminal(
        &request,
        &[OutputItem::Text { deltas: vec![] }],
        Usage {
            input_tokens: 0,
            output_tokens: 0,
            reasoning_tokens: 0,
            cached_tokens: 0,
        },
        &id,
        created_at,
        created_at,
        true,
    )
    .expect("validated request has a valid initial trace");
    let pending_response = initial.events[0]["response"].clone();
    let (sender, receiver) = mpsc::channel::<Value>(16);
    tokio::spawn(async move {
        let mut stream = ToolStream {
            sender,
            sequence: 0,
            response_id: id.clone(),
            items: Vec::new(),
        };
        for event in initial.events.into_iter().take(2) {
            if stream.sender.send(event).await.is_err() {
                return;
            }
            stream.sequence += 1;
        }
        let terminal = tokenizer.terminal_ids();
        let mut decoder = tokenizer.decoder();
        let catalog = Catalog::new(&request.tools).expect("validated tools");
        let mut parser = Incremental::with_options(&catalog.flat, tool_options(false));
        let mut debug_text = debug_failed_output().then(String::new);
        let mut pending_bytes = Vec::new();
        let mut text_ended = false;
        let mut done = None;
        let mut failure = None;
        while let Some(result) = tokio::select! {
            biased;
            _ = stream.sender.closed() => return,
            result = source.recv() => result,
        } {
            match result {
                Ok(Event::Token(token)) if !text_ended => {
                    if terminal.contains(&token) {
                        text_ended = true;
                        continue;
                    }
                    match decoder.push(token) {
                        Ok(bytes) => {
                            pending_bytes.extend_from_slice(&bytes);
                            let delta = drain_utf8(&mut pending_bytes, false);
                            if !delta.is_empty() {
                                if let Some(text) = debug_text.as_mut() {
                                    text.push_str(&delta);
                                }
                                match parser.feed(&delta) {
                                    Ok(segments) => {
                                        for segment in segments {
                                            if let Err(error) =
                                                stream.segment(&request, segment, created_at).await
                                            {
                                                failure = Some(error);
                                                break;
                                            }
                                        }
                                    }
                                    Err(error) => failure = Some(error),
                                }
                            }
                            if failure.is_some() {
                                break;
                            }
                        }
                        Err(error) => {
                            failure = Some(error);
                            break;
                        }
                    }
                }
                Ok(Event::Done(value)) => {
                    done = Some(value);
                    break;
                }
                Ok(Event::Error(message)) | Err(message) => {
                    failure = Some(message);
                    break;
                }
                _ => {}
            }
        }
        if let Some(value) = done.filter(|value| value.finish != Finish::Cancel) {
            let remaining = drain_utf8(&mut pending_bytes, true);
            let parsed = parser.feed(&remaining).and_then(|mut segments| {
                segments.extend(parser.finish_after(value.finish != Finish::Length)?);
                Ok(segments)
            });
            log_tool_notes(parser.notes());
            match parsed {
                Ok(segments) => {
                    for segment in segments {
                        if let Err(error) = stream.segment(&request, segment, created_at).await {
                            failure = Some(error);
                            break;
                        }
                    }
                    if failure.is_none() {
                        if stream.items.is_empty()
                            && let Err(error) = stream.text(String::new()).await
                        {
                            failure = Some(error);
                        }
                        if failure.is_none()
                            && let Err(error) =
                                stream.finish_text(value.finish == Finish::Length).await
                        {
                            failure = Some(error);
                        }
                    }
                    if failure.is_none() {
                        let completed_at = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs();
                        let usage = Usage {
                            input_tokens: value.prompt_tokens,
                            output_tokens: value.generated,
                            reasoning_tokens: 0,
                            cached_tokens: value.reused.unwrap_or(0),
                        };
                        match ResponseTrace::build_with_terminal(
                            &request,
                            &stream.items,
                            usage,
                            &id,
                            created_at,
                            completed_at,
                            value.finish == Finish::Length,
                        ) {
                            Ok(trace) => {
                                if request.store != Some(false)
                                    && let Some(history) = &history
                                    && let Err(error) = store_response(
                                        history,
                                        &id,
                                        &request.model,
                                        &request.input,
                                        &trace.response,
                                    )
                                    .await
                                {
                                    failure = Some(error.to_owned());
                                }
                                if failure.is_none() {
                                    let mut terminal =
                                        trace.events.last().expect("trace has terminal").clone();
                                    terminal["sequence_number"] = json!(stream.sequence);
                                    let _ = stream.sender.send(terminal).await;
                                    return;
                                }
                            }
                            Err(error) => failure = Some(error),
                        }
                    }
                }
                Err(error) => failure = Some(error),
            }
        }
        let message = failure
            .unwrap_or_else(|| "the worker stopped without a supported DONE event".to_owned());
        log_generation_failure(&message);
        if let Some(text) = &debug_text {
            crate::elog!("failed output (STRATA_DEBUG_FAILED_OUTPUT): {text:?}");
        }
        let mut failed = pending_response;
        failed["status"] = json!("failed");
        failed["error"] =
            json!({"code":crate::memory_view::failure_code(&message),"message":message});
        let _ = stream
            .event("response.failed", json!({"response":failed}))
            .await;
    });
    Sse::new(ResponseEventStream { receiver })
        .keep_alive(crate::native_events::keep_alive())
        .into_response()
}

struct ResponseEventStream {
    receiver: mpsc::Receiver<Value>,
}

impl Stream for ResponseEventStream {
    type Item = Result<SseEvent, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_recv(context).map(|item| {
            item.map(|value| {
                let kind = value["type"].as_str().unwrap_or("error").to_owned();
                Ok(SseEvent::default().event(kind).data(value.to_string()))
            })
        })
    }
}

fn drain_utf8(pending: &mut Vec<u8>, finish: bool) -> String {
    let mut output = String::new();
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(text) => {
                output.push_str(text);
                pending.clear();
            }
            Err(error) => {
                let valid = error.valid_up_to();
                if valid > 0 {
                    output.push_str(std::str::from_utf8(&pending[..valid]).expect("UTF-8 prefix"));
                    pending.drain(..valid);
                }
                if let Some(invalid) = error.error_len() {
                    output.push('\u{fffd}');
                    pending.drain(..invalid);
                } else if finish {
                    output.push('\u{fffd}');
                    pending.clear();
                } else {
                    break;
                }
            }
        }
    }
    output
}

async fn send_stream_event(
    sender: &mpsc::Sender<Value>,
    sequence: &mut usize,
    kind: &'static str,
    fields: Value,
) -> bool {
    let mut value = fields
        .as_object()
        .cloned()
        .expect("event fields are an object");
    value.insert("type".to_owned(), json!(kind));
    value.insert("sequence_number".to_owned(), json!(*sequence));
    *sequence += 1;
    sender.send(Value::Object(value)).await.is_ok()
}

fn validate_live_subset(request: &CreateRequest) -> Result<(), (&'static str, &'static str)> {
    if request.tool_choice.as_ref().is_some_and(|choice| {
        choice != "auto"
            && choice != "none"
            && choice != "required"
            && choice["type"] != "function"
            && choice["type"] != "custom"
            && choice["type"] != "allowed_tools"
    }) {
        return Err((
            "tool_choice",
            "only auto, none, required, allowed_tools and forced top-level function/custom choices are connected",
        ));
    }
    if request
        .truncation
        .as_deref()
        .is_some_and(|value| value != "disabled")
    {
        return Err(("truncation", "automatic truncation is not connected yet"));
    }
    Ok(())
}

fn api_error(
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    param: Option<&'static str>,
    message: &str,
) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": kind, "param": param, "code": code}})),
    )
        .into_response()
}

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

#[derive(Debug)]
pub struct ResponseTrace {
    pub response: Value,
    pub events: Vec<Value>,
}

impl ResponseTrace {
    pub fn build(
        request: &CreateRequest,
        items: &[OutputItem],
        usage: Usage,
        id: &str,
        created_at: u64,
        completed_at: u64,
    ) -> Result<Self, String> {
        Self::build_with_terminal(request, items, usage, id, created_at, completed_at, false)
    }

    fn build_with_terminal(
        request: &CreateRequest,
        items: &[OutputItem],
        usage: Usage,
        id: &str,
        created_at: u64,
        completed_at: u64,
        incomplete: bool,
    ) -> Result<Self, String> {
        request
            .validate()
            .map_err(|(param, message)| format!("{param}: {message}"))?;
        let mut call_count = 0;
        for item in items {
            if let OutputItem::FunctionCall { name, .. } = item {
                call_count += 1;
                request.validate_tool_name(name)?;
            }
        }
        request.validate_tool_count(call_count)?;
        if !incomplete && request.tools_required() && call_count == 0 {
            return Err("required tool choice produced no tool call".into());
        }
        if items.is_empty() {
            return Err("a completed response needs an output item".to_owned());
        }
        if !id.starts_with("resp_")
            || id.len() <= 5
            || !id[5..]
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
            || completed_at < created_at
        {
            return Err("invalid response identity or timestamps".to_owned());
        }
        if usage.cached_tokens > usage.input_tokens || usage.reasoning_tokens > usage.output_tokens
        {
            return Err("usage detail counters exceed their parent count".to_owned());
        }
        let text = request
            .text
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(|error| error.to_string())?
            .unwrap_or_else(|| json!({"format": {"type": "text"}}));
        let mut response = json!({
            "id": id,
            "object": "response",
            "created_at": created_at,
            "status": "in_progress",
            "error": null,
            "incomplete_details": null,
            "instructions": request.instructions,
            "max_output_tokens": request.max_output_tokens,
            "model": request.model,
            "output": [],
            "parallel_tool_calls": request.parallel_tool_calls.unwrap_or(true),
            "previous_response_id": request.previous_response_id,
            "reasoning": request.reasoning.clone().unwrap_or_else(|| json!({"effort": null, "summary": null})),
            "store": request.store.unwrap_or(true),
            "temperature": request.temperature.unwrap_or(0.0),
            "text": text,
            "tool_choice": request.tool_choice.clone().unwrap_or_else(|| json!("auto")),
            "tools": request.tools,
            "top_p": request.top_p.unwrap_or(1.0),
            "truncation": request.truncation.as_deref().unwrap_or("disabled"),
            "usage": null,
            "user": null,
            "metadata": request.metadata.clone().unwrap_or_default(),
        });
        let mut emitter = Emitter::default();
        emitter.push("response.created", json!({"response": response}));
        emitter.push("response.in_progress", json!({"response": response}));

        let mut output = Vec::with_capacity(items.len());
        let mut all_text = String::new();
        let mut has_text = false;
        let mut call_ids = HashSet::new();
        let catalog = Catalog::new(&request.tools)?;
        let allowed_tools: HashSet<&str> = catalog
            .flat
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .collect();
        for (index, item) in items.iter().enumerate() {
            match item {
                OutputItem::Reasoning { deltas, complete } => {
                    if !complete && !incomplete {
                        return Err("unfinished reasoning needs an incomplete response".into());
                    }
                    let item_id = format!("rs_{}_{}", &id[5..], index);
                    let pending = json!({"id":item_id,"type":"reasoning","status":"in_progress","summary":[],"content":[]});
                    emitter.push(
                        "response.output_item.added",
                        json!({"response_id":id,"output_index":index,"item":pending}),
                    );
                    emitter.push("response.content_part.added", json!({"response_id":id,"item_id":item_id,"output_index":index,"content_index":0,"part":{"type":"reasoning_text","text":""}}));
                    let whole = deltas.concat();
                    for delta in deltas {
                        emitter.push("response.reasoning_text.delta", json!({"response_id":id,"item_id":item_id,"output_index":index,"content_index":0,"delta":delta}));
                    }
                    emitter.push("response.reasoning_text.done", json!({"response_id":id,"item_id":item_id,"output_index":index,"content_index":0,"text":whole}));
                    let part = json!({"type":"reasoning_text","text":whole});
                    emitter.push("response.content_part.done", json!({"response_id":id,"item_id":item_id,"output_index":index,"content_index":0,"part":part}));
                    let done = json!({"id":item_id,"type":"reasoning","status":if *complete {"completed"} else {"incomplete"},"summary":[],"content":[part]});
                    emitter.push(
                        "response.output_item.done",
                        json!({"response_id":id,"output_index":index,"item":done}),
                    );
                    output.push(done);
                }
                OutputItem::Text { deltas } => {
                    has_text = true;
                    let item_id = format!("msg_{}_{}", &id[5..], index);
                    let mut whole = String::new();
                    let pending = json!({"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []});
                    emitter.push(
                        "response.output_item.added",
                        json!({"response_id": id, "output_index": index, "item": pending}),
                    );
                    emitter.push("response.content_part.added", json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0, "part": text_part("")}));
                    for delta in deltas {
                        whole.push_str(delta);
                        emitter.push("response.output_text.delta", json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0, "delta": delta, "logprobs": []}));
                    }
                    all_text.push_str(&whole);
                    emitter.push("response.output_text.done", json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0, "text": whole, "logprobs": []}));
                    emitter.push("response.content_part.done", json!({"response_id": id, "item_id": item_id, "output_index": index, "content_index": 0, "part": text_part(&whole)}));
                    let item_status = if incomplete {
                        "incomplete"
                    } else {
                        "completed"
                    };
                    let done = json!({"id": item_id, "type": "message", "status": item_status, "role": "assistant", "content": [text_part(&whole)]});
                    emitter.push(
                        "response.output_item.done",
                        json!({"response_id": id, "output_index": index, "item": done}),
                    );
                    output.push(done);
                }
                OutputItem::FunctionCall {
                    name,
                    call_id,
                    argument_deltas,
                } => {
                    if name.is_empty() || call_id.is_empty() {
                        return Err("function calls need a name and call_id".to_owned());
                    }
                    if !allowed_tools.contains(name.as_str()) {
                        return Err(format!("function call names an undeclared tool: {name}"));
                    }
                    if !call_ids.insert(call_id) {
                        return Err("function call_id must be unique".to_owned());
                    }
                    let custom = catalog.is_custom(name);
                    let prefix = if custom { "ctc" } else { "fc" };
                    let item_id = format!("{prefix}_{}_{}", &id[5..], index);
                    let arguments = argument_deltas.concat();
                    let parsed_arguments: Value = serde_json::from_str(&arguments)
                        .map_err(|_| "function call arguments must be a JSON object")?;
                    if !parsed_arguments.is_object() {
                        return Err("function call arguments must be a JSON object".to_owned());
                    }
                    if let Some(schema) = catalog
                        .flat
                        .iter()
                        .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name))
                        .and_then(|tool| tool.get("parameters"))
                    {
                        reject_remote_refs(schema)?;
                        let validator = jsonschema::validator_for(schema).map_err(|error| {
                            format!("invalid function parameter schema: {error}")
                        })?;
                        validator.validate(&parsed_arguments).map_err(|error| {
                            format!("function call arguments violate schema: {error}")
                        })?;
                    }
                    let mut done = json!({"id": item_id, "type": "function_call", "status": "completed", "call_id": call_id, "name": name, "arguments": arguments});
                    catalog.restore(&mut done)?;
                    let field = if custom { "input" } else { "arguments" };
                    let (delta_event, done_event) = crate::response_tools::input_events(custom);
                    let mut pending = done.clone();
                    pending["status"] = json!("in_progress");
                    pending[field] = json!("");
                    emitter.push(
                        "response.output_item.added",
                        json!({"response_id":id,"output_index":index,"item":pending}),
                    );
                    let deltas = if custom {
                        vec![done["input"].as_str().expect("restored input").to_owned()]
                    } else {
                        argument_deltas.clone()
                    };
                    for delta in deltas {
                        emitter.push(delta_event, json!({"response_id":id,"item_id":item_id,"output_index":index,"delta":delta}));
                    }
                    emitter.push(done_event, json!({"response_id":id,"item_id":item_id,"output_index":index,field:done[field]}));
                    emitter.push(
                        "response.output_item.done",
                        json!({"response_id": id, "output_index": index, "item": done}),
                    );
                    output.push(done);
                }
            }
        }

        if has_text && !incomplete {
            validate_text_format(request, &all_text)?;
        }
        let total_tokens = usage
            .input_tokens
            .checked_add(usage.output_tokens)
            .ok_or("total token count overflows u64")?;

        response["status"] = json!(if incomplete {
            "incomplete"
        } else {
            "completed"
        });
        if incomplete {
            response["incomplete_details"] = json!({"reason": "max_output_tokens"});
        } else {
            response["completed_at"] = json!(completed_at);
        }
        response["output"] = json!(output);
        response["usage"] = json!({
            "input_tokens": usage.input_tokens,
            "input_tokens_details": {"cached_tokens": usage.cached_tokens},
            "output_tokens": usage.output_tokens,
            "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
            "total_tokens": total_tokens,
        });
        emitter.push(
            if incomplete {
                "response.incomplete"
            } else {
                "response.completed"
            },
            json!({"response": response}),
        );
        Ok(Self {
            response,
            events: emitter.events,
        })
    }

    pub fn sse_frames(&self) -> Vec<String> {
        self.events
            .iter()
            .map(|event| {
                format!(
                    "event: {}\ndata: {}\n\n",
                    event["type"].as_str().unwrap_or("error"),
                    event
                )
            })
            .collect()
    }
}

fn validate_text_format(request: &CreateRequest, text: &str) -> Result<(), String> {
    let Some(options) = &request.text else {
        return Ok(());
    };
    match &options.format {
        TextFormat::Text => Ok(()),
        TextFormat::JsonObject => {
            if serde_json::from_str::<Value>(text).is_ok_and(|value| value.is_object()) {
                Ok(())
            } else {
                Err("text.format requires a JSON object".to_owned())
            }
        }
        TextFormat::JsonSchema { schema, .. } => {
            reject_remote_refs(schema)?;
            let validator = jsonschema::validator_for(schema)
                .map_err(|error| format!("invalid text.format schema: {error}"))?;
            let value: Value = serde_json::from_str(text)
                .map_err(|error| format!("text.format output is not JSON: {error}"))?;
            validator
                .validate(&value)
                .map_err(|error| format!("text.format output violates schema: {error}"))
        }
    }
}

/// Whether a tool's `parameters` is a local, valid object schema. The answer depends on the schema alone, and a coding agent
/// sends the same dozen tool schemas with every request (validated three times per request), so it is remembered by the
/// schema's compact text instead of compiling a validator each time.
fn tool_schema_accepted(parameters: &Value) -> bool {
    use std::sync::{Mutex, OnceLock};
    static MEMO: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
    let key = parameters.to_string();
    let memo = MEMO.get_or_init(Default::default);
    if let Some(known) = memo.lock().ok().and_then(|memo| memo.get(&key).copied()) {
        return known;
    }
    let accepted = parameters.get("type").and_then(Value::as_str) == Some("object")
        && reject_remote_refs(parameters).is_ok()
        && jsonschema::validator_for(parameters).is_ok();
    if let Ok(mut memo) = memo.lock() {
        if memo.len() >= 512 {
            memo.clear();
        }
        memo.insert(key, accepted);
    }
    accepted
}

fn reject_remote_refs(value: &Value) -> Result<(), String> {
    match value {
        Value::Object(fields) => {
            for key in ["$ref", "$dynamicRef", "$recursiveRef"] {
                if fields
                    .get(key)
                    .and_then(Value::as_str)
                    .is_some_and(|reference| !reference.starts_with('#'))
                {
                    return Err(format!("text.format schema cannot use external {key}"));
                }
            }
            for child in fields.values() {
                reject_remote_refs(child)?;
            }
        }
        Value::Array(values) => {
            for child in values {
                reject_remote_refs(child)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn text_part(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
}

#[derive(Default)]
struct Emitter {
    events: Vec<Value>,
}

impl Emitter {
    fn push(&mut self, kind: &'static str, fields: Value) {
        let mut fields = fields
            .as_object()
            .cloned()
            .expect("event fields are an object");
        fields.insert("type".to_owned(), json!(kind));
        fields.insert("sequence_number".to_owned(), json!(self.events.len()));
        self.events.push(Value::Object(fields));
    }
}

#[cfg(test)]
mod tests;
