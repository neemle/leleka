//! Moved out of the parent module by STRA-338: fn set_tool_call_recovery, fn tool_options, impl ResponseHistory, fn store_response, fn resource_not_found.

#[allow(unused_imports)]
use super::*;

/// Turn the experimental recovery of drifted tool-call forms on or off for the rest of the process.
pub fn set_tool_call_recovery(on: bool) {
    TOOL_CALL_RECOVERY.store(on, Ordering::Relaxed);
}

/// How tool calls are read: `natural_stop` as the generation ended, recovery as configured.
pub(super) fn tool_options(natural_stop: bool) -> tool_output::Options {
    tool_output::Options {
        natural_stop,
        recovery: TOOL_CALL_RECOVERY.load(Ordering::Relaxed),
    }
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

    pub(super) fn persist(&self) -> Result<(), &'static str> {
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

    pub(super) fn get(&self, id: &str, model: &str) -> Option<&[Value]> {
        let response = self.entries.get(id)?;
        (response.model == model).then_some(response.transcript.as_slice())
    }

    pub(super) fn insert(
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

    pub(super) fn insert_with_limit(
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

    pub(super) fn delete_committed(&mut self, id: &str) -> Result<bool, &'static str> {
        let mut candidate = self.clone();
        if !candidate.remove(id) {
            return Ok(false);
        }
        candidate.persist()?;
        *self = candidate;
        Ok(true)
    }

    pub(super) fn remove(&mut self, id: &str) -> bool {
        let Some(removed) = self.entries.remove(id) else {
            return false;
        };
        self.bytes -= removed.bytes;
        self.order.retain(|entry| entry != id);
        true
    }
}

pub(super) async fn store_response(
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

pub(super) fn resource_not_found() -> Response {
    api_error(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "response_not_found",
        Some("response_id"),
        "the stored response is unavailable",
    )
}
