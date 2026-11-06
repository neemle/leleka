//! The in-memory response history (64 entries, a byte limit) and its checksummed disk snapshot, and the paging of a
//! stored response's input items.

#[allow(unused_imports)]
use super::*;

pub(super) const MAX_STORED_RESPONSES: usize = 64;
pub(super) const MAX_HISTORY_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Default)]
pub struct ResponseHistory {
    pub(super) entries: HashMap<String, Arc<StoredResponse>>,
    pub(super) order: VecDeque<String>,
    pub(super) bytes: usize,
    pub(super) store: Option<Arc<crate::history_store::Store>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredResponse {
    pub(super) model: String,
    pub(super) transcript: Vec<Value>,
    pub(super) input_len: usize,
    pub(super) response: Value,
    pub(super) bytes: usize,
}

/// The transcript a response continues from (its input items, then its output items) and the length of the input part.
fn transcript_of(input: &Value, response: &Value) -> (Vec<Value>, usize) {
    let mut transcript = Vec::new();
    append_input(&mut transcript, input);
    let input_len = transcript.len();
    if let Some(items) = response["output"].as_array() {
        transcript.extend(items.iter().cloned());
    }
    (transcript, input_len)
}

/// The bytes a stored response takes: its serialized transcript plus its serialized body.
fn stored_size(transcript: &[Value], response: &Value) -> Result<usize, &'static str> {
    serde_json::to_vec(transcript)
        .map_err(|_| "response transcript cannot be serialized")?
        .len()
        .checked_add(
            serde_json::to_vec(response)
                .map_err(|_| "response cannot be serialized")?
                .len(),
        )
        .ok_or("response storage size overflow")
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
        let parts = transcript_of(input, response);
        let bytes = stored_size(&parts.0, response)?;
        if bytes > limit {
            return Err("response and transcript exceed the in-memory history limit");
        }
        if self.entries.contains_key(id) {
            return Err("response ID already exists in history");
        }
        self.make_room(bytes, limit);
        self.store(id, (model, response), parts, bytes);
        Ok(())
    }

    /// Add the response `id` (its model and body, its transcript and the input length) as the newest one.
    fn store(
        &mut self,
        id: &str,
        (model, response): (&str, &Value),
        (transcript, input_len): (Vec<Value>, usize),
        bytes: usize,
    ) {
        self.bytes += bytes;
        self.order.push_back(id.to_owned());
        let entry = StoredResponse {
            model: model.to_owned(),
            transcript,
            input_len,
            response: response.clone(),
            bytes,
        };
        self.entries.insert(id.to_owned(), Arc::new(entry));
    }

    /// Drop the oldest responses until one more of `bytes` fits under the count and byte limits.
    fn make_room(&mut self, bytes: usize, limit: usize) {
        while self.entries.len() >= MAX_STORED_RESPONSES || self.bytes.saturating_add(bytes) > limit
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.bytes -= removed.bytes;
            }
        }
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

impl StoredResponse {
    pub(super) fn input_page(
        &self,
        id: &str,
        options: &InputItemsQuery,
    ) -> Result<Value, &'static str> {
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

impl InputItemsQuery {
    pub(super) fn parse(query: Option<&str>) -> Result<Self, &'static str> {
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

pub(super) fn append_input(transcript: &mut Vec<Value>, input: &Value) {
    if let Some(items) = input.as_array() {
        transcript.extend(items.iter().cloned());
    } else if let Some(text) = input.as_str() {
        transcript.push(json!({"role":"user","content":text}));
    }
}
