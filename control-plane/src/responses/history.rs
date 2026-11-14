//! The in-memory response history (64 entries, a byte limit) and its checksummed disk snapshot, and the paging of a
//! stored response's input items.

use super::{Arc, Deserialize, HashMap, InputItemsQuery, Query, Serialize, Value, VecDeque, json};
#[cfg(test)]
use super::{Effort, Map, Message, Role};

mod pages;
mod restore;

pub(super) const MAX_STORED_RESPONSES: usize = 64;
pub(super) const MAX_HISTORY_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Default)]
pub struct ResponseHistory {
    pub(super) entries: HashMap<String, Arc<StoredResponse>>,
    pub(super) order: VecDeque<String>,
    pub(super) bytes: usize,
    pub(super) store: Option<Arc<crate::history_store::Store>>,
}

/// A response to store: its id, the model it came from, the input that asked for it and its body.
#[derive(Clone, Copy)]
pub(super) struct Exchange<'a> {
    pub(super) id: &'a str,
    pub(super) model: &'a str,
    pub(super) input: &'a Value,
    pub(super) response: &'a Value,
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
            for entry in restore::decode_snapshot(&bytes)? {
                restore::restore_entry(&mut history, entry)?;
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
        let exchange = Exchange {
            id,
            model,
            input,
            response,
        };
        if self.store.is_none() {
            return self.insert_with_limit(exchange, MAX_HISTORY_BYTES);
        }
        let mut candidate = self.clone();
        candidate.insert_with_limit(exchange, MAX_HISTORY_BYTES)?;
        candidate.persist()?;
        *self = candidate;
        Ok(())
    }

    pub(super) fn insert_with_limit(
        &mut self,
        exchange: Exchange<'_>,
        limit: usize,
    ) -> Result<(), &'static str> {
        let Exchange {
            id,
            model,
            input,
            response,
        } = exchange;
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
        let start = self.page_start(&prefix, options.after.as_deref(), descending)?;
        let limit = options.limit.unwrap_or(20);
        let count = self.input_len.saturating_sub(start).min(limit);
        let mut data = Vec::with_capacity(count);
        for position in start..start + count {
            let index = if descending {
                self.input_len - 1 - position
            } else {
                position
            };
            data.push(self.projected_item(&prefix, index)?);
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
