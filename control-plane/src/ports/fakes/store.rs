use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use serde_json::{Value, json};

use crate::ports::{BoxFuture, ResponseStore, response_store::InputItemsQuery};

/// A response store that keeps everything and persists nothing. It lists the inserts, so a test can see whether a
/// request was stored.
/// Model, transcript and response object of a stored response.
type Stored = (String, Vec<Value>, Value);

#[derive(Default)]
pub struct MemoryResponseStore {
    entries: Mutex<HashMap<String, Stored>>,
    inserted: Mutex<Vec<String>>,
    failing: AtomicBool,
}

impl MemoryResponseStore {
    /// Ids in the order they were inserted.
    pub fn inserted(&self) -> Vec<String> {
        self.inserted.lock().unwrap().clone()
    }

    /// Make every insert fail, as a full disk would.
    pub fn fail_inserts(&self) {
        self.failing.store(true, Ordering::Relaxed);
    }
}

impl ResponseStore for MemoryResponseStore {
    fn transcript<'a>(&'a self, id: &'a str, model: &'a str) -> BoxFuture<'a, Option<Vec<Value>>> {
        Box::pin(async move {
            let entries = self.entries.lock().unwrap();
            let (stored_model, transcript, _) = entries.get(id)?;
            (stored_model == model).then(|| transcript.clone())
        })
    }

    fn response<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Option<Value>> {
        Box::pin(async move { Some(self.entries.lock().unwrap().get(id)?.2.clone()) })
    }

    fn input_page<'a>(
        &'a self,
        id: &'a str,
        _query: &'a InputItemsQuery,
    ) -> BoxFuture<'a, Option<Result<Value, &'static str>>> {
        Box::pin(async move {
            let entries = self.entries.lock().unwrap();
            let (_, transcript, _) = entries.get(id)?;
            Some(Ok(json!({"object": "list", "data": transcript})))
        })
    }

    fn insert<'a>(
        &'a self,
        id: &'a str,
        model: &'a str,
        input: &'a Value,
        response: &'a Value,
    ) -> BoxFuture<'a, Result<(), &'static str>> {
        Box::pin(async move {
            if self.failing.load(Ordering::Relaxed) {
                return Err("fake storage failure");
            }
            let mut transcript = input.as_array().cloned().unwrap_or_default();
            if let Some(text) = input.as_str() {
                transcript.push(json!({"role": "user", "content": text}));
            }
            transcript.extend(response["output"].as_array().cloned().unwrap_or_default());
            let entry = (model.to_owned(), transcript, response.clone());
            self.entries.lock().unwrap().insert(id.to_owned(), entry);
            self.inserted.lock().unwrap().push(id.to_owned());
            Ok(())
        })
    }

    fn count(&self) -> BoxFuture<'_, usize> {
        Box::pin(async move { self.entries.lock().unwrap().len() })
    }

    fn delete<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<bool, &'static str>> {
        Box::pin(async move { Ok(self.entries.lock().unwrap().remove(id).is_some()) })
    }
}
