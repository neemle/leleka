//! `ResponseStore` over the in-memory `ResponseHistory` and, when `response_history_dir` is set, its disk snapshot
//! (`history_store`). The history keeps the rules (64 entries, byte limit, snapshot checksum); this file only puts it
//! behind the port and decides which calls may block (a durable commit runs on the blocking pool).

use super::{Arc, ResponseHistory, RwLock, Value};
#[cfg(test)]
use super::{Effort, Map, Message, Role};
use crate::ports::{
    BoxFuture, ResponseStore, SharedResponseStore, response_store::InputItemsQuery,
};

pub struct HistoryResponseStore {
    history: Arc<RwLock<ResponseHistory>>,
}

impl HistoryResponseStore {
    pub fn new(history: ResponseHistory) -> Self {
        Self {
            history: Arc::new(RwLock::new(history)),
        }
    }

    pub fn shared(history: ResponseHistory) -> SharedResponseStore {
        Arc::new(Self::new(history))
    }
}

impl ResponseStore for HistoryResponseStore {
    fn transcript<'a>(&'a self, id: &'a str, model: &'a str) -> BoxFuture<'a, Option<Vec<Value>>> {
        Box::pin(async move {
            self.history
                .read()
                .await
                .get(id, model)
                .map(<[Value]>::to_vec)
        })
    }

    fn response<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Option<Value>> {
        Box::pin(async move {
            let history = self.history.read().await;
            history.entries.get(id).map(|entry| entry.response.clone())
        })
    }

    fn input_page<'a>(
        &'a self,
        id: &'a str,
        query: &'a InputItemsQuery,
    ) -> BoxFuture<'a, Option<Result<Value, &'static str>>> {
        Box::pin(async move {
            let history = self.history.read().await;
            let entry = history.entries.get(id)?;
            Some(entry.input_page(id, query))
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
            let mut guard = self.history.clone().write_owned().await;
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
        })
    }

    fn count(&self) -> BoxFuture<'_, usize> {
        Box::pin(async move { self.history.read().await.entries.len() })
    }

    fn delete<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<bool, &'static str>> {
        Box::pin(async move {
            let mut guard = self.history.clone().write_owned().await;
            let target = id.to_owned();
            tokio::task::spawn_blocking(move || guard.delete_committed(&target))
                .await
                .map_err(|_| "history storage task failed")?
        })
    }
}
