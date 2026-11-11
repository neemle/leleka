//! Configured deployment discovery; does not acquire a worker or imply readiness.
use axum::{
    Json,
    extract::{Path, RawQuery, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};

use crate::app::AppState;

fn record(id: &str, images: bool) -> Value {
    // No upstream creation/ownership metadata is supplied by the local config.
    // Zero is an explicit unknown timestamp sentinel; local names the deployment.
    let mut value = json!({"id":id,"object":"model","created":0,"owned_by":"local"});
    if images {
        // Only announced when the encoder runs: the text-only record keeps its documented shape.
        value["architecture"] =
            json!({"input_modalities": ["text", "image"], "output_modalities": ["text"]});
    }
    value
}

/// The model and each configured alias (`alias_of` names the model), like the Original; an engine
/// that is unloaded on purpose says so (`status`) and still lists: it loads on use.
async fn records(state: &AppState) -> Vec<Value> {
    let unloaded = state.engine.worker.read().await.state == crate::worker::WorkerState::Unloaded;
    let mark = |mut value: Value| {
        if unloaded {
            value["status"] = json!({"value": "unloaded"});
        }
        value
    };
    let Some(model) = state.model.name.as_deref() else {
        return Vec::new();
    };
    let images = state.model.vision.is_some();
    let mut out = vec![mark(record(model, images))];
    if !state.model.aliases.is_empty() {
        out[0]["aliases"] = json!(*state.model.aliases);
    }
    for alias in state.model.aliases.iter() {
        let mut value = mark(record(alias, images));
        value["alias_of"] = json!(model);
        out.push(value);
    }
    out
}

fn query_error(query: Option<String>) -> Option<Response> {
    query.filter(|q| !q.is_empty()).map(|_| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":{
                "type":"invalid_request_error","code":"unsupported_query","param":null,
                "message":"model discovery does not support query parameters"
            }})),
        )
            .into_response()
    })
}

pub async fn list(State(state): State<AppState>, RawQuery(query): RawQuery) -> Response {
    if let Some(error) = query_error(query) {
        return error;
    }
    let data = records(&state).await;
    Json(json!({"object":"list","data":data})).into_response()
}

pub async fn retrieve(
    State(state): State<AppState>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
) -> Response {
    if let Some(error) = query_error(query) {
        return error;
    }
    if let Some(found) = records(&state)
        .await
        .into_iter()
        .find(|value| value["id"] == id.as_str())
    {
        return Json(found).into_response();
    }
    (
        StatusCode::NOT_FOUND,
        Json(json!({"error":{
            "type":"invalid_request_error","code":"model_not_found","param":"model",
            "message":"the requested model is not configured on this runtime"
        }})),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::ChannelEngine;
    use crate::app::{EngineLink, ModelView};

    /// A draining gateway whose worker is restarting, with a model named `org/model : v1`.
    async fn outage_state(
        sender: tokio::sync::mpsc::Sender<crate::worker::GenerationCommand>,
    ) -> AppState {
        let state = AppState {
            engine: EngineLink {
                client: Some(ChannelEngine::shared(sender)),
                ..Default::default()
            },
            model: ModelView {
                name: Some("org/model : v1".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        state.lifecycle.set_draining(true);
        state.engine.worker.write().await.state = crate::worker::WorkerState::Restarting;
        state
    }

    /// The list and retrieve routes answer with the model, whatever the worker is doing.
    async fn check_discovery(client: &reqwest::Client, url: &str) {
        for (path, expected) in [
            (
                "/v1/models",
                json!({"object":"list","data":[
                    {"id":"org/model : v1","object":"model","created":0,"owned_by":"local"}
                ]}),
            ),
            (
                "/v1/models/org%2Fmodel%20%3A%20v1",
                json!({"id":"org/model : v1","object":"model","created":0,"owned_by":"local"}),
            ),
        ] {
            let response = client.get(format!("{url}{path}")).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
            assert_eq!(body, expected);
        }
        for (path, code) in [
            ("/v1/models/unknown", 404),
            ("/v1/models?limit=1", 400),
            ("/v1/models/unknown?x=1", 400),
        ] {
            let response = client.get(format!("{url}{path}")).send().await.unwrap();
            assert_eq!(response.status().as_u16(), code);
        }
    }

    #[tokio::test]
    async fn discovery_during_worker_outage_and_drain_never_schedules_generation() {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(1);
        let state = outage_state(sender).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = crate::app::router(state.clone());
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        check_discovery(&reqwest::Client::new(), &url).await;
        assert!(receiver.try_recv().is_err());
        assert_eq!(state.lifecycle.snapshot().requests_in_flight, 0);
        assert_eq!(state.lifecycle.snapshot().generation_jobs, 0);
        assert_eq!(
            state.engine.worker.read().await.state,
            crate::worker::WorkerState::Restarting
        );
        server.abort();
        let _ = server.await;
        let response = list(State(AppState::default()), RawQuery(None)).await;
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            json!({"object":"list","data":[]})
        );
    }
}
