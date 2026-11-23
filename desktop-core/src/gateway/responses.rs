//! The `/v1/responses` path of the pool gateway: authorizes the caller, picks a ready deployment that has the
//! capabilities the request needs, queues for a free worker and forwards the request upstream (streamed or buffered).
//! It also holds `serve`, which binds the listener. A separate file because it owns the per-request flow.
// The error value is the finished HTTP response: it is returned as it is, so it is large by design.
#![allow(clippy::result_large_err)]

use crate::clock::{Clock, RuntimeClock};
use super::{
    AdmissionError, Body, Bytes, Config, Duration, Gateway, HashSet, HeaderMap, InFlight, IntoResponse, Response,
    State, StatusCode, StreamExt, Terminal, Value, error, required_caps,
};

mod relay;
mod request;
mod upstream;

use relay::{buffer_body, relay_stream};
use request::{admit, parse_request, select_deployments};
use upstream::{response_headers, send_upstream, stream_kind};

pub(super) async fn responses(State(g): State<Gateway>, h: HeaderMap, body: Bytes) -> Response {
    if !g.authorized(&h) {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match forward(g, body).await {
        Ok(response) | Err(response) => response,
    }
}

async fn forward(g: Gateway, body: Bytes) -> Result<Response, Response> {
    let mut v = parse_request(&body)?;
    let eligible = select_deployments(&g, &v)?;
    let mut guard = admit(&g, eligible).await?;
    let worker = guard.worker;
    let d = &g.0.config.deployments[worker];
    v["model"] = Value::String(d.model.clone());
    let streaming = v.get("stream") == Some(&Value::Bool(true));
    let deadline =
        RuntimeClock.now() + Duration::from_millis(g.0.config.request_timeout_ms);
    let response = send_upstream(&g, worker, &v, deadline).await?;
    let code = response.status();
    let is_sse = stream_kind(&response, code, streaming)?;
    let mut result = if streaming && code.is_success() {
        relay_stream(response, guard, deadline)
    } else {
        buffer_body(&g, response, &mut guard, deadline).await?
    };
    response_headers(&mut result, is_sse, &d.id);
    Ok(result)
}

pub async fn serve(config: Config) -> Result<(), Box<dyn std::error::Error>> {
    let address = config.listen;
    let g = Gateway::new(config)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    leleka_obs::emit_always(
        leleka_obs::Level::Info,
        "gateway",
        "listening",
        &[
            ("addr", listener.local_addr()?.to_string().as_str().into()),
            ("msg", "Strata pool listening".into()),
        ],
    );
    axum::serve(listener, g.router())
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
