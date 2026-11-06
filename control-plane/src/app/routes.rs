//! The route table: which handler serves which path, behind which middleware.

#[allow(unused_imports)]
use super::*;

pub fn router(state: AppState) -> Router {
    let observe = crate::request_log::Observe {
        model: state.model.name.clone(),
        memory: state.model.memory.clone(),
        clock: state.services.clock.clone(),
    };
    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/status", get(status))
        .route("/metrics", get(metrics))
        .route("/api/health", get(crate::server_api::api_health))
        .route("/props", get(crate::server_api::props))
        .route("/slots", get(crate::server_api::slots))
        .route("/v1/status", get(crate::server_api::v1_status))
        .route("/v1/prefix_match", post(crate::server_api::v1_prefix_match))
        .route("/v1/reconfigure", post(crate::server_api::v1_reconfigure))
        .route("/mcp", get(crate::server_api::mcp_status))
        .route(
            "/settings",
            get(crate::server_api::settings_get).post(crate::server_api::settings_post),
        )
        .route("/load", post(crate::server_api::load_post))
        .route("/unload", post(crate::server_api::unload_post))
        .route("/v1/load", post(crate::server_api::v1_load))
        .route("/v1/unload", post(crate::server_api::v1_unload))
        .route("/models", get(crate::models_api::list))
        .route("/v1/models", get(crate::models_api::list))
        .route("/v1/models/{id}", get(crate::models_api::retrieve))
        .route(
            "/v1/responses",
            post(responses::create_route)
                .layer(middleware::from_fn_with_state(
                    state.lifecycle.clone(),
                    crate::lifecycle::admit,
                ))
                .layer(middleware::from_fn_with_state(
                    state.services.monitor.clone(),
                    crate::request_monitor::capture,
                ))
                .layer(middleware::from_fn_with_state(
                    observe.clone(),
                    crate::request_log::observe,
                )),
        )
        .route(
            "/v1/responses/input_tokens",
            post(responses::count_input_tokens).layer(middleware::from_fn_with_state(
                state.lifecycle.clone(),
                crate::lifecycle::admit,
            )),
        )
        .route(
            "/v1/chat/completions",
            post(crate::chat::create)
                .layer(middleware::from_fn_with_state(
                    state.lifecycle.clone(),
                    crate::lifecycle::admit,
                ))
                .layer(middleware::from_fn_with_state(
                    state.services.monitor.clone(),
                    crate::request_monitor::capture,
                ))
                .layer(middleware::from_fn_with_state(
                    observe.clone(),
                    crate::request_log::observe,
                )),
        )
        .route(
            "/v1/messages/count_tokens",
            post(crate::messages::count_tokens)
                .layer(middleware::from_fn_with_state(
                    state.lifecycle.clone(),
                    crate::lifecycle::admit,
                ))
                .layer(middleware::from_fn(crate::messages::protocol)),
        )
        .route(
            "/v1/messages",
            post(crate::messages::create)
                .layer(middleware::from_fn_with_state(
                    state.lifecycle.clone(),
                    crate::lifecycle::admit,
                ))
                .layer(middleware::from_fn(crate::messages::protocol))
                .layer(middleware::from_fn_with_state(
                    state.services.monitor.clone(),
                    crate::request_monitor::capture,
                ))
                .layer(middleware::from_fn_with_state(
                    observe.clone(),
                    crate::request_log::observe,
                )),
        )
        .route("/api/requests", get(crate::server_api::api_requests))
        .route("/admin/lifecycle", get(lifecycle_status))
        .route(
            "/v1/responses/{id}",
            get(responses::retrieve).delete(responses::delete),
        )
        .route(
            "/v1/responses/{id}/input_items",
            get(responses::input_items),
        )
        .route("/admin/drain", post(drain))
        .route("/admin/resume", post(resume))
        .fallback(crate::server_api::not_found)
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            state.http.api_key.clone(),
            crate::auth::authorize,
        ))
        // Outermost: a browser's credential-less preflight is answered before authentication.
        .layer(middleware::from_fn_with_state(
            state.http.cors.clone(),
            crate::server_api::cors_layer,
        ))
        .with_state(state)
}
