//! Request intake: the body read as traced JSON, the decode, validation and model check of a create request, and the
//! prompt prepared for the engine (token ids, with every picture expanded to its rows).

#[allow(unused_imports)]
use super::*;

/// `Json<Value>` with the body read and parse timed as the stage `http_body_json`; same rejections.
pub struct TracedJson(pub Json<Value>);

/// A request's prompt as the engine reads it: token ids (every image already expanded to its rows) and, with
/// pictures, the embeddings file `GENI` takes.
pub(super) struct Prepared {
    pub(super) token_ids: Vec<u32>,
    /// What `token_ids` is the encoding of (absent once pictures were expanded into the ids). Control-token text inside the
    /// messages is still marked (`LiteralMarks`); a consumer that tokenizes it again must use `Tokenizer::encode_marked`.
    pub(super) prompt_text: Option<Arc<str>>,
    pub(super) embeddings: Option<String>,
    pub(super) keep: crate::vision::Keep,
}

pub(super) const IMAGE_PAD: &str = "<|image_pad|>";
pub(super) const VISION_START: &str = "<|vision_start|>";

/// The engines refuse a request unless `prompt + max_new + 8 <= context`.
pub(super) const CONTEXT_MARGIN_TOKENS: usize = 8;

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

pub(super) fn parse_request(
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
    if state.model.name.as_ref().is_some_and(|model| {
        model != &request.model && !state.model.aliases.contains(&request.model)
    }) {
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

/// `Service.prepare`'s image branch: encode the pictures (in turn with the engine), then turn each
/// `<|image_pad|>` the template wrote for one into one pad per image token.
pub(super) async fn expand_images(
    state: &AppState,
    tokenizer: &Tokenizer,
    ids: Vec<u32>,
    images: &[String],
) -> Result<Prepared, Box<Response>> {
    let Some(vision) = &state.model.vision else {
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
    let encoded = vision.encode_all(images).await.map_err(vision_error)?;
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
pub(super) async fn prepare_input_tokens(
    state: &AppState,
    request: &mut CreateRequest,
    tokenizer: Arc<dyn TextCodec>,
    encode_images: bool,
) -> Result<Prepared, Box<Response>> {
    if let Some(previous) = &request.previous_response_id {
        let Some(saved) = state
            .services
            .responses
            .transcript(previous, &request.model)
            .await
        else {
            return Err(Box::new(api_error(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "response_not_found",
                Some("previous_response_id"),
                "the previous response is unavailable or belongs to a different model",
            )));
        };
        let mut transcript = saved;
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

/// The answer when no tokenizer is configured, so input tokens cannot be counted.
fn counting_unavailable() -> Response {
    api_error(
        StatusCode::NOT_IMPLEMENTED,
        "server_error",
        "inference_adapter_missing",
        None,
        "configure tokenizer_dir to enable input token counting",
    )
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
    let Some(tokenizer) = &state.model.tokenizer else {
        return counting_unavailable();
    };
    match prepare_input_tokens(&state, &mut request, tokenizer.clone(), false).await {
        Ok(prepared) => Json(
            json!({"object": "response.input_tokens", "input_tokens": prepared.token_ids.len()}),
        )
        .into_response(),
        Err(error) => *error,
    }
}
