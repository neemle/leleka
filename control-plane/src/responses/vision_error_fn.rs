//! Moved out of the parent module by STRA-338: fn vision_error, fn expand_images, fn prepare_input_tokens, fn count_input_tokens, fn log_generation_failure, fn debug_failed_output.

#[allow(unused_imports)]
use super::*;

pub(super) fn vision_error(error: crate::vision::VisionError) -> Box<Response> {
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
pub(super) async fn expand_images(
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
pub(super) async fn prepare_input_tokens(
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
pub(super) fn log_generation_failure(message: &str) {
    crate::elog!("generation failed: {message}");
}

pub(super) fn debug_failed_output() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_DEBUG_FAILED_OUTPUT").is_some_and(|v| v == "1"))
}
