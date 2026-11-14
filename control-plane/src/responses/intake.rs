//! Request intake: the body read as traced JSON, the decode, validation and model check of a create request, and the
//! prompt prepared for the engine (token ids, with every picture expanded to its rows).

use super::{
    AppState, Arc, CreateRequest, Family, IntoResponse, Json, JsonRejection, Response, SharedCodec, State, StatusCode,
    TextCodec, Tokenizer, Value, api_error, append_input, harmony_prompt, json, render_request, validate_live_subset,
    vision_error,
};
#[cfg(test)]
use super::{Effort, Map, Message, Role, prompt};

mod intake_stages;
use intake_stages::{
    check_model, decode_request, image_marks, invalid_prompt, no_encoder, refuse, render_prompt,
    resolve_previous, tokenize_prompt,
};

/// `Json<Value>` with the body read and parse timed as the stage `http_body_json`; same rejections.
pub struct TracedJson(pub Json<Value>);

/// A request's prompt as the engine reads it: token ids (every image already expanded to its rows) and, with
/// pictures, the embeddings file `GENI` takes.
pub(super) struct Prepared {
    pub(super) token_ids: Vec<u32>,
    /// What `token_ids` is the encoding of (absent once pictures were expanded into the ids). Control-token text inside
    /// the messages is still marked (`LiteralMarks`); a consumer that tokenizes it again must use
    /// `Tokenizer::encode_marked`.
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
    let Json(body) = body.map_err(|error| {
        refuse(
            error.status(),
            "invalid_request_error",
            "invalid_json",
            None,
            &error.to_string(),
        )
    })?;
    let request = decode_request(body)?;
    let validated = crate::stage_trace::time("request_validate", || request.validate());
    if let Err((param, message)) = validated {
        return Err(refuse(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            Some(param),
            message,
        ));
    }
    check_model(state, &request)?;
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
        return Err(no_encoder());
    };
    let marks = image_marks(tokenizer)?;
    // Encode only while the engine is idle: the engine and the image encoder are separate processes that must
    // not run on the GPU at the same time.
    let encoded = vision.encode_all(images).await.map_err(vision_error)?;
    let counts: Vec<usize> = encoded.iter().map(|image| image.tokens).collect();
    let expanded = leleka_serving_policy::vision::expand_image_pads(
        &ids,
        marks.pad,
        marks.start,
        &marks.literal,
        &counts,
    );
    let token_ids = expanded.map_err(|message| invalid_prompt(&message))?;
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
    resolve_previous(state, request).await?;
    let (prompt, images) = render_prompt(&tokenizer, request)?;
    let (token_ids, prompt) = tokenize_prompt(tokenizer.clone(), prompt).await?;
    if images.is_empty() || !encode_images {
        return Ok(Prepared {
            token_ids,
            prompt_text: Some(Arc::from(prompt)),
            embeddings: None,
            keep: Default::default(),
        });
    }
    let Some(qwen) = tokenizer.qwen() else {
        return Err(refuse(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "images_unsupported",
            Some("input"),
            "this model family cannot read images",
        ));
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
