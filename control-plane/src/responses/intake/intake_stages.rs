//! The stages of request intake: the body decode, the model check, the previous-response transcript, the render and the
//! tokenization, and the picture marks.

use super::{
    AppState, CreateRequest, Family, IMAGE_PAD, Response, SharedCodec, StatusCode, Tokenizer, VISION_START, Value,
    api_error, append_input, harmony_prompt, render_request,
};
#[cfg(test)]
use super::{Effort, Map, Message, Role, prompt};

/// An error answer as the `Box<Response>` the intake stages return.
pub(super) fn refuse(
    status: StatusCode,
    kind: &'static str,
    code: &'static str,
    param: Option<&'static str>,
    message: &str,
) -> Box<Response> {
    Box::new(api_error(status, kind, code, param, message))
}

/// A tokenization failure that is the server's, not the client's.
fn tokenization_failed(message: String) -> Box<Response> {
    refuse(
        StatusCode::INTERNAL_SERVER_ERROR,
        "server_error",
        "tokenization_failed",
        None,
        &message,
    )
}

/// The body as the request type, timed as the stage `request_decode`.
pub(super) fn decode_request(body: Value) -> Result<CreateRequest, Box<Response>> {
    let _decode = crate::stage_trace::span("request_decode");
    serde_json::from_value(body).map_err(|error| {
        refuse(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            None,
            &error.to_string(),
        )
    })
}

/// The request names a model this runtime does not serve.
pub(super) fn check_model(state: &AppState, request: &CreateRequest) -> Result<(), Box<Response>> {
    let unserved = state.model.name.as_ref().is_some_and(|model| {
        model != &request.model && !state.model.aliases.contains(&request.model)
    });
    if unserved {
        return Err(refuse(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            Some("model"),
            "the requested model is not served by this runtime",
        ));
    }
    Ok(())
}

/// With `previous_response_id`, the stored transcript goes in front of the new input.
pub(super) async fn resolve_previous(
    state: &AppState,
    request: &mut CreateRequest,
) -> Result<(), Box<Response>> {
    let Some(previous) = &request.previous_response_id else {
        return Ok(());
    };
    let saved = state
        .services
        .responses
        .transcript(previous, &request.model)
        .await;
    let Some(mut transcript) = saved else {
        return Err(refuse(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "response_not_found",
            Some("previous_response_id"),
            "the previous response is unavailable or belongs to a different model",
        ));
    };
    append_input(&mut transcript, &request.input);
    request.input = Value::Array(transcript);
    Ok(())
}

/// The Qwen path renders through the chat template with the control-token marks and may carry pictures; the
/// Harmony renderer of gpt-oss has no pictures.
pub(super) fn render_prompt(
    tokenizer: &SharedCodec,
    request: &CreateRequest,
) -> Result<(String, Vec<String>), Box<Response>> {
    let rendered = crate::stage_trace::time("render", || match tokenizer.family() {
        Family::Qwen35 => {
            let qwen = tokenizer
                .qwen()
                .ok_or_else(|| "the Qwen family needs the Qwen tokenizer".to_owned())?;
            render_request(request, qwen.marks())
        }
        Family::GptOss => harmony_prompt::render(request).map(|prompt| (prompt, Vec::new())),
    });
    rendered.map_err(|message| {
        refuse(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_prompt",
            Some("input"),
            &message,
        )
    })
}

/// The one tokenization of a prompt, for generation and for counting: the template's own markers are special
/// tokens, the control-token text inside the messages (marked by `render_request`) is ordinary text.
pub(super) async fn tokenize_prompt(
    tokenizer: SharedCodec,
    prompt: String,
) -> Result<(Vec<u32>, String), Box<Response>> {
    let _tokenize = crate::stage_trace::span("tokenize");
    let joined = tokio::task::spawn_blocking(move || {
        tokenizer.encode_prompt(&prompt).map(|ids| (ids, prompt))
    })
    .await;
    match joined {
        Ok(Ok(encoded)) => Ok(encoded),
        Ok(Err(message)) => Err(refuse(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "tokenization_failed",
            Some("input"),
            &message,
        )),
        Err(error) => Err(tokenization_failed(error.to_string())),
    }
}

/// The token ids the picture expansion needs: the pad, the vision start and the literal text of the pad.
pub(super) struct ImageMarks {
    pub(super) pad: u32,
    pub(super) start: u32,
    pub(super) literal: Vec<u32>,
}

fn first_token(tokenizer: &Tokenizer, text: &str) -> Result<u32, String> {
    let ids = tokenizer.encode(text, true).map_err(|e| e.to_string())?;
    ids.first()
        .copied()
        .ok_or_else(|| format!("{text} has no token"))
}

pub(super) fn image_marks(tokenizer: &Tokenizer) -> Result<ImageMarks, Box<Response>> {
    let pad = first_token(tokenizer, IMAGE_PAD).map_err(tokenization_failed)?;
    let start = first_token(tokenizer, VISION_START).map_err(tokenization_failed)?;
    let literal = tokenizer
        .encode(IMAGE_PAD, false)
        .map_err(|e| tokenization_failed(e.to_string()))?;
    Ok(ImageMarks {
        pad,
        start,
        literal,
    })
}

/// The request carries pictures and no vision encoder is configured.
pub(super) fn no_encoder() -> Box<Response> {
    refuse(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "images_unsupported",
        Some("input"),
        concat!(
            "this server was started without the vision encoder (run setup again and choose 'vision'), ",
            "so it cannot read images"
        ),
    )
}

/// The expansion of the picture pads refused the prompt.
pub(super) fn invalid_prompt(message: &str) -> Box<Response> {
    refuse(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "invalid_prompt",
        Some("input"),
        message,
    )
}
