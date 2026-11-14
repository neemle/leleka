//! Message content and picture parts of a chat request.

use super::{Content, Invalid, Value, json};

pub(crate) fn invalid(param: &'static str, message: &'static str) -> Invalid {
    (param, message)
}

impl Content {
    pub(crate) fn text(self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text),
            Self::Parts(_) => None,
        }
    }

    pub(crate) fn into_value(self) -> Value {
        match self {
            Self::Text(text) => Value::String(text),
            Self::Parts(parts) => Value::Array(parts),
        }
    }
}

fn bad_image() -> Invalid {
    invalid(
        "messages",
        "image_url parts need an image_url of text or {url, detail}",
    )
}

/// An `image_url` part (`serve/frontend.py` `_image_source`): `"image_url": {"url": ..., "detail": ...}` or the bare
/// string. The source itself is checked when it is read, so an empty one fails there with the Python server's words.
pub(crate) fn image_part(part: &serde_json::Map<String, Value>) -> Result<Value, Invalid> {
    if part
        .keys()
        .any(|k| !matches!(k.as_str(), "type" | "image_url"))
    {
        return Err(bad_image());
    }
    let url = match part.get("image_url") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(url)) => url.clone(),
        Some(Value::Object(object)) => image_object_url(object)?,
        _ => return Err(bad_image()),
    };
    Ok(json!({"type": "input_image", "image_url": url}))
}

/// The `{url, detail}` form of an image source.
fn image_object_url(object: &serde_json::Map<String, Value>) -> Result<String, Invalid> {
    if object
        .keys()
        .any(|k| !matches!(k.as_str(), "url" | "detail"))
    {
        return Err(bad_image());
    }
    match object.get("url") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(url)) => Ok(url.clone()),
        _ => Err(bad_image()),
    }
}

/// One content part: a picture in the Responses shape, or a piece of text.
enum Piece {
    Picture(Value),
    Text(String),
}

fn content_part(part: &Value, role: &str) -> Result<Piece, Invalid> {
    let object = part
        .as_object()
        .ok_or(invalid("messages", "content must contain text parts"))?;
    if part["type"] == "image_url" {
        if role != "user" {
            return Err(invalid(
                "messages",
                "image content is only supported in user messages",
            ));
        }
        return Ok(Piece::Picture(image_part(object)?));
    }
    if object.len() != 2 || part["type"] != "text" {
        return Err(invalid(
            "messages",
            "only text and image_url content parts are supported",
        ));
    }
    let piece = part["text"]
        .as_str()
        .ok_or(invalid("messages", "text part needs a string"))?;
    Ok(Piece::Text(piece.to_owned()))
}

fn content_parts(parts: Vec<Value>, role: &str) -> Result<Content, Invalid> {
    let mut text = String::new();
    let mut listed = Vec::new();
    let mut pictures = false;
    for part in parts {
        match content_part(&part, role)? {
            Piece::Picture(picture) => {
                pictures = true;
                listed.push(picture);
            }
            Piece::Text(piece) => {
                text.push_str(&piece);
                listed.push(json!({"type": "input_text", "text": piece}));
            }
        }
    }
    Ok(if pictures {
        Content::Parts(listed)
    } else {
        Content::Text(text)
    })
}

pub(crate) fn content(value: Option<Value>, role: &str) -> Result<Option<Content>, Invalid> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(Content::Text(s))),
        Some(Value::Array(parts)) => content_parts(parts, role).map(Some),
        _ => Err(invalid("messages", "content must be text or text parts")),
    }
}
