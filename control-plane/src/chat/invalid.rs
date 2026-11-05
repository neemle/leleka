//! Moved out of the parent module by STRA-338: fn invalid, impl Content, fn image_part, fn content.

#[allow(unused_imports)]
use super::*;

pub(super) fn invalid(param: &'static str, message: &'static str) -> Invalid {
    (param, message)
}

impl Content {
    pub(super) fn text(self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text),
            Self::Parts(_) => None,
        }
    }

    pub(super) fn into_value(self) -> Value {
        match self {
            Self::Text(text) => Value::String(text),
            Self::Parts(parts) => Value::Array(parts),
        }
    }
}

/// An `image_url` part (`serve/frontend.py` `_image_source`): `"image_url": {"url": ..., "detail": ...}` or the bare
/// string. The source itself is checked when it is read, so an empty one fails there with the Python server's words.
pub(super) fn image_part(part: &serde_json::Map<String, Value>) -> Result<Value, Invalid> {
    let bad = || {
        invalid(
            "messages",
            "image_url parts need an image_url of text or {url, detail}",
        )
    };
    if part
        .keys()
        .any(|k| !matches!(k.as_str(), "type" | "image_url"))
    {
        return Err(bad());
    }
    let url = match part.get("image_url") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(url)) => url.clone(),
        Some(Value::Object(object)) => {
            if object
                .keys()
                .any(|k| !matches!(k.as_str(), "url" | "detail"))
            {
                return Err(bad());
            }
            match object.get("url") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(url)) => url.clone(),
                _ => return Err(bad()),
            }
        }
        _ => return Err(bad()),
    };
    Ok(json!({"type": "input_image", "image_url": url}))
}

pub(super) fn content(value: Option<Value>, role: &str) -> Result<Option<Content>, Invalid> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(Content::Text(s))),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            let mut listed = Vec::new();
            let mut pictures = false;
            for part in parts {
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
                    pictures = true;
                    listed.push(image_part(object)?);
                    continue;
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
                text.push_str(piece);
                listed.push(json!({"type": "input_text", "text": piece}));
            }
            Ok(Some(if pictures {
                Content::Parts(listed)
            } else {
                Content::Text(text)
            }))
        }
        _ => Err(invalid("messages", "content must be text or text parts")),
    }
}
