//! CORS and the "own page" guard (issue #321 of the Original): `Handler._cors`, `do_OPTIONS`,
//! `Handler._own_page` and `origins_of` in `serve/server.py`.
//!
//! * `cors_origins`: browser pages of these origins may call `/v1/*` (`"*"` = any page, only
//!   sensible with an API key). Empty = no CORS headers at all.
//! * `trusted_origins`: origins that count as Strata's own page for `/settings`, `/v1/load` and
//!   MCP tools (the web app behind a reverse proxy); never a wildcard.
//! * Only JSON from an origin equal to the server's own `Host`, or a trusted one, may change
//!   settings or load/unload the model: a form post or a "simple" cross-site request cannot send
//!   JSON without a CORS preflight, which this server never grants for those paths.

use serde_json::Value;

use crate::shared::py_str_repr;

/// The allow-headers answer when the preflight asks for nothing specific.
pub const DEFAULT_ALLOW_HEADERS: &str =
    "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta";

/// `origins_of`: a config's origin list (`"https://chat.example.com"` or a list of them),
/// `scheme://host[:port]` without a path; `"*"` only where `wildcard` allows it. `Err` is the
/// message that stops the start.
pub fn origins_of(value: &Value, key: &str, wildcard: bool) -> Result<Vec<String>, String> {
    let items: Vec<&Value> = match value {
        Value::Null => return Ok(Vec::new()),
        Value::String(s) if s.is_empty() => return Ok(Vec::new()),
        Value::Array(a) if a.is_empty() => return Ok(Vec::new()),
        Value::String(_) => vec![value],
        Value::Array(a) => a.iter().collect(),
        _ => {
            return Err(format!(
                "[strata] {key}: expected an origin or a list of origins"
            ));
        }
    };
    let mut out = Vec::new();
    for item in items {
        let Some(text) = item.as_str() else {
            return Err(format!(
                "[strata] {key}: expected an origin or a list of origins"
            ));
        };
        let origin = text.trim().trim_end_matches('/');
        if origin == "*" && wildcard {
            out.push(origin.to_owned());
            continue;
        }
        let valid = origin.split_once("://").is_some_and(|(scheme, rest)| {
            matches!(scheme, "http" | "https")
                && !rest.is_empty()
                && !rest.contains('/')
                && !rest.contains('*')
        });
        if !valid {
            return Err(format!(
                "[strata] {key}: {} is not an origin like https://chat.example.com{}",
                py_str_repr(origin),
                if wildcard { "" } else { " (no wildcards here)" }
            ));
        }
        out.push(origin.to_owned());
    }
    Ok(out)
}

/// The origins allowed to call `/v1/*` from a browser.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cors {
    origins: Vec<String>,
}

impl Cors {
    pub fn new(origins: Vec<String>) -> Self {
        Self { origins }
    }

    pub fn is_enabled(&self) -> bool {
        !self.origins.is_empty()
    }

    pub fn origins(&self) -> &[String] {
        &self.origins
    }

    /// The response headers for `request_path` (query string allowed) when the page at `origin`
    /// asks; empty when CORS does not apply. `asked_headers` is the preflight's
    /// `Access-Control-Request-Headers`.
    pub fn headers(
        &self,
        request_path: &str,
        origin: Option<&str>,
        asked_headers: Option<&str>,
    ) -> Vec<(&'static str, String)> {
        let path = request_path.split('?').next().unwrap_or("");
        if self.origins.is_empty() || !path.starts_with("/v1/") {
            return Vec::new();
        }
        let origin = origin.unwrap_or("").trim_end_matches('/');
        let mut out = Vec::new();
        let allow = if self.origins.iter().any(|o| o == "*") {
            "*".to_owned()
        } else if !origin.is_empty() && self.origins.iter().any(|o| o == origin) {
            out.push(("Vary", "Origin".to_owned()));
            origin.to_owned()
        } else {
            return Vec::new();
        };
        out.push(("Access-Control-Allow-Origin", allow));
        out.push((
            "Access-Control-Allow-Methods",
            "GET, POST, OPTIONS".to_owned(),
        ));
        // "*" does not cover Authorization, so echo what the preflight asked for.
        out.push((
            "Access-Control-Allow-Headers",
            match asked_headers {
                Some(asked) if !asked.is_empty() => asked.to_owned(),
                _ => DEFAULT_ALLOW_HEADERS.to_owned(),
            },
        ));
        out.push(("Access-Control-Max-Age", "600".to_owned()));
        out
    }
}

/// Why a request was refused by the own-page guard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnPageError {
    /// 415 `send application/json`.
    NotJson,
    /// 403, with the action in the message.
    ForeignOrigin(String),
}

impl OwnPageError {
    pub fn status(&self) -> u16 {
        match self {
            Self::NotJson => 415,
            Self::ForeignOrigin(_) => 403,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::NotJson => "send application/json".to_owned(),
            Self::ForeignOrigin(what) => format!(
                "{what} only from Strata's own page (or an origin in the config's trusted_origins)"
            ),
        }
    }
}

/// `Handler._own_page(what)`: JSON only, and no foreign `Origin`. The origin must be this server's
/// own address (the `Host` header) or an origin the config trusts. Proxy headers
/// (`X-Forwarded-*`, `CF-*`) prove nothing about the page that sent the request, so they open
/// nothing.
pub fn own_page(
    what: &str,
    content_type: Option<&str>,
    origin: Option<&str>,
    host: Option<&str>,
    trusted_origins: &[String],
) -> Result<(), OwnPageError> {
    if !content_type.unwrap_or("").starts_with("application/json") {
        return Err(OwnPageError::NotJson);
    }
    let origin = origin.unwrap_or("").trim_end_matches('/');
    if !origin.is_empty() {
        let authority = origin.split_once("://").map_or(origin, |(_, rest)| rest);
        if authority != host.unwrap_or("") && !trusted_origins.iter().any(|o| o == origin) {
            return Err(OwnPageError::ForeignOrigin(what.to_owned()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn origin_lists_follow_the_originals_grammar() {
        assert_eq!(origins_of(&json!(null), "k", true), Ok(vec![]));
        assert_eq!(origins_of(&json!(""), "k", true), Ok(vec![]));
        assert_eq!(origins_of(&json!([]), "k", true), Ok(vec![]));
        assert_eq!(
            origins_of(&json!("https://a.example/"), "k", false),
            Ok(vec!["https://a.example".into()])
        );
        assert_eq!(
            origins_of(&json!([" http://localhost:3000 ", "*"]), "k", true),
            Ok(vec!["http://localhost:3000".into(), "*".into()])
        );
        for bad in [
            json!("ftp://x"),
            json!("https://a.example/path"),
            json!("https://*.example"),
            json!("example.com"),
            json!("https://"),
            json!(5),
            json!([1]),
            json!({"a": 1}),
        ] {
            assert!(origins_of(&bad, "k", true).is_err(), "{bad}");
        }
        assert!(
            origins_of(&json!("*"), "trusted_origins", false)
                .unwrap_err()
                .ends_with("(no wildcards here)")
        );
    }

    #[test]
    fn cors_headers_only_for_listed_origins_on_v1_paths() {
        let cors = Cors::new(vec!["https://a.example".into()]);
        assert!(
            cors.headers("/health", Some("https://a.example"), None)
                .is_empty()
        );
        assert!(
            cors.headers("/v1", Some("https://a.example"), None)
                .is_empty()
        );
        assert!(
            cors.headers("/v1/models", Some("https://b.example"), None)
                .is_empty()
        );
        assert!(cors.headers("/v1/models", None, None).is_empty());
        let headers = cors.headers("/v1/models?x=1", Some("https://a.example/"), Some("x-foo"));
        assert_eq!(headers[0], ("Vary", "Origin".into()));
        assert!(headers.contains(&("Access-Control-Allow-Origin", "https://a.example".into())));
        assert!(headers.contains(&("Access-Control-Allow-Headers", "x-foo".into())));
        let any = Cors::new(vec!["*".into()]);
        let headers = any.headers("/v1/chat/completions", None, None);
        assert!(headers.contains(&("Access-Control-Allow-Origin", "*".into())));
        assert!(headers.contains(&("Access-Control-Allow-Headers", DEFAULT_ALLOW_HEADERS.into())));
        assert!(!headers.iter().any(|(name, _)| *name == "Vary"));
        assert!(
            Cors::default()
                .headers("/v1/models", Some("https://a.example"), None)
                .is_empty()
        );
    }

    #[test]
    fn own_page_requires_json_and_a_local_or_trusted_origin() {
        let trusted = vec!["https://strata.example.com".to_owned()];
        let ok = |ct, origin, host| own_page("x", ct, origin, host, &trusted);
        assert_eq!(
            ok(Some("application/json"), None, Some("localhost:8080")),
            Ok(())
        );
        assert_eq!(
            ok(
                Some("application/json; charset=utf-8"),
                Some("http://localhost:8080"),
                Some("localhost:8080")
            ),
            Ok(())
        );
        assert_eq!(
            ok(
                Some("application/json"),
                Some("https://strata.example.com/"),
                Some("localhost:8080")
            ),
            Ok(())
        );
        assert_eq!(
            ok(Some("text/plain"), None, None),
            Err(OwnPageError::NotJson)
        );
        assert_eq!(ok(None, None, None), Err(OwnPageError::NotJson));
        let foreign = ok(
            Some("application/json"),
            Some("https://evil.example"),
            Some("localhost:8080"),
        );
        assert_eq!(foreign.as_ref().unwrap_err().status(), 403);
        assert_eq!(
            foreign.unwrap_err().message(),
            "x only from Strata's own page (or an origin in the config's trusted_origins)"
        );
    }
}
