//! Moved out of the parent module by STRA-338: impl CreateRequest (2), impl axum_extract_FromRequest, fn parse_request.

#[allow(unused_imports)]
use super::*;

impl CreateRequest {
    pub fn validate(&self) -> Result<(), (&'static str, &'static str)> {
        if self.model.trim().is_empty() {
            return Err(("model", "model must be a nonempty string"));
        }
        if !self.input.is_string() && !self.input.is_array() {
            return Err(("input", "input must be a string or an array"));
        }
        if self.input.as_str().is_some_and(str::is_empty)
            || self.input.as_array().is_some_and(Vec::is_empty)
        {
            return Err(("input", "input cannot be empty"));
        }
        if self.max_output_tokens == Some(0) {
            return Err(("max_output_tokens", "max_output_tokens must be positive"));
        }
        crate::sampling::validate(&self.sampling())?;
        if let Some(tune) = &self.strata_tune {
            crate::sampling::validate_tune(tune)?;
        }
        if leleka_serving_policy::reasoning::parse_budget(
            self.reasoning_budget_tokens.as_ref(),
            None,
        )
        .is_err()
        {
            return Err((
                "reasoning_budget_tokens",
                "reasoning_budget_tokens must be a whole number of tokens (0: no budget)",
            ));
        }
        if let Some(TextOptions {
            format: TextFormat::JsonSchema { name, schema, .. },
            ..
        }) = &self.text
            && (name.is_empty() || schema.get("type").and_then(Value::as_str) != Some("object"))
        {
            return Err((
                "text.format",
                "json_schema needs a name and a root schema of type object",
            ));
        }
        if let Some(TextOptions {
            format: TextFormat::JsonSchema { schema, .. },
            ..
        }) = &self.text
        {
            if reject_remote_refs(schema).is_err() {
                return Err((
                    "text.format",
                    "schema cannot use external $ref/$dynamicRef/$recursiveRef",
                ));
            }
            if jsonschema::validator_for(schema).is_err() {
                return Err(("text.format", "json_schema needs a valid local schema"));
            }
        }
        reasoning_effort(self)?;
        if self
            .service_tier
            .as_deref()
            .is_some_and(|tier| !matches!(tier, "auto" | "default" | "flex" | "priority" | "scale"))
        {
            return Err(("service_tier", "unsupported service tier"));
        }
        if self
            .text
            .as_ref()
            .and_then(|text| text.verbosity.as_deref())
            .is_some_and(|level| !matches!(level, "low" | "medium" | "high"))
        {
            return Err(("text.verbosity", "use low, medium or high"));
        }
        if self.user.as_ref().is_some_and(|user| user.len() > 512) {
            return Err(("user", "user exceeds 512 bytes"));
        }
        if self
            .include
            .iter()
            .any(|field| field != "reasoning.encrypted_content")
        {
            return Err(("include", "unsupported optional response field"));
        }
        if self
            .prompt_cache_key
            .as_ref()
            .is_some_and(|key| key.len() > 512)
        {
            return Err(("prompt_cache_key", "cache key exceeds 512 bytes"));
        }
        let catalog = Catalog::new(&self.tools).map_err(|message| ("tools", message))?;
        if self.tools_required() && catalog.flat.is_empty() {
            return Err((
                "tool_choice",
                "required tool choice needs at least one callable tool",
            ));
        }
        if let Some(choice) = &self.tool_choice
            && (choice["type"] == "function" || choice["type"] == "custom")
            && !self.declared_selector(choice)
        {
            return Err((
                "tool_choice",
                "forced tool needs only type and the name of a declared top-level tool of the same type",
            ));
        }
        if let Some(choice) = &self.tool_choice
            && choice["type"] == "allowed_tools"
        {
            let allowed = self
                .allowed_tools()
                .ok_or(("tool_choice", "allowed_tools needs a tools array"))?;
            if choice.as_object().is_none_or(|fields| fields.len() != 3)
                || (choice["mode"] != "auto" && choice["mode"] != "required")
                || (choice["mode"] == "required" && allowed.is_empty())
            {
                return Err((
                    "tool_choice",
                    "allowed_tools needs only type, mode auto|required and tools; required needs at least one tool",
                ));
            }
            let mut seen = HashSet::new();
            for selector in allowed {
                if !self.declared_selector(selector) || !seen.insert(selector["name"].as_str()) {
                    return Err((
                        "tool_choice",
                        "allowed_tools needs unique declared top-level function/custom type and name selectors",
                    ));
                }
            }
        }
        let mut names = HashSet::new();
        for tool in &catalog.flat {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                return Err(("tools", "only named function tools are supported"));
            };
            if tool.get("type").and_then(Value::as_str) != Some("function")
                || name.is_empty()
                || name.len() > 64
                || !name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
                || !names.insert(name)
            {
                return Err((
                    "tools",
                    "function names must be unique ASCII letters, digits, hyphens or underscores (up to 64 bytes)",
                ));
            }
            if let Some(parameters) = tool.get("parameters")
                && !tool_schema_accepted(parameters)
            {
                return Err((
                    "tools",
                    "function parameters need a local, valid object schema",
                ));
            }
        }
        Ok(())
    }
}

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
    if state
        .model
        .as_ref()
        .is_some_and(|model| model != &request.model && !state.aliases.contains(&request.model))
    {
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
