//! Request validation: the rules a Responses request must meet before it is rendered, and the checks of a finished
//! response's text against `text.format`.

use crate::responses::effort::reasoning_effort;
use crate::responses::request::{CreateRequest, TextFormat, TextOptions};
use crate::responses::schema::{reject_remote_refs, tool_schema_accepted};
use leleka_gateway_text::response_tools::Catalog;
use serde_json::Value;
use std::collections::HashSet;

type Invalid = (&'static str, &'static str);

impl CreateRequest {
    pub fn validate(&self) -> Result<(), (&'static str, &'static str)> {
        self.check_required_fields()?;
        self.check_sampling()?;
        self.check_reasoning_budget()?;
        self.check_text_schema()?;
        reasoning_effort(self)?;
        self.check_service_tier()?;
        self.check_verbosity()?;
        self.check_field_sizes()?;
        self.check_tools()
    }

    fn check_tools(&self) -> Result<(), Invalid> {
        let catalog = Catalog::new(&self.tools).map_err(|message| ("tools", message))?;
        if self.tools_required() && catalog.flat.is_empty() {
            return Err((
                "tool_choice",
                "required tool choice needs at least one callable tool",
            ));
        }
        self.check_forced_choice()?;
        self.check_allowed_choice()?;
        check_function_tools(&catalog)
    }

    /// The model name, the input and the output budget, in that order.
    fn check_required_fields(&self) -> Result<(), Invalid> {
        self.check_model()?;
        self.check_input()?;
        self.check_max_output_tokens()
    }

    fn check_model(&self) -> Result<(), Invalid> {
        if self.model.trim().is_empty() {
            return Err(("model", "model must be a nonempty string"));
        }
        Ok(())
    }

    fn check_input(&self) -> Result<(), Invalid> {
        if !self.input.is_string() && !self.input.is_array() {
            return Err(("input", "input must be a string or an array"));
        }
        if self.input.as_str().is_some_and(str::is_empty)
            || self.input.as_array().is_some_and(Vec::is_empty)
        {
            return Err(("input", "input cannot be empty"));
        }
        Ok(())
    }

    fn check_max_output_tokens(&self) -> Result<(), Invalid> {
        if self.max_output_tokens == Some(0) {
            return Err(("max_output_tokens", "max_output_tokens must be positive"));
        }
        Ok(())
    }

    fn check_sampling(&self) -> Result<(), Invalid> {
        crate::sampling::validate(&self.sampling())?;
        if let Some(tune) = &self.strata_tune {
            crate::sampling::validate_tune(tune)?;
        }
        Ok(())
    }

    fn check_reasoning_budget(&self) -> Result<(), Invalid> {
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
        Ok(())
    }

    fn check_text_schema(&self) -> Result<(), Invalid> {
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
        Ok(())
    }

    fn check_service_tier(&self) -> Result<(), Invalid> {
        if self
            .service_tier
            .as_deref()
            .is_some_and(|tier| !matches!(tier, "auto" | "default" | "flex" | "priority" | "scale"))
        {
            return Err(("service_tier", "unsupported service tier"));
        }
        Ok(())
    }

    fn check_verbosity(&self) -> Result<(), Invalid> {
        if self
            .text
            .as_ref()
            .and_then(|text| text.verbosity.as_deref())
            .is_some_and(|level| !matches!(level, "low" | "medium" | "high"))
        {
            return Err(("text.verbosity", "use low, medium or high"));
        }
        Ok(())
    }

    fn check_field_sizes(&self) -> Result<(), Invalid> {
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
        Ok(())
    }

    fn check_forced_choice(&self) -> Result<(), Invalid> {
        if let Some(choice) = &self.tool_choice
            && (choice["type"] == "function" || choice["type"] == "custom")
            && !self.declared_selector(choice)
        {
            return Err((
                "tool_choice",
                "forced tool needs only type and the name of a declared top-level tool of the same type",
            ));
        }
        Ok(())
    }

    fn check_allowed_choice(&self) -> Result<(), Invalid> {
        let Some(choice) = &self.tool_choice else {
            return Ok(());
        };
        if choice["type"] != "allowed_tools" {
            return Ok(());
        }
        let allowed = self
            .allowed_tools()
            .ok_or(("tool_choice", "allowed_tools needs a tools array"))?;
        check_allowed_shape(choice, allowed)?;
        let mut seen = HashSet::new();
        for selector in allowed {
            if !self.declared_selector(selector) || !seen.insert(selector["name"].as_str()) {
                return Err((
                    "tool_choice",
                    "allowed_tools needs unique declared top-level function/custom type and name selectors",
                ));
            }
        }
        Ok(())
    }
}

/// The `allowed_tools` choice has only the type, a mode and the tools; a required mode needs a tool.
fn check_allowed_shape(choice: &Value, allowed: &[Value]) -> Result<(), Invalid> {
    if choice.as_object().is_none_or(|fields| fields.len() != 3)
        || (choice["mode"] != "auto" && choice["mode"] != "required")
        || (choice["mode"] == "required" && allowed.is_empty())
    {
        return Err((
            "tool_choice",
            "allowed_tools needs only type, mode auto|required and tools; required needs at least one tool",
        ));
    }
    Ok(())
}

fn check_function_tools(catalog: &Catalog) -> Result<(), Invalid> {
    let mut names = HashSet::new();
    for tool in &catalog.flat {
        let Some(name) = tool.get("name").and_then(Value::as_str) else {
            return Err(("tools", "only named function tools are supported"));
        };
        if tool.get("type").and_then(Value::as_str) != Some("function")
            || !valid_function_name(name)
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

/// The longest name a tool can have for the model: a 64-byte namespace, `__` and a 64-byte name. The declared parts
/// are bounded one by one when the catalog is built.
const MODEL_TOOL_NAME_LIMIT: usize = 64 + 2 + 64;

fn valid_function_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MODEL_TOOL_NAME_LIMIT
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

pub fn validate_live_subset(request: &CreateRequest) -> Result<(), (&'static str, &'static str)> {
    if request.tool_choice.as_ref().is_some_and(|choice| {
        choice != "auto"
            && choice != "none"
            && choice != "required"
            && choice["type"] != "function"
            && choice["type"] != "custom"
            && choice["type"] != "allowed_tools"
    }) {
        return Err((
            "tool_choice",
            "only auto, none, required, allowed_tools and forced top-level function/custom choices are connected",
        ));
    }
    if request
        .truncation
        .as_deref()
        .is_some_and(|value| value != "disabled")
    {
        return Err(("truncation", "automatic truncation is not connected yet"));
    }
    Ok(())
}

pub fn validate_text_format(request: &CreateRequest, text: &str) -> Result<(), String> {
    let Some(options) = &request.text else {
        return Ok(());
    };
    match &options.format {
        TextFormat::Text => Ok(()),
        TextFormat::JsonObject => {
            if serde_json::from_str::<Value>(text).is_ok_and(|value| value.is_object()) {
                Ok(())
            } else {
                Err("text.format requires a JSON object".to_owned())
            }
        }
        TextFormat::JsonSchema { schema, .. } => {
            reject_remote_refs(schema)?;
            let validator = jsonschema::validator_for(schema)
                .map_err(|error| format!("invalid text.format schema: {error}"))?;
            let value: Value = serde_json::from_str(text)
                .map_err(|error| format!("text.format output is not JSON: {error}"))?;
            validator
                .validate(&value)
                .map_err(|error| format!("text.format output violates schema: {error}"))
        }
    }
}
