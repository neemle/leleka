//! The tool policy of one request: declared tools, selection, parallelism and the reserved markup rule.

use super::{
    Catalog, Choice, HashMap, HashSet, Identity, OUTPUT_LIMIT, Segment, TOOL_LIMIT, ToolPolicy, ValidatedSegment,
    Value, add_identity, alias, fields, json, local_refs, optional_text, runtime_tool_parser,
};

impl ToolPolicy {
    pub(super) fn new(
        tools: &[Value],
        selection: Option<&Value>,
        parallel: bool,
    ) -> Result<Self, &'static str> {
        if tools.len() > TOOL_LIMIT {
            return Err("tool_limit");
        }
        let identities = declared_identities(tools)?;
        let catalog = Catalog::new(tools)?;
        let schemas = tool_schemas(&catalog)?;
        let mut policy = Self {
            catalog,
            identities,
            schemas,
            choice: Choice::Auto,
            parallel,
        };
        policy.choice = policy.choose(selection)?;
        Ok(policy)
    }

    fn choose(&self, selection: Option<&Value>) -> Result<Choice, &'static str> {
        match selection {
            None => Ok(Choice::Auto),
            Some(Value::String(choice)) => match choice.as_str() {
                "none" => Ok(Choice::None),
                "auto" => Ok(Choice::Auto),
                "required" if !self.identities.is_empty() => Ok(Choice::Required),
                _ => Err("invalid_tool_choice"),
            },
            Some(choice) if choice["type"] == "allowed_tools" => self.allowed_tools(choice),
            Some(choice) => Ok(Choice::Forced(self.selector(choice)?)),
        }
    }

    fn allowed_tools(&self, choice: &Value) -> Result<Choice, &'static str> {
        fields(choice, &["type", "mode", "tools"])?;
        let required = match choice["mode"].as_str() {
            Some("auto") => false,
            Some("required") => true,
            _ => return Err("invalid_allowed_tools_mode"),
        };
        let selectors = choice["tools"].as_array().ok_or("allowed_tools_required")?;
        if selectors.is_empty() || selectors.len() > TOOL_LIMIT {
            return Err("invalid_allowed_tools");
        }
        let mut names = HashSet::new();
        for selector in selectors {
            let name = self.selector(selector)?;
            if !names.insert(name) {
                return Err("duplicate_allowed_tool");
            }
        }
        Ok(Choice::Allowed { required, names })
    }
    pub(super) fn selector(&self, value: &Value) -> Result<String, &'static str> {
        fields(value, &["type", "name", "namespace"])?;
        let custom = match value["type"].as_str() {
            Some("function") => false,
            Some("custom") => true,
            _ => return Err("invalid_tool_selector"),
        };
        self.identity(value, custom)
    }

    pub(super) fn identity(&self, value: &Value, custom: bool) -> Result<String, &'static str> {
        let name = value["name"].as_str().ok_or("tool_name_required")?;
        let namespace = value
            .get("namespace")
            .map(|v| v.as_str().ok_or("invalid_namespace"))
            .transpose()?;
        let flat = alias(name, namespace)?;
        let identity = self.identities.get(&flat).ok_or("undeclared_tool")?;
        if identity.name != name
            || identity.namespace.as_deref() != namespace
            || identity.custom != custom
        {
            return Err("tool_identity_mismatch");
        }
        Ok(flat)
    }

    pub(super) fn validated_call(
        &self,
        name: &str,
        arguments: &Value,
    ) -> Result<Value, &'static str> {
        if !arguments.is_object()
            || !self
                .schemas
                .get(name)
                .ok_or("undeclared_tool")?
                .is_valid(arguments)
        {
            return Err("invalid_tool_arguments");
        }
        let mut item = json!({
            "type":"function_call",
            "name":name,
            "arguments":arguments.to_string(),
            "status":"completed"
        });
        self.catalog
            .restore(&mut item)
            .map_err(|_| "invalid_custom_input_or_grammar")?;
        item.as_object_mut()
            .ok_or("invalid_tool_item")?
            .remove("status");
        Ok(item)
    }

    pub fn parse_output(&self, output: &str) -> Result<Vec<ValidatedSegment>, &'static str> {
        if output.len() > OUTPUT_LIMIT {
            return Err("output_limit");
        }
        let parsed = runtime_tool_parser::parse_complete(output, &self.catalog.flat)
            .map_err(|_| "invalid_tool_output")?;
        let mut result = Vec::new();
        let mut calls = 0usize;
        for segment in parsed {
            match segment {
                Segment::Text(text) => result.push(text_segment(text)?),
                Segment::Call { name, arguments } => {
                    calls += 1;
                    self.allow_call(&name, calls)?;
                    result.push(ValidatedSegment::Call(
                        self.validated_call(&name, &arguments)?,
                    ));
                }
            }
        }
        self.require_calls(calls)?;
        Ok(result)
    }

    /// The call count and the tool choice decide whether the `calls`-th call may appear.
    fn allow_call(&self, name: &str, calls: usize) -> Result<(), &'static str> {
        if calls > TOOL_LIMIT || (!self.parallel && calls > 1) {
            return Err("tool_call_count");
        }
        match &self.choice {
            Choice::None => Err("tool_choice_none"),
            Choice::Forced(wanted) if wanted.as_str() != name || calls > 1 => {
                Err("forced_tool_mismatch")
            }
            Choice::Allowed { names, .. } if !names.contains(name) => Err("tool_not_allowed"),
            _ => Ok(()),
        }
    }

    fn require_calls(&self, calls: usize) -> Result<(), &'static str> {
        if calls == 0
            && matches!(
                self.choice,
                Choice::Required | Choice::Forced(_) | Choice::Allowed { required: true, .. }
            )
        {
            return Err("required_tool_missing");
        }
        Ok(())
    }
    pub(super) fn choice_instruction(&self) -> Option<String> {
        match &self.choice {
            Choice::None => None,
            Choice::Auto => None,
            Choice::Required => {
                Some("Call at least one declared tool in this response.".to_owned())
            }
            Choice::Forced(name) => Some(format!(
                "Call exactly one tool named {name} in this response."
            )),
            Choice::Allowed { required, names } => {
                let mut names = names.iter().map(String::as_str).collect::<Vec<_>>();
                names.sort_unstable();
                Some(format!(
                    "Only these tools may be called: {}. {}",
                    names.join(", "),
                    if *required {
                        "Call at least one."
                    } else {
                        "A text response is also allowed."
                    }
                ))
            }
        }
    }
}

// Whole parsing cannot turn an unfinished or orphan control delimiter into text.
pub(super) fn reserved_markup(text: &str) -> bool {
    const TAGS: [&str; 6] = [
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
    ];
    [
        "<tool_",
        "</tool_",
        "<function",
        "</function",
        "<parameter",
        "</parameter",
    ]
    .iter()
    .any(|prefix| text.contains(prefix))
        || TAGS.iter().any(|tag| {
            text.contains(tag.trim_end_matches('>'))
                || (2..tag.len()).any(|length| text.ends_with(&tag[..length]))
        })
}

fn text_segment(text: String) -> Result<ValidatedSegment, &'static str> {
    if reserved_markup(&text) {
        return Err("incomplete_or_orphan_tool_markup");
    }
    Ok(ValidatedSegment::Text(text))
}

fn declared_identities(tools: &[Value]) -> Result<HashMap<String, Identity>, &'static str> {
    let mut identities = HashMap::new();
    for tool in tools {
        if tool["type"] == "namespace" {
            add_namespace(tool, &mut identities)?;
        } else {
            add_identity(tool, None, &mut identities)?;
        }
    }
    Ok(identities)
}

fn add_namespace(
    tool: &Value,
    identities: &mut HashMap<String, Identity>,
) -> Result<(), &'static str> {
    fields(tool, &["type", "name", "description", "tools"])?;
    optional_text(tool, "description")?;
    let name = tool["name"].as_str().ok_or("namespace_name_required")?;
    alias(name, None)?;
    let children = tool["tools"].as_array().ok_or("namespace_tools_required")?;
    if children.is_empty() || children.len() > TOOL_LIMIT {
        return Err("invalid_namespace_tools");
    }
    for child in children {
        add_identity(child, Some(name), identities)?;
    }
    Ok(())
}

fn tool_schemas(catalog: &Catalog) -> Result<HashMap<String, jsonschema::Validator>, &'static str> {
    let mut schemas = HashMap::new();
    for tool in &catalog.flat {
        let schema = tool
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type":"object"}));
        local_refs(&schema)?;
        let validator = jsonschema::options()
            .offline()
            .build(&schema)
            .map_err(|_| "invalid_tool_schema")?;
        schemas.insert(
            tool["name"]
                .as_str()
                .ok_or("tool_name_required")?
                .to_owned(),
            validator,
        );
    }
    Ok(schemas)
}
