//! The chat template renderer: the `minijinja` environment configured like the Python server's, the compiled pinned
//! template, the entry points that render a conversation with its tools and effort, and the native path that renders
//! a text-only history without running the template over it (byte-identical to the template, pictures excepted).

use super::{
    BTreeMap, ChatInput, Effort, Environment, Error, ErrorKind, Json, Message, OnceLock, PINNED_TEMPLATE, Part, Plain,
    QWEN4_TEMPLATE, Renderer, Role, Value, py_space, render_with_images, tojson, trim, without_empty_assistant_turns,
};

pub fn qwen4() -> &'static Renderer {
    static QWEN4: OnceLock<Renderer> = OnceLock::new();
    QWEN4.get_or_init(|| {
        Renderer::new(&without_generation_tags(QWEN4_TEMPLATE)).expect("the Qwen4 chat template compiles")
    })
}

fn without_generation_tags(source: &str) -> String {
    source
        .replace("{%- generation -%}", "{#- generation -#}")
        .replace("{%- endgeneration -%}", "{#- endgeneration -#}")
}

impl Renderer {
    /// A template configured like `ChatTemplate`: `trim_blocks`, `lstrip_blocks`, no autoescape, Python string
    /// methods, `raise_exception`, `tojson`, `trim`.
    pub fn new(source: &str) -> Result<Self, String> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_keep_trailing_newline(false);
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_filter("trim", trim);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_template_owned("chat", source.to_owned())
            .map_err(|e| format!("chat template does not compile: {e:#}"))?;
        Ok(Self { env })
    }

    pub fn render(&self, input: &ChatInput<'_>) -> Result<String, String> {
        let mut context: BTreeMap<&str, Value> = BTreeMap::new();
        let messages = without_empty_assistant_turns(input.messages)?;
        context.insert("messages", Value::from_serialize(&messages));
        context.insert(
            "tools",
            input.tools.map_or(Value::from(()), Value::from_serialize),
        );
        context.insert(
            "add_generation_prompt",
            Value::from(input.add_generation_prompt),
        );
        for (name, value) in &input.kwargs {
            context.insert(name, Value::from_serialize(value));
        }
        self.env
            .get_template("chat")
            .and_then(|template| template.render(&context))
            .map_err(|error| {
                error
                    .detail()
                    .map_or_else(|| error.to_string(), str::to_owned)
            })
    }
}

/// The compiled pinned template.
pub fn pinned() -> &'static Renderer {
    static PINNED: OnceLock<Renderer> = OnceLock::new();
    PINNED
        .get_or_init(|| Renderer::new(PINNED_TEMPLATE).expect("the pinned chat template compiles"))
}

impl Role {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

impl<'a> Message<'a> {
    /// A completed empty assistant turn (see [`without_empty_assistant_turns`]): no text after `str.strip`, no picture,
    /// and (the typed messages carry none) no tool calls.
    pub(super) fn is_empty_assistant_turn(&self) -> bool {
        if self.role != Role::Assistant {
            return false;
        }
        match self.parts {
            None => self.content.trim_matches(py_space).is_empty(),
            Some(parts) => parts.iter().all(|part| match part {
                Part::Text(text) => text.trim_matches(py_space).is_empty(),
                Part::Image(_) => false,
            }),
        }
    }

    pub fn text(role: Role, content: &'a str, reasoning: Option<&'a str>) -> Self {
        Self {
            role,
            content,
            reasoning,
            parts: None,
        }
    }
}

impl Effort {
    /// `serve/frontend.py::effort_kwargs`: the template's `enable_thinking` / `reasoning_effort`.
    pub fn kwargs(self) -> Vec<(&'static str, Json)> {
        match self {
            Self::None => vec![("enable_thinking", Json::Bool(false))],
            Self::Low => vec![("reasoning_effort", Json::str("low"))],
            Self::Medium => vec![("reasoning_effort", Json::str("medium"))],
            Self::High => vec![("reasoning_effort", Json::str("high"))],
            Self::XHigh => vec![("reasoning_effort", Json::str("xhigh"))],
        }
    }
}

pub fn render(messages: &[Message<'_>], effort: Effort) -> Result<String, String> {
    render_with_tools(messages, effort, &[])
}

/// Adapt a flat Responses function object to the `{"type": "function", "function": {...}}` form the template
/// prints. Field order is the template-conventional one; the parameter schema keeps [`Json::from_schema_value`] order.
pub fn chat_tool(tool: &Plain) -> Result<Json, String> {
    let name = tool
        .get("name")
        .and_then(Plain::as_str)
        .ok_or("tool needs a name")?;
    let mut function = vec![("name".to_owned(), Json::str(name))];
    if let Some(description) = tool.get("description").and_then(Plain::as_str) {
        function.push(("description".to_owned(), Json::str(description)));
    }
    if let Some(parameters) = tool.get("parameters") {
        function.push(("parameters".to_owned(), Json::from_schema_value(parameters)));
    }
    if let Some(strict) = tool.get("strict") {
        function.push(("strict".to_owned(), Json::from_schema_value(strict)));
    }
    Ok(Json::object([
        ("type", Json::str("function")),
        ("function", Json::Object(function)),
    ]))
}

pub fn render_with_tools(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Plain],
) -> Result<String, String> {
    render_with_images(messages, effort, tools).map(|(prompt, _)| prompt)
}

/// The prompt of a text-only conversation without running the Jinja template over the history.
///
/// For the pinned template a message after the leading system/developer ones renders to text that depends on that
/// message alone, because `preserve_thinking` is never set (an assistant turn always keeps its `<think>` block):
///
/// ```text
/// user:      <|im_start|>user\n{content|trim}<|im_end|>\n
/// assistant: <|im_start|>assistant\n<think>\n{reasoning|trim}\n</think>\n\n{content|trim}<|im_end|>\n
/// ```
///
/// and what comes before them (the tools, the reasoning instruction, the merged system text) depends only on the
/// leading system messages, the tools and the effort, so the template renders just that part, with the history left
/// out. The generation prompt is the template's own closing lines. The result is the template's output byte for byte
/// (`native_render_equals_the_template` renders thousands of random conversations both ways); pictures take the
/// template.
pub(super) fn render_native(
    messages: &[Message<'_>],
    effort: Effort,
    tools: &[Json],
) -> Result<String, String> {
    let leading = messages
        .iter()
        .take_while(|message| matches!(message.role, Role::System | Role::Developer))
        .count();
    let mut prompt = render_head(&messages[..leading], effort, tools)?;
    let rest = &messages[leading..];
    prompt.reserve(
        rest.iter()
            .map(|m| m.content.len() + m.reasoning.map_or(0, str::len) + 64)
            .sum::<usize>()
            + 64,
    );
    append_turns(&mut prompt, rest)?;
    prompt.push_str("<|im_start|>assistant\n");
    prompt.push_str(if matches!(effort, Effort::None) {
        "<think>\n\n</think>\n\n"
    } else {
        "<think>\n"
    });
    Ok(prompt)
}

fn message_object(message: &Message<'_>) -> Json {
    let mut fields = vec![
        ("role".to_owned(), Json::str(message.role.name())),
        ("content".to_owned(), Json::str(message.content)),
    ];
    if let Some(reasoning) = message.reasoning {
        fields.push(("reasoning_content".to_owned(), Json::str(reasoning)));
    }
    Json::Object(fields)
}

/// What comes before the history: the template over the leading system messages and the tools.
///
/// The template refuses an empty message list, so a conversation without system messages gets a placeholder user turn
/// whose exact output is cut off again.
fn render_head(leading: &[Message<'_>], effort: Effort, tools: &[Json]) -> Result<String, String> {
    const PLACEHOLDER: &str = "<|im_start|>user\n<|im_end|>\n";
    let head: Vec<Json> = if leading.is_empty() {
        vec![Json::object([
            ("role", Json::str("user")),
            ("content", Json::str("")),
        ])]
    } else {
        leading.iter().map(message_object).collect()
    };
    let prompt = pinned().render(&ChatInput {
        messages: &head,
        tools: (!tools.is_empty()).then_some(tools),
        add_generation_prompt: false,
        kwargs: effort.kwargs(),
    })?;
    if !leading.is_empty() {
        return Ok(prompt);
    }
    Ok(prompt
        .strip_suffix(PLACEHOLDER)
        .ok_or("the chat template changed its output for an empty user turn")?
        .to_owned())
}

/// The turns after the leading system messages, each rendered alone.
fn append_turns(prompt: &mut String, rest: &[Message<'_>]) -> Result<(), String> {
    for message in rest {
        let content = message.content.trim_matches(py_space);
        match message.role {
            Role::User => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(content);
                prompt.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                prompt.push_str("<|im_start|>assistant\n<think>\n");
                prompt.push_str(message.reasoning.unwrap_or("").trim_matches(py_space));
                prompt.push_str("\n</think>\n\n");
                prompt.push_str(content);
                prompt.push_str("<|im_end|>\n");
            }
            Role::System | Role::Developer => {
                return Err("System message must be at the beginning.".into());
            }
        }
    }
    Ok(())
}
