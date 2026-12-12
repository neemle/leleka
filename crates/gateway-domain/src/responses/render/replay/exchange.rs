use super::{Replay, is_safe_identifier};
use crate::responses::message::{Owned, mark_json};
use leleka_gateway_text::prompt::{self, ChatDialect, Json, Role};
use serde_json::{Map, Value};

pub(super) struct PendingCall {
    pub(super) id: String,
    form: CallForm,
}

enum CallForm {
    Markup(String),
    Structured(Json),
}

impl PendingCall {
    fn markup(&self) -> Option<&str> {
        match &self.form {
            CallForm::Markup(markup) => Some(markup),
            CallForm::Structured(_) => None,
        }
    }

    fn structured(&self) -> Option<&Json> {
        match &self.form {
            CallForm::Structured(call) => Some(call),
            CallForm::Markup(_) => None,
        }
    }
}

impl Replay<'_> {
    pub(super) fn pend_call(
        &mut self,
        call_id: &str,
        name: &str,
        arguments: &Map<String, Value>,
    ) -> Result<(), String> {
        if arguments.keys().any(|parameter| parameter.is_empty() || !is_safe_identifier(parameter)) {
            return Err("function argument name cannot be rendered safely".into());
        }
        let form = match self.dialect {
            ChatDialect::FlashNext => CallForm::Markup(self.call_markup(name, arguments)),
            ChatDialect::Qwen4 => CallForm::Structured(self.structured_call(call_id, name, arguments)),
        };
        self.calls.push(PendingCall { id: call_id.to_owned(), form });
        Ok(())
    }

    fn call_markup(&self, name: &str, arguments: &Map<String, Value>) -> String {
        let mut markup = format!("<tool_call>\n<function={name}>\n");
        for (parameter, value) in arguments {
            markup.push_str("<parameter=");
            markup.push_str(parameter);
            markup.push_str(">\n");
            if let Some(text) = value.as_str() {
                markup.push_str(&self.mark(text));
            } else {
                markup.push_str(&self.mark(&value.to_string()));
            }
            markup.push_str("\n</parameter>\n");
        }
        markup.push_str("</function>\n</tool_call>");
        markup
    }

    fn structured_call(&self, call_id: &str, name: &str, arguments: &Map<String, Value>) -> Json {
        let marked = arguments
            .iter()
            .map(|(parameter, value)| (parameter.clone(), Json::from_value(&mark_json(self.marks, value))))
            .collect();
        prompt::tool_call_object(call_id, name, Json::Object(marked))
    }

    pub(super) fn flush_exchange(&mut self) {
        match self.dialect {
            ChatDialect::FlashNext => self.flush_as_markup(),
            ChatDialect::Qwen4 => self.flush_as_tool_turns(),
        }
        self.calls.clear();
        self.outputs.clear();
        self.custom_calls.clear();
    }

    fn flush_as_markup(&mut self) {
        let call_text = self.calls.iter().filter_map(PendingCall::markup).collect::<Vec<_>>().join("\n");
        let output_text = self
            .outputs_in_call_order()
            .map(|(_, value)| format!("<tool_response>\n{value}\n</tool_response>"))
            .collect::<Vec<_>>()
            .join("\n");
        let content = &mut self.calling_turn().content;
        content.truncate(content.trim_end().len());
        if !content.is_empty() {
            content.push_str("\n\n");
        }
        content.push_str(&call_text);
        self.owned.push(Owned::new(Role::User, output_text, None));
    }

    fn flush_as_tool_turns(&mut self) {
        let tool_calls = self.calls.iter().filter_map(PendingCall::structured).cloned().collect();
        let results: Vec<Owned> = self
            .outputs_in_call_order()
            .map(|(call_id, value)| Owned::tool_result(call_id.clone(), value.clone()))
            .collect();
        self.calling_turn().tool_calls = tool_calls;
        self.owned.extend(results);
    }

    fn calling_turn(&mut self) -> &mut Owned {
        if !matches!(self.owned.last(), Some(Owned { role: Role::Assistant, parts: None, .. })) {
            self.owned.push(Owned::new(Role::Assistant, String::new(), None));
        }
        let reasoning = self.reasoning.take();
        let turn = self.owned.last_mut().expect("an assistant turn is last");
        if let Some(next) = reasoning {
            turn.reasoning.get_or_insert_with(String::new).push_str(&next);
        }
        turn
    }

    fn outputs_in_call_order(&self) -> impl Iterator<Item = &(String, String)> {
        self.calls.iter().map(|call| {
            self.outputs
                .iter()
                .find(|(id, _)| *id == call.id)
                .expect("all distinct call IDs have an output")
        })
    }
}
