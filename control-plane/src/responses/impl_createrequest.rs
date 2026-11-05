//! Moved out of the parent module by STRA-338: impl CreateRequest.

#[allow(unused_imports)]
use super::*;

impl CreateRequest {
    /// The request's sampling fields as the Original's serving layer reads them.
    pub fn sampling(&self) -> leleka_sampler_ref::RequestSampling {
        leleka_sampler_ref::RequestSampling {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            penalty_last_n: self.penalty_last_n,
            seed: self.seed,
        }
    }

    /// Fill what the request left out from the server defaults: the config's `sampling` block,
    /// then the shared Chat settings (`{**config, **shared}`, request fields win, an explicit
    /// `temperature: 0` stays greedy), the shared `max_tokens`, and the shared reasoning effort.
    pub fn apply_defaults(&mut self, settings: &crate::settings::Settings) {
        let merged = settings.merged();
        let shared = settings.shared();
        let effective =
            leleka_sampler_ref::RequestSampling::overlay(&merged.sampling, &self.sampling());
        self.temperature = effective.temperature;
        self.top_p = effective.top_p;
        self.top_k = effective.top_k;
        self.min_p = effective.min_p;
        self.repetition_penalty = effective.repetition_penalty;
        self.frequency_penalty = effective.frequency_penalty;
        self.presence_penalty = effective.presence_penalty;
        self.penalty_last_n = effective.penalty_last_n;
        self.seed = effective.seed;
        self.experimental_speed_projection = self
            .experimental_speed_projection
            .or(merged.experimental_speed_projection);
        if self.max_output_tokens.is_none()
            && let Some(limit) = shared.max_tokens
        {
            self.max_output_tokens = Some(limit.min(u64::from(u32::MAX)) as u32);
        }
        if self.reasoning.is_none()
            && let Some(effort) = &shared.reasoning_effort
        {
            self.reasoning = Some(json!({"effort": effort}));
        }
    }

    pub(super) fn forced_tool(&self) -> Option<&str> {
        self.tool_choice
            .as_ref()
            .filter(|choice| choice["type"] == "function" || choice["type"] == "custom")?
            .get("name")?
            .as_str()
    }

    pub(super) fn allowed_tools(&self) -> Option<&Vec<Value>> {
        self.tool_choice
            .as_ref()
            .filter(|choice| choice["type"] == "allowed_tools")?
            .get("tools")?
            .as_array()
    }

    pub(super) fn declared_selector(&self, choice: &Value) -> bool {
        choice.as_object().is_some_and(|fields| fields.len() == 2)
            && (choice["type"] == "function" || choice["type"] == "custom")
            && choice["name"].is_string()
            && self
                .tools
                .iter()
                .any(|tool| tool["type"] == choice["type"] && tool["name"] == choice["name"])
    }

    pub(super) fn validate_tool_name(&self, name: &str) -> Result<(), String> {
        if self.forced_tool().is_some_and(|forced| forced != name) {
            return Err("generated tool does not match forced tool choice".into());
        }
        if self
            .allowed_tools()
            .is_some_and(|allowed| !allowed.iter().any(|tool| tool["name"] == name))
        {
            return Err("generated tool is not in allowed_tools".into());
        }
        Ok(())
    }

    pub(super) fn tools_required(&self) -> bool {
        self.tool_choice.as_ref().is_some_and(|choice| {
            choice == "required"
                || (choice["type"] == "allowed_tools" && choice["mode"] == "required")
        }) || self.forced_tool().is_some()
    }

    pub(super) fn tools_disabled(&self) -> bool {
        self.tool_choice
            .as_ref()
            .is_some_and(|choice| choice == "none")
    }

    pub(super) fn validate_tool_count(&self, count: usize) -> Result<(), String> {
        if self.tools_disabled() && count > 0 {
            return Err("tool_choice none forbids tool calls".into());
        }
        if self.parallel_tool_calls == Some(false) && count > 1 {
            return Err("parallel_tool_calls false permits at most one tool call".into());
        }
        if self.forced_tool().is_some() && count > 1 {
            return Err("forced tool choice permits exactly one tool call".into());
        }
        Ok(())
    }
}
