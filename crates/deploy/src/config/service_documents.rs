//! The JSON documents the service writes for the daemon and the gateway.

use super::{GATEWAY_TOKEN_ENV, RUNTIME_TOKEN_ENV, RunConfig, Value, json};

impl RunConfig {
    pub fn daemon_json(&self) -> Value {
        json!({
            "schema_version": 1,
            "listen": self.ports.daemon,
            "token_env": GATEWAY_TOKEN_ENV,
            "runtimes": [{
                "id": self.model_id,
                "address": self.ports.engine,
                "token_env": RUNTIME_TOKEN_ENV,
                "artifact_digest": self.model_digest,
            }]
        })
    }

    pub fn strata_json(&self) -> Value {
        let paths = self.paths();
        json!({
            "bind": self.ports.api,
            "api_key_file": paths.api_key().display().to_string(),
            "model": self.model_id,
            "shutdown_grace_s": self.shutdown_grace_s,
            "runtime": {
                "address": self.ports.engine,
                "token_env": RUNTIME_TOKEN_ENV,
                "tokenizer_dir": paths.tokenizer_dir().display().to_string(),
                "model": {
                    "family": "qwen4exp",
                    "architecture": "qwen4exp",
                    "weight_format": "gguf:iq3_s",
                    "artifact_digest": self.model_digest,
                },
                "mode": {"type": "mtp", "profile_id": self.mtp_profile()},
                "max_context": self.profile.context_tokens,
                // A request to an engine that stopped answering ends with an error instead of staying open.
                "stall_timeout_s": self.request_limits.stall_timeout_s,
                "generation_timeout_s": self.request_limits.generation_timeout_s,
                // The control plane refuses a ceiling that is not below the context (the laptop profile has 8192).
                "max_output_tokens": 32768u32.min(self.profile.context_tokens.saturating_sub(1).max(1)),
            }
        })
    }
}
