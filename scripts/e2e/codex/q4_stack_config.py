#!/usr/bin/env python3
"""Write daemon.json and strata.json of the Qwen4-35B-A3B stack (test tooling; one place for the ports, ids and digests).

    q4_stack_config.py STATE_DIR API_KEY_FILE TOKENIZER_DIR [--context N] [--max-output N] [--temperature T]

The pair digest is the pinned identity of the two shards (`pinned_model_descriptor_of`, the model-profile catalog); the sampling
block makes the run greedy unless --temperature says otherwise (leleka-api applies it when the request names no temperature, and
Codex names none).
"""
import argparse
import json
import os

MODEL_ID = "qwen4-35b"
PAIR_DIGEST = "sha256:9abfb544db56b8d4a3f6944b805ed284a0d72ddb9143d773862a9d3dc146cfd7"
PROFILE = "qwen4exp-native-mtp-v1"
ENGINE_ADDRESS, DAEMON_ADDRESS, API_BIND = "127.0.0.1:18766", "127.0.0.1:18080", "127.0.0.1:8081"


def daemon_config():
    return {"schema_version": 1, "listen": DAEMON_ADDRESS, "token_env": "LELEKA_GATEWAY_TOKEN",
            "runtimes": [{"id": MODEL_ID, "address": ENGINE_ADDRESS, "token_env": "LELEKA_RUNTIME_TOKEN", "artifact_digest": PAIR_DIGEST}]}


def api_config(key_file, tokenizer_dir, context, max_output, temperature):
    return {"bind": API_BIND, "api_key_file": key_file, "model": MODEL_ID, "shutdown_grace_s": 10,
            "sampling": {"temperature": temperature},
            "runtime": {"address": ENGINE_ADDRESS, "token_env": "LELEKA_RUNTIME_TOKEN", "tokenizer_dir": tokenizer_dir,
                        "model": {"family": "qwen4exp", "architecture": "qwen4exp", "weight_format": "gguf:iq3_s", "artifact_digest": PAIR_DIGEST},
                        "mode": {"type": "mtp", "profile_id": PROFILE}, "max_context": context, "max_output_tokens": max_output}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state_dir")
    ap.add_argument("api_key_file")
    ap.add_argument("tokenizer_dir")
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--max-output", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=0.0)
    a = ap.parse_args()
    os.makedirs(a.state_dir, exist_ok=True)
    for name, doc in (("daemon.json", daemon_config()),
                      ("strata.json", api_config(a.api_key_file, a.tokenizer_dir, a.context, a.max_output, a.temperature))):
        with open(os.path.join(a.state_dir, name), "w") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
