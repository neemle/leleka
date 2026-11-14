//! Tests of log redaction: key classification, registered secrets, bearer and token shapes, query parameters,
//! that ordinary text, digests and paths pass through, and clipping at character boundaries.

use super::*;

#[test]
fn keys_are_classified() {
    for key in
        ["prompt", "output_text", "content", "messages", "request_body", "completion", "instructions", "tool_arguments"]
    {
        assert_eq!(classify_key(key), KeyClass::Text, "{key}");
    }
    for key in ["api_key", "authorization", "password", "token", "hf_token", "client_secret", "cookie", "key"] {
        assert_eq!(classify_key(key), KeyClass::Secret, "{key}");
    }
    for key in ["prompt_tok", "ptok", "otok", "rid", "model", "ttft_ms", "cached_tok", "ep", "msg"] {
        assert_eq!(classify_key(key), if key == "prompt_tok" { KeyClass::Text } else { KeyClass::Plain }, "{key}");
    }
}

#[test]
fn registered_secrets_never_survive() {
    register_secret("correct-horse-battery-staple-0123456789");
    let out = scrub("failed to open correct-horse-battery-staple-0123456789 for reading");
    assert!(!out.contains("correct-horse"), "{out}");
    assert!(out.contains(MARK));
}

#[test]
fn bearer_and_authorization_text_is_scrubbed() {
    let out = scrub("sent Authorization: Bearer abcdef0123456789abcdef0123456789 to host");
    assert!(!out.contains("abcdef0123"), "{out}");
    let out = scrub("header bearer SECRETVALUE and more");
    assert!(!out.contains("SECRETVALUE"), "{out}");
    assert!(out.ends_with("and more"), "{out}");
}

#[test]
fn token_shapes_and_query_parameters_are_scrubbed() {
    for sample in [
        "hf_AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "sk-proj-AbCdEfGhIjKlMnOpQrStUv0123",
        "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig",
        "AKIAABCDEFGHIJKLMNOP",
        "Zk3Qw9Lp0Xa7Vb2Nc8Md4Hs6Jt1Rf5Ye9Uo",
    ] {
        let text = format!("value {sample} end");
        let out = scrub(&text);
        assert!(!out.contains(&sample[4..]), "{sample} -> {out}");
    }
    let out = scrub("GET /v1/x?api_key=ABC123def&mode=fast HTTP/1.1");
    assert!(!out.contains("ABC123def") && out.contains("mode=fast"), "{out}");
    let out = scrub(r#"{"token":"abc12345xyz","n":5}"#);
    assert!(!out.contains("abc12345xyz") && out.contains("\"n\":5"), "{out}");
    let out = scrub("connect https://user:hunter2@example.com/path");
    assert!(!out.contains("hunter2") && out.contains("@example.com/path"), "{out}");
}

#[test]
fn ordinary_text_digests_and_paths_pass() {
    let digest = "80d5e3333801cedbca81a5c19c24ed6bb48fd56977acd190318f66b23a1766a3";
    let commit = "478f0c481b2a39e7e4b6e5a4c4d9b6e1a2f3d4c5";
    for text in [
        "engine exited (signal 9); restart 1/3",
        "model Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf loaded",
        "/home/para/work/leleka/models/leleka-gates/assets/qwen-iq3-s-l2-v4.kar",
        "listening on 127.0.0.1:8081",
        digest,
        commit,
    ] {
        assert_eq!(scrub(text), text, "{text}");
    }
}

#[test]
fn clip_respects_character_boundaries() {
    assert_eq!(clip("héllo", 2), "h");
    assert_eq!(clip("héllo", 3), "hé");
    assert_eq!(clip("abc", 10), "abc");
}
