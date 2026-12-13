//! Tests of log redaction: key classification, registered secrets, bearer and token shapes, query parameters,
//! that ordinary text, digests and paths pass through, clipping at character boundaries, and text that is not ASCII
//! (no panic, and a secret next to it is scrubbed all the same).

use super::*;

/// `scrub` on each `(text, what it must become)` pair.
fn assert_scrubbed(cases: &[(&str, &str)]) {
    for (text, expected) in cases {
        assert_eq!(scrub(text), *expected, "{text}");
    }
}

#[test]
fn ordinary_text_that_is_not_ascii_passes() {
    for text in [
        "é",
        "Привіт, світе: це звичайний рядок",
        "the model’s answer — 中文 🔑",
        "undeclared function in tool call: пошук’",
        "C:\\Users\\Павло\\.leleka\\api.log",
    ] {
        assert!(matches!(scrub(text), Cow::Borrowed(same) if same == text), "{text}");
    }
}

#[test]
fn multibyte_text_before_a_credential_keeps_the_value_scrubbed() {
    assert_scrubbed(&[
        ("помилка: api_key=ABC123def", "помилка: api_key=[redacted]"),
        ("значенняtoken=abc12345", "значенняtoken=[redacted]"),
        ("’password=hunter2", "’password=[redacted]"),
        ("🔑secret=hunter2", "🔑secret=[redacted]"),
    ]);
}

#[test]
fn multibyte_text_inside_a_credential_name_makes_it_no_credential() {
    assert_scrubbed(&[
        ("toкen=abc", "toкen=abc"),
        ("token’=abc", "token’=abc"),
        ("pass—word=abc", "pass—word=abc"),
        ("api_кey=abc", "api_кey=abc"),
    ]);
}

/// A value is skipped over as a whole, so this alone never reached the panic: it pins that such a value is scrubbed.
#[test]
fn a_multibyte_credential_value_is_scrubbed_whole() {
    assert_scrubbed(&[
        ("password=пароль123", "password=[redacted]"),
        ("password=abпарольcd&mode=fast", "password=[redacted]&mode=fast"),
        (r#"{"token":"abc’def","n":5}"#, r#"{"token":"[redacted]","n":5}"#),
    ]);
}

#[test]
fn multibyte_text_after_a_credential_keeps_the_value_scrubbed() {
    assert_scrubbed(&[
        ("password=hunter2 — далі", "password=[redacted] — далі"),
        ("token=abc12345, потім ’", "token=[redacted], потім ’"),
        (r#"{"token":"abc12345xyz","назва":"є"}"#, r#"{"token":"[redacted]","назва":"є"}"#),
    ]);
}

#[test]
fn every_credential_name_is_found_between_multibyte_text() {
    for name in NAMES {
        let text = format!("Ключ’ {name}=секрет123 🔑 кінець");
        assert_eq!(scrub(&text), format!("Ключ’ {name}=[redacted] 🔑 кінець"), "{text}");
    }
}

#[test]
fn every_other_secret_shape_next_to_multibyte_text_is_scrubbed() {
    register_secret("пароль-зареєстрований-42");
    assert_scrubbed(&[
        ("є пароль-зареєстрований-42є", "є [redacted]є"),
        ("є’Bearer SECRETVALUE і далі", "є’Bearer [redacted] і далі"),
        ("є Authorization: таємниця123\nдалі", "є Authorization: [redacted]\nдалі"),
        ("див. https://користувач:пароль@приклад.укр/шлях", "див. https://[redacted]@приклад.укр/шлях"),
        ("є’sk-AbCdEfGhIjKlMnOpQrStUv0123’є", "є’[redacted]’є"),
        ("єZk3Qw9Lp0Xa7Vb2Nc8Md4Hs6Jt1Rf5Ye9Uoє", "є[redacted]є"),
    ]);
}

#[test]
fn no_cut_of_a_mixed_text_panics() {
    let text = "є token=абв’ Bearer ї Authorization: ю https://я:ґ@є/ї?key=і 🔑 sk-є api_key=\"ї\"";
    for (at, _) in text.char_indices() {
        let _ = (scrub(&text[..at]), scrub(&text[at..]));
    }
}

/// The path that failed in a run: a parser refusal quoting the model, logged as an ordinary message.
#[test]
fn a_log_line_with_multibyte_model_text_is_formatted() {
    let settings =
        crate::Settings { min_level: crate::Level::Info, format: crate::Format::Json, debug: false, legacy: false };
    let head = crate::EventHead { ts_ms: 0, level: crate::Level::Info, comp: "api", ev: "msg" };
    let message = "generation failed: undeclared function in tool call: знайти’ token=abc12345";
    let line = crate::format_line(&settings, head, &[("msg", message.into())], 0);
    assert!(line.contains("function in tool call: знайти’ token=[redacted]\""), "{line}");
}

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
