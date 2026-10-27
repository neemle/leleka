//! Drift guard for the six CUDA ports: every line of every `__device__` / `__global__` function body of the
//! Original (`engine/strata/src/kernels/cuda/*.cu`) must still appear, whitespace-normalised, in the checked-in
//! port (`crates/cuda-driver/src/experimental_*.cu`). Signatures, host wrappers and error handling are the
//! documented deviations; kernel bodies are not allowed to differ.

use std::collections::HashSet;

fn norm(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Normalised lines of the bodies of all device functions (text between the first `{` after the
/// `__global__` / `__device__` marker and its matching `}`), signatures excluded.
fn device_bodies(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes: Vec<char> = source.chars().collect();
    let text: String = bytes.iter().collect();
    let mut search = 0;
    while search < text.len() {
        let rest = &text[search..];
        let hit = ["__global__", "__device__"]
            .iter()
            .filter_map(|m| rest.find(m).map(|i| (i, m.len())))
            .min();
        let Some((i, len)) = hit else { break };
        let from = search + i + len;
        // a declaration like `__device__ int x;` has `;` before any `{`
        let after = &text[from..];
        let (brace, semi) = (after.find('{'), after.find(';'));
        match (brace, semi) {
            (Some(b), Some(s)) if s < b => {
                search = from + s;
                continue;
            }
            (Some(b), _) => {
                let mut depth = 0i32;
                let mut end = None;
                for (k, ch) in after[b..].char_indices() {
                    match ch {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                end = Some(b + k);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let end = end.expect("unbalanced braces");
                for line in after[b + 1..end].lines() {
                    let l = norm(line);
                    if l.len() >= 6 && !l.starts_with("//") {
                        out.push(l);
                    }
                }
                search = from + end;
            }
            _ => break,
        }
    }
    out
}

fn check(name: &str, original: &str, port: &str) {
    let have: HashSet<String> = port.lines().map(norm).collect();
    let flat = norm(port);
    let bodies = device_bodies(original);
    assert!(bodies.len() > 5, "{name}: found no device bodies");
    let missing: Vec<&String> = bodies.iter().filter(|l| !have.contains(*l) && !flat.contains(l.as_str())).collect();
    assert!(missing.is_empty(), "{name}: {} original kernel-body lines are not in the port:\n{}", missing.len(), missing.iter().map(|l| l.as_str()).collect::<Vec<_>>().join("\n"));
    println!("{name}: {} kernel-body lines all present", bodies.len());
}

macro_rules! pair {
    ($test:ident, $name:literal, $orig:literal, $port:literal) => {
        #[test]
        fn $test() {
            check(
                $name,
                include_str!(concat!("../../../engine/strata/src/kernels/cuda/", $orig)),
                include_str!(concat!("../../cuda-driver/src/", $port)),
            );
        }
    };
}
pair!(kv_q4_bodies_are_literal, "kv_q4", "kv_q4.cu", "experimental_kv_q4.cu");
pair!(kv_q8_bodies_are_literal, "kv_q8", "kv_q8.cu", "experimental_kv_q8.cu");
pair!(kv_stream_bodies_are_literal, "kv_stream", "kv_stream.cu", "experimental_kv_stream.cu");
pair!(keyless_bodies_are_literal, "keyless", "keyless.cu", "experimental_keyless.cu");
pair!(qsa_attn_bodies_are_literal, "qsa_attn", "qsa_decode_attn.cu", "experimental_qsa_attn.cu");
pair!(cvec_bodies_are_literal, "cvec", "cvec.cu", "experimental_cvec.cu");
