//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

fn count_params(source: &str, name: &str) -> (Vec<&'static str>, u32) {
    let at = source
        .find(&format!(" {name}("))
        .unwrap_or_else(|| panic!("{name} not in source"));
    let head = &source[..at];
    let decl = head
        .rfind("extern \"C\" __global__")
        .expect("extern C entry");
    let bounds = head[decl..]
        .split("__launch_bounds__(")
        .nth(1)
        .expect("launch bounds");
    let threads: u32 = bounds.split(')').next().unwrap().trim().parse().unwrap();
    let rest = &source[at + name.len() + 2..];
    let close = rest.find(") {").expect("parameter list end");
    let kinds = rest[..close]
        .split(',')
        .map(|param| {
            let p = param.trim();
            if p.contains('*') {
                "ptr"
            } else if p.starts_with("long long") {
                "i64"
            } else if p.starts_with("int ") {
                "i32"
            } else if p.starts_with("float ") {
                "f32"
            } else {
                panic!("unrecognised parameter `{p}` of {name}")
            }
        })
        .collect();
    (kinds, threads)
}

#[test]
fn every_entry_signature_matches_its_cuda_source() {
    let mut checked = 0;
    for program in Program::ALL {
        for entry in program.entries() {
            let name = entry.name.to_str().unwrap();
            let (kinds, threads) = count_params(program.source(), name);
            let want: Vec<&str> = entry
                .args
                .iter()
                .map(|a| match a {
                    Arg::Ptr | Arg::PtrOpt => "ptr",
                    Arg::I32 => "i32",
                    Arg::I64 => "i64",
                    Arg::F32 => "f32",
                })
                .collect();
            assert_eq!(kinds, want, "{name}");
            assert_eq!(
                threads,
                entry.block.iter().product::<u32>(),
                "{name} launch bounds"
            );
            assert!(entry.args.len() <= MAX_ENTRY_ARGUMENTS, "{name}");
            checked += 1;
        }
    }
    assert_eq!(checked, 17);
}

#[test]
fn index_constants_point_at_the_named_entries() {
    let n = |p: Program, i: usize| p.entries()[i].name.to_str().unwrap();
    assert_eq!(n(Program::KvQ4, FWHT256), "leleka_fwht256_f32");
    assert_eq!(n(Program::KvQ4, Q4_APPEND_STEP), "leleka_kv_append_q4_step");
    assert_eq!(
        n(Program::KvQ4, Q4_APPEND_BATCH),
        "leleka_kv_append_q4_batch"
    );
    assert_eq!(n(Program::KvQ4, Q4_GATHER_STEP), "leleka_kv_gather_q4_step");
    assert_eq!(n(Program::KvQ8, Q8_APPEND_STEP), "leleka_kv_append_q8_step");
    assert_eq!(n(Program::KvQ8, Q8_GATHER_STEP), "leleka_kv_gather_q8_step");
    assert_eq!(n(Program::KvStream, STREAM_RESET), "leleka_kv_stream_reset");
    assert_eq!(
        n(Program::KvStream, STREAM_RESOLVE),
        "leleka_kv_stream_resolve"
    );
    assert_eq!(n(Program::KvStream, STREAM_COPY), "leleka_kv_stream_copy");
    assert_eq!(n(Program::KvStream, RING_TABLE), "leleka_kv_ring_table");
    assert_eq!(n(Program::KvStream, COPY_U4), "leleka_kv_copy_u4");
    assert_eq!(
        n(Program::Keyless, KEYLESS_ROUTE),
        "leleka_keyless_route_query"
    );
    assert_eq!(
        n(Program::QsaAttn, ATTN_CHUNK_M2),
        "leleka_qsa_attn_chunk_m2"
    );
    assert_eq!(
        n(Program::QsaAttn, ATTN_CHUNK_M3),
        "leleka_qsa_attn_chunk_m3"
    );
    assert_eq!(
        n(Program::QsaAttn, ATTN_CHUNK_M4),
        "leleka_qsa_attn_chunk_m4"
    );
    assert_eq!(n(Program::QsaAttn, ATTN_MERGE), "leleka_qsa_attn_merge");
    assert_eq!(n(Program::Cvec, CVEC_APPLY), "leleka_cvec_apply");
}

#[test]
fn every_mode_is_off_by_default_and_programs_need_an_explicit_one() {
    let none = OptIn::default();
    assert!(none.is_empty());
    assert_eq!(none.digest_text(), "");
    for program in Program::ALL {
        assert!(!none.enables(program));
        assert_eq!(
            admit(program, &none),
            Err(ExperimentalError::NotEnabled(program.name()))
        );
        assert!(!program.needed_by().is_empty());
    }
    let q4 = OptIn::default().with(Mode::KvQ40);
    assert!(q4.enables(Program::KvQ4) && q4.enables(Program::QsaAttn));
    assert!(
        !q4.enables(Program::KvStream)
            && !q4.enables(Program::Cvec)
            && !q4.enables(Program::KvQ8)
    );
    let k = OptIn::default().with(Mode::KeylessVOnly);
    assert!(
        k.enables(Program::Keyless) && k.enables(Program::KvQ8) && !k.enables(Program::KvQ4)
    );
    assert_eq!(
        OptIn::default()
            .with(Mode::KvStreamed)
            .with(Mode::KvQ40)
            .digest_text(),
        "kv-q4_0,kv-streamed"
    );
    // every mode reaches at least one program, and the names are unique
    for mode in Mode::ALL {
        assert!(
            Program::ALL.iter().any(|p| p.needed_by().contains(&mode)),
            "{mode:?}"
        );
    }
    let names: std::collections::BTreeSet<_> = Mode::ALL.iter().map(|m| m.name()).collect();
    assert_eq!(names.len(), Mode::ALL.len());
}

#[test]
fn sealed_assets_match_their_pins_and_export_every_entry() {
    use crate::sealed_ptx::test_support::{
        assert_nvcc_13_2_86, assert_real_sm120_ptx, one_byte_corrupted, one_byte_longer, one_byte_shorter, with_embedded_nul,
        without_terminator,
    };
    let all = OptIn::NONE
        .with(Mode::KvQ40)
        .with(Mode::KvK8V4)
        .with(Mode::KeylessVOnly)
        .with(Mode::KvStreamed)
        .with(Mode::ControlVectors);
    for program in Program::ALL {
        // Sealed with nvcc 13.2.86 on 2026-10-15; structure and pin only (no numerical claim, GPU load is
        // verified separately by the host smokes).
        let ptx = program.ptx();
        let names = program.entries().iter().map(|e| e.name.to_str().unwrap());
        assert_real_sm120_ptx(program.name(), ptx, names);
        assert_nvcc_13_2_86(program.name(), ptx);
        let pin = program.pin();
        assert_ne!(pin.source_sha256, [0; 32], "{}", program.name());
        assert_ne!(pin.ptx_sha256, [0; 32], "{}", program.name());
        assert_eq!(pin.ptx_sha256, qwen_ffi::sha256(&ptx[..ptx.len() - 1]), "{}", program.name());
        // a program re-synced after the seal (PENDING_RESEAL) keeps its old PTX and refuses to open
        let expected = if PENDING_RESEAL.contains(&program) {
            Err(ExperimentalError::Unpinned(program.name()))
        } else {
            Ok(())
        };
        assert_eq!(admit(program, &all), expected, "{}", program.name());
        // the opt-in gate still comes first
        assert_eq!(
            admit(program, &OptIn::NONE),
            Err(ExperimentalError::NotEnabled(program.name()))
        );
        // the pin guard still refuses every deviation, on synthetic copies of the real PTX
        let refuse = Err(ExperimentalError::Unpinned(program.name()));
        assert_eq!(admit_ptx(program, one_byte_corrupted(ptx), pin), refuse);
        assert_eq!(admit_ptx(program, one_byte_shorter(ptx), pin), refuse);
        assert_eq!(admit_ptx(program, one_byte_longer(ptx), pin), refuse);
        assert_eq!(admit_ptx(program, with_embedded_nul(ptx), pin), refuse);
        assert_eq!(admit_ptx(program, without_terminator(ptx), pin), refuse);
        let mut wrong_digest = *pin;
        wrong_digest.ptx_sha256[0] ^= 1;
        assert_eq!(admit_ptx(program, ptx, &wrong_digest), refuse);
        for zeroed in [
            PtxPin { source_sha256: [0; 32], ..*pin },
            PtxPin { ptx_sha256: [0; 32], ..*pin },
        ] {
            assert_eq!(admit_ptx(program, ptx, &zeroed), refuse);
        }
    }
}

#[test]
fn pending_reseal_lists_exactly_the_unsealed_sources() {
    for program in Program::ALL {
        assert_eq!(
            source_is_sealed(program),
            !PENDING_RESEAL.contains(&program),
            "{}: PENDING_RESEAL and the source digest of the pin disagree (after a server reseal the list must shrink, after a .cu edit without reseal it must grow)",
            program.name()
        );
    }
    for (i, program) in PENDING_RESEAL.iter().enumerate() {
        assert!(
            !PENDING_RESEAL[i + 1..].contains(program),
            "{} listed twice",
            program.name()
        );
    }
}

#[test]
fn a_program_whose_source_is_newer_than_its_ptx_refuses_even_with_a_matching_ptx_digest() {
    let all = OptIn::NONE
        .with(Mode::KvQ40)
        .with(Mode::KvK8V4)
        .with(Mode::KeylessVOnly)
        .with(Mode::KvStreamed)
        .with(Mode::ControlVectors);
    for &program in PENDING_RESEAL {
        // the PTX bytes are the sealed ones and match their digest ...
        assert_eq!(admit_ptx(program, program.ptx(), program.pin()), Ok(()));
        // ... but they were not built from the checked-in source: admit fails closed
        assert!(!source_is_sealed(program));
        assert_eq!(
            admit(program, &all),
            Err(ExperimentalError::Unpinned(program.name()))
        );
    }
}

#[test]
fn a_matching_pin_admits_and_any_difference_refuses() {
    static GOOD: &[u8] = b".version 8.7\n.target sm_120\n\0";
    let pin = PtxPin {
        source_sha256: [1; 32],
        ptx_sha256: qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]),
    };
    assert_eq!(admit_ptx(Program::Cvec, GOOD, &pin), Ok(()));
    let wrong = PtxPin {
        ptx_sha256: [2; 32],
        ..pin
    };
    assert_eq!(
        admit_ptx(Program::Cvec, GOOD, &wrong),
        Err(ExperimentalError::Unpinned("cvec"))
    );
    let half = PtxPin {
        source_sha256: [0; 32],
        ..pin
    };
    assert_eq!(
        admit_ptx(Program::Cvec, GOOD, &half),
        Err(ExperimentalError::Unpinned("cvec"))
    );
    static NO_NUL: &[u8] = b".version 8.7\n";
    let p2 = PtxPin {
        source_sha256: [1; 32],
        ptx_sha256: qwen_ffi::sha256(NO_NUL),
    };
    assert!(admit_ptx(Program::Cvec, NO_NUL, &p2).is_err());
    static EMBEDDED: &[u8] = b"a\0b\0";
    let p3 = PtxPin {
        source_sha256: [1; 32],
        ptx_sha256: qwen_ffi::sha256(b"a\0b"),
    };
    assert!(admit_ptx(Program::Cvec, EMBEDDED, &p3).is_err());
}

#[test]
fn kv_geometry_matches_the_originals_host_wrappers() {
    let s = KvShape::real();
    assert_eq!(fwht_grid(1), Ok([1, 1, 1]));
    assert_eq!(fwht_grid(4), Ok([1, 1, 1]));
    assert_eq!(fwht_grid(5), Ok([2, 1, 1]));
    assert!(fwht_grid(0).is_err());
    assert_eq!(q4_step_grid(&s), Ok([2, 8, 2]));
    assert_eq!(q4_batch_grid(7, &s), Ok([7, 2, 8]));
    assert!(q4_batch_grid(0, &s).is_err());
    // 3 ids * 2 heads * 8 blocks = 48 blocks, 4 per grid block
    assert_eq!(q4_gather_grid(3, &s), Ok([12, 1, 1]));
    assert_eq!(q4_gather_grid(1, &s), Ok([4, 1, 1]));
    assert_eq!(q8_step_grid(&s, true), Ok([2, 4, 2]));
    assert_eq!(q8_step_grid(&s, false), Ok([2, 4, 1]));
    // 5 ids * 2 heads * 64 float4 = 640 threads
    assert_eq!(q8_gather_grid(5, &s), Ok([3, 1, 1]));
    let odd = KvShape { head_dim: 192, ..s };
    assert!(odd.check_q8().is_ok() && odd.check_q4().is_err() && odd.check_attn().is_err());
    assert!(KvShape { head_dim: 100, ..s }.check_q8().is_err());
    assert!(KvShape { kv_heads: 0, ..s }.check_q4().is_err());
    assert!(KvShape { page_size: 0, ..s }.check_q8().is_err());
    assert_eq!(copy_u4_grid(1), Ok([1, 1, 1]));
    assert_eq!(copy_u4_grid(129), Ok([2, 1, 1]));
    assert_eq!(copy_u4_grid(1 << 40), Ok([4096, 1, 1]));
    assert_eq!(attn_chunk_grid(64, &s, 3), Ok([1, 2, 3]));
    assert_eq!(attn_chunk_grid(65, &s, 1), Ok([2, 2, 1]));
    assert_eq!(attn_merge_grid(&s, 4), Ok([24, 4, 1]));
    assert!(attn_chunk_grid(0, &s, 1).is_err() && attn_chunk_grid(64, &s, 65_536).is_err());
    assert_eq!(keyless_grid(3, 24), Ok([72, 1, 1]));
    assert!(keyless_grid(0, 24).is_err());
    assert_eq!(keyless_matrices_bytes(24), 24 * 65_536 * 4);
    assert_eq!(cvec_grid(4, 3, 2560), Ok([4, 3, 1]));
    assert!(
        cvec_grid(4, 3, 4097).is_err()
            && cvec_grid(4, 3, 0).is_err()
            && cvec_grid(0, 3, 2560).is_err()
    );
}

#[test]
fn byte_sizes_agree_with_the_reference_layouts() {
    use leleka_experimental_ref::layout::{KvFormat, kv_pool_bytes, pool_arrays};
    let s = KvShape::real();
    let q = QsaShapes::real();
    let pages = 11;
    let arrays = pool_arrays(KvFormat::Q4_0, &q, pages);
    assert_eq!(arrays[0].bytes, s.q4_bytes(pages));
    assert_eq!(arrays[1].bytes, s.q4_bytes(pages));
    let arrays = pool_arrays(KvFormat::Int8, &q, pages);
    assert_eq!(arrays[0].bytes, s.q8_code_bytes(pages));
    assert_eq!(arrays[2].bytes, s.q8_scale_bytes(pages));
    let k8v4 = pool_arrays(KvFormat::K8V4, &q, pages);
    assert_eq!(
        (k8v4[0].bytes, k8v4[1].bytes, k8v4[2].bytes),
        (
            s.q8_code_bytes(pages),
            s.q8_scale_bytes(pages),
            s.q4_bytes(pages)
        )
    );
    // 576 B per cell and layer for Q4_0, one page = 4 cells
    assert_eq!(
        kv_pool_bytes(KvFormat::Q4_0, &q, pages),
        pages * 4 * 576 + 64
    );
    assert_eq!(s.q4_bytes(pages) * 2, pages * 4 * 576);
    assert_eq!(s.gather_scratch_bytes(2048), 2048 * 2 * 256 * 2);
    assert_eq!(attn_scratch_floats(2048, &s), 32 * 24 * 258 + 64);
    assert_eq!(fwht_bytes(24), 24 * 1024);
    assert_eq!(s.as_qsa(), q);
}

#[test]
fn stream_resolve_guards_are_the_originals() {
    let s = KvShape::real();
    assert_eq!(check_stream_resolve(&s, 5120, 1, 2048), Ok(()));
    assert!(
        matches!(check_stream_resolve(&s, 1023, 1, 8), Err(ExperimentalError::Invalid(m)) if m.contains("fewer slots"))
    );
    assert!(
        matches!(check_stream_resolve(&s, 1024, 8, 4096), Err(ExperimentalError::Invalid(m)) if m.contains("distinct blocks"))
    );
    assert!(check_stream_resolve(&s, 5120, 0, 8).is_err());
    let misaligned = KvShape {
        kv_heads: 1,
        page_size: 1,
        ..s
    };
    assert!(
        matches!(check_stream_resolve(&misaligned, 5120, 1, 8), Err(ExperimentalError::Invalid(m)) if m.contains("16 bytes"))
    );
}
