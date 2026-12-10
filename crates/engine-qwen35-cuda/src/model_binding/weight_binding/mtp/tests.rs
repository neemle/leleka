//! Pins the MTP pack binding: exact receipts and runtime index, the RT contract's roles and shapes, malformed
//! descriptors never becoming an index, bounded rows and lossless Q2 planes keeping signed zeros, non-finite weights
//! refused, and an identity that cannot be recreated from metadata.

use super::{
    BindingIdentity, DESCRIPTORS, FLASH_NEXT_PACK, INDEX_LIMIT, InputBindingError, MtpIndex, MtpKind, MtpRole,
    QWEN4_35B_PACK, dense_of, interleave_q2, row_range, rt_dense_name, rt_dense_roles, rt_dense_shape,
    validate_identity, validate_numeric,
};
use leleka_cuda_driver::DraftShape;

#[test]
fn flash_next_layout_is_the_pinned_descriptor_table() {
    for d in DESCRIPTORS {
        assert_eq!(dense_of(&FLASH_NEXT_PACK, d.role), d.dense, "{}", d.name);
    }
    let end = DESCRIPTORS.iter().filter_map(|d| d.dense).map(|d| d.offset + d.bytes).max();
    assert_eq!(end, Some(FLASH_NEXT_PACK.dense_bytes()));
}

#[test]
fn qwen4_pack_sizes_are_those_of_its_shape_and_it_has_no_indexer() {
    let (pack, shape) = (&QWEN4_35B_PACK, QWEN4_35B_PACK.shape);
    assert_eq!(pack.dense_bytes(), shape.dense_bytes(pack.indexer) as u64);
    assert_eq!(pack.expert_bytes(), shape.expert_bank_bytes() as u64);
    assert_eq!(dense_of(pack, MtpRole::IndexKeyNorm), None);
    let text: String = shape
        .dense_tensors(pack.indexer)
        .iter()
        .map(|t| format!("{} {} {} {} {} {}\n", t.name, t.kind.name(), t.rows, t.columns, t.offset, t.bytes()))
        .collect();
    assert_eq!(text.len() as u64, pack.index_bytes());
    assert!(MtpIndex::inspect(pack, text.as_bytes()).is_ok());
    assert!(MtpIndex::inspect(&FLASH_NEXT_PACK, text.as_bytes()).is_err());
    use sha2::{Digest, Sha256};
    let digest: String = Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(digest, pack.files[0].2);
}

fn index() -> String {
    DESCRIPTORS
        .iter()
        .filter_map(|d| {
            d.dense.map(|m| {
                format!(
                    "{} {} {} {} {} {}\n",
                    d.name,
                    match m.kind {
                        MtpKind::Q8_0 => "q8_0",
                        MtpKind::Bf16 => "bf16",
                        MtpKind::F32 => "f32",
                        MtpKind::Q2_0 => unreachable!(),
                    },
                    m.rows,
                    m.columns,
                    m.offset,
                    m.bytes
                )
            })
        })
        .collect()
}
#[test]
fn exact_closed_receipts_and_runtime_index() {
    assert_eq!(DESCRIPTORS.len(), 31);
    assert_eq!(DESCRIPTORS.iter().map(|d| d.source_bytes).sum::<u64>(), 5_214_301_696);
    for d in DESCRIPTORS {
        assert_eq!(d.source_shape.iter().product::<u64>() * 2, d.source_bytes);
        assert_eq!(d.source_sha256.len(), 64);
        assert_eq!(d.source_file, format!("tensors/{}.bin", d.source_name));
    }
    let text = index();
    assert_eq!(text.len(), 1851);
    assert!(MtpIndex::inspect(&FLASH_NEXT_PACK, text.as_bytes()).is_ok());
    use sha2::{Digest, Sha256};
    assert_eq!(
        <[u8; 32]>::from(Sha256::digest(text.as_bytes())),
        [
            153, 20, 86, 207, 78, 178, 102, 235, 138, 136, 140, 52, 158, 84, 141, 17, 188, 100, 15, 93, 189, 145, 73,
            67, 154, 169, 120, 106, 240, 247, 50, 253
        ]
    );
}
#[test]
fn rt_contract_lists_the_consumed_dense_roles_by_name() {
    let roles = rt_dense_roles();
    assert_eq!(roles.len(), 26);
    assert!(!roles.contains(&MtpRole::ExpertDown) && !roles.contains(&MtpRole::IndexProjection));
    let mut names: Vec<_> = roles.iter().map(|r| rt_dense_name(*r).unwrap()).collect();
    assert!(names.contains(&"fc_embedding.weight"));
    assert!(names.contains(&"pre_fc_norm_hidden.weight"));
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 26);
    assert_rt_dense_shapes();
    assert_loader_names_are_q8_0_roles();
}
fn flash_shape_of(role: MtpRole) -> Option<(MtpKind, usize, usize)> {
    rt_dense_shape(DraftShape::FLASH_NEXT, role)
}
fn assert_rt_dense_shapes() {
    assert_eq!(flash_shape_of(MtpRole::QueryProjection), Some((MtpKind::Q8_0, 12288, 2560)));
    assert_eq!(flash_shape_of(MtpRole::Router), Some((MtpKind::Bf16, 512, 2560)));
    assert_eq!(flash_shape_of(MtpRole::KeyNorm), Some((MtpKind::F32, 1, 256)));
    assert_eq!(flash_shape_of(MtpRole::ExpertGateUp), None);
    assert_eq!(rt_dense_name(MtpRole::ExpertDown), None);
}
/// every nine-name requirement of the Original loader is a q8_0 role here
fn assert_loader_names_are_q8_0_roles() {
    for name in [
        "fc_embedding.weight",
        "fc_hidden.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
    ] {
        let role = DESCRIPTORS.iter().find(|d| d.name == name).unwrap().role;
        assert_eq!(flash_shape_of(role).unwrap().0, MtpKind::Q8_0, "{name}");
    }
}
#[test]
fn malformed_descriptor_input_never_becomes_index() {
    let good = index();
    for bad in [
        good.replace("q8_0 2560 2560 0 6963200", "bf16 2560 2560 0 6963200"),
        good.replace("fc_embedding.weight", "unknown"),
        good.replace("6963200 6963200", "1 6963200"),
        good.replace("2560 2560 0", "2560 2561 0"),
        good.replace("116058112 40960", "18446744073709551615 40960"),
        format!("{good}{}", good.lines().next().unwrap()),
        good.lines().skip(1).map(|s| format!("{s}\n")).collect(),
        good.replacen("6963200\n", "6963200 extra\n", 1),
        "x".repeat(INDEX_LIMIT + 1),
        "\u{00e9}".to_owned(),
    ] {
        assert!(MtpIndex::inspect(&FLASH_NEXT_PACK, bad.as_bytes()).is_err());
    }
}
#[test]
fn bounded_rows_and_lossless_q2_planes_preserve_signed_zero_and_codes() {
    assert_eq!(row_range(640, 720, 639, 1), Ok((460080, 720)));
    assert!(row_range(640, 720, 640, 1).is_err());
    assert!(row_range(640, 720, 0, 65).is_err());
    assert!(row_range(640, 720, usize::MAX, 1).is_err());
    assert!(row_range(640, usize::MAX, 1, 1).is_err());
    let codes: Vec<u8> = (0..32).collect();
    let scales = [0, 0x3c, 0, 0x80];
    let mut out = [0u8; 36];
    interleave_q2(&codes, &scales, &mut out).unwrap();
    assert_eq!(&out[..2], &[0, 0x3c]);
    assert_eq!(&out[2..18], &codes[..16]);
    assert_eq!(&out[18..20], &[0, 0x80]);
    assert_eq!(&out[20..], &codes[16..]);
    assert_eq!(interleave_q2(&codes, &[0, 0x7c, 0, 0], &mut out), Err(InputBindingError::NonFinite));
    assert!(interleave_q2(&codes, &[], &mut out).is_err());
}
#[test]
fn nonfinite_weights_refuse_and_zero_signs_remain_exact() {
    for (kind, bytes) in [
        (MtpKind::Bf16, vec![0x80, 0x7f]),
        (MtpKind::F32, f32::INFINITY.to_le_bytes().to_vec()),
        (MtpKind::Q8_0, {
            let mut v = vec![0; 34];
            v[1] = 0x7c;
            v
        }),
        (MtpKind::Q2_0, {
            let mut v = vec![0; 18];
            v[1] = 0x7e;
            v
        }),
    ] {
        assert_eq!(validate_numeric(kind, &bytes), Err(InputBindingError::NonFinite));
    }
    assert_eq!(validate_numeric(MtpKind::Bf16, &[0, 0x80]), Ok(()));
    assert_eq!(validate_numeric(MtpKind::F32, &(-0.0f32).to_le_bytes()), Ok(()));
}
#[test]
fn identity_is_opaque_and_not_recreated_from_metadata() {
    let first = BindingIdentity::test_identity();
    let second = BindingIdentity::test_identity();
    assert_eq!(validate_identity(&first, &first.clone()), Ok(()));
    assert_eq!(validate_identity(&first, &second), Err(InputBindingError::Metadata));
}
