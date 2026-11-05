//! New resident/dual-owner transport proof, reusing genuine original-first pins.
use super::*;
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

const SOURCE_SHA: &str = "a0134e0ac281d743089c54b09a3c221e645cc09a0a7a19041822230c3951ed7d";
const UPSTREAM: &str = "3cf03257f219afbe7334045ff7c6a06ac68c627d";
const CASE_FILES: [&str; 7] = [
    "weights.bin",
    "input.f32",
    "reference_q8.bin",
    "reference_streamk.f32",
    "reference_fixed_j64_streamk.f32",
    "reference_tiling.f32",
    "metadata.json",
];
const BUDGET: usize = 32 * 1024 * 1024;
struct Pin {
    bytes: usize,
    sha: String,
}
struct Receipt {
    root: PathBuf,
    files: BTreeMap<String, Pin>,
}

const ROOT_REFERENCE_SHA: &str = "752d9c2c2c77df57455384dedbfb191b524c6c1c5155d7cacf354fa51297e404";
#[test]
#[ignore = "ROOT-only new resident memory transport; actual CUDA"]
fn original_references_resident_chain_gather_dual_native_and_guards_exact() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_MMQ_NUMERIC").as_deref(),
        Ok("yes")
    );
    let expected = std::env::var("LELEKA_STRA169_MMQ_REFERENCE_MANIFEST_SHA").unwrap();
    assert_eq!(expected, ROOT_REFERENCE_SHA);
    let receipt = Receipt::load(
        PathBuf::from(std::env::var_os("LELEKA_STRA169_MMQ_REFERENCE_DIR").unwrap()),
        &expected,
    );
    let driver = Driver::load().unwrap();
    let c = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let mut w = c.mmq_workspace().unwrap();
    let sms = w.experiment.as_ref().unwrap().sms;
    assert!((1..=256).contains(&sms));
    assert_eq!(w.allocated_bytes(), 2272516 + sms as usize * 32768);
    let baseline = c.allocated_bytes();
    let formats = [
        (18, MmqFormat::Iq3XxsGateUp, 4),
        (22, MmqFormat::Iq2SGateUp, 64),
        (20, MmqFormat::Iq4NlDown, 4),
        (42, MmqFormat::Q2Down, 64),
    ];
    let mut owners = Vec::new();
    let mut words = 0;
    let mut packed = 0;
    for (kind, format, t) in formats {
        let raw = file(&receipt, kind, 4, "weights.bin");
        let data = file(&receipt, kind, t, "input.f32");
        let owner = c.mmq_weights(format, &raw).unwrap();
        assert_eq!(
            owner.allocated_bytes(),
            raw.len()
                + match kind {
                    20 => 216,
                    42 => 108,
                    _ => 0,
                }
        );
        let before = download(owner.native_buffer().unwrap(), owner.allocated_bytes());
        same(&before[..raw.len()], &raw, "dual raw identity");
        assert!(before[raw.len()..].iter().all(|v| *v == 0));
        native_owner(&c, &owner, &raw, &data);
        let (n, q) = direct(&receipt, &mut w, kind, t, &owner);
        words += n;
        packed += q;
        same(
            &download(owner.native_buffer().unwrap(), owner.allocated_bytes()),
            &before,
            "dual entire allocation immutable",
        );
        owners.push(owner);
    }
    assert_eq!((words, packed), (217600, 311040));
    let gathered = gather(&receipt, &mut w);
    assert_eq!(gathered, 269568);
    let chain_words = chain(&receipt, &mut w, 18, 4, &owners[0], &owners[2])
        + chain(&receipt, &mut w, 22, 64, &owners[1], &owners[3]);
    assert_eq!(chain_words, 304640);
    // Abandon a completed group without publication, then next genuine invocation.
    {
        let input = floats(&file(&receipt, 18, 4, "input.f32"));
        let mut chunk = w.prepare_gate_up_chunk(&input, 4).unwrap();
        let _private = chunk.gather_gate_up(&[0, 3]).unwrap();
    }
    assert_eq!(direct(&receipt, &mut w, 18, 4, &owners[0]), (2560, 20736));
    assert_eq!(
        witness(&mut w, &file(&receipt, 18, 4, "reference_q8.bin")),
        21
    );
    let charge = c.allocated_bytes();
    for t in [0, 65, u32::MAX] {
        assert!(matches!(
            w.prepare_gate_up_chunk(&[0.0; 2560], t),
            Err(Error::InvalidProjectionShape)
        ));
    }
    let mut invalid = floats(&file(&receipt, 18, 4, "input.f32"));
    *invalid.last_mut().unwrap() = f32::NAN;
    assert!(matches!(
        w.prepare_gate_up_chunk(&invalid, 4),
        Err(Error::InvalidQ8Activation)
    ));
    assert_eq!(c.allocated_bytes(), charge);
    assert!(!c.is_poisoned());
    let foreign = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let foreign_weight = foreign
        .mmq_weights(
            MmqFormat::Iq3XxsGateUp,
            &file(&receipt, 18, 4, "weights.bin"),
        )
        .unwrap();
    assert!(matches!(
        w.project(&foreign_weight, CHUNK, GATE, 4),
        Err(Error::ContextMismatch)
    ));
    foreign_weight.close().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    for ((kind, _, _), owner) in formats.into_iter().zip(owners) {
        let raw = file(&receipt, kind, 4, "weights.bin");
        let all = download(owner.native_buffer().unwrap(), owner.allocated_bytes());
        same(
            &all[..raw.len()],
            &raw,
            "all operations weight immutability",
        );
        assert!(all[raw.len()..].iter().all(|v| *v == 0));
        owner.close().unwrap();
    }
    assert_eq!(c.allocated_bytes(), baseline);
    w.close().unwrap();
    assert_eq!(c.allocated_bytes(), 0);
    assert!(!c.is_poisoned());
    c.close().unwrap();
    let small = driver
        .device(0)
        .unwrap()
        .create_context(2272515 + sms as usize * 32768)
        .unwrap();
    assert!(matches!(small.mmq_workspace(), Err(Error::BudgetExceeded)));
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
    println!(
        "Resident new transport exact:220160direct+304640chainF32+51200packetwords+14080nativewords,331776direct+269568gatherQ8bytes,21finitechecks,allocated0"
    );
}

// Admission-only alias of two REAL live allocations; never launched or minted.
// Drop restores the second allocation handle even if the tested call panics.
struct LivePacketAlias<'borrow, 'ctx> {
    buffer: &'borrow mut DeviceBuffer<'ctx>,
    original: Option<crate::ffi::BufferHandle>,
}

#[test]
#[ignore = "ROOT-only changed queued finite boundary and bulk Down copy; actual CUDA"]
fn queued_finite_chain_and_bulk_down_packets_exact() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_MMQ_NUMERIC").as_deref(),
        Ok("yes")
    );
    let expected = std::env::var("LELEKA_STRA169_MMQ_REFERENCE_MANIFEST_SHA").unwrap();
    assert_eq!(expected, ROOT_REFERENCE_SHA);
    let receipt = Receipt::load(
        PathBuf::from(std::env::var_os("LELEKA_STRA169_MMQ_REFERENCE_DIR").unwrap()),
        &expected,
    );
    const T: u32 = 4;
    const GU_BYTES: usize = 4 * 2560;
    const DOWN_BYTES: usize = 4 * 10240;
    const PACKET_BYTES: usize = 102400;
    let data = file(&receipt, 18, T, "input.f32");
    let gu_raw = file(&receipt, 18, T, "weights.bin");
    let down_raw = file(&receipt, 20, T, "weights.bin");
    finite(&data);
    let driver = Driver::load().unwrap();
    let c = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let foreign = driver
        .device(0)
        .unwrap()
        .create_context(PACKET_BYTES)
        .unwrap();
    let gu = c.mmq_weights(MmqFormat::Iq3XxsGateUp, &gu_raw).unwrap();
    let down = c.mmq_weights(MmqFormat::Iq4NlDown, &down_raw).unwrap();
    let weight_before = download(gu.native_buffer().unwrap(), gu.allocated_bytes());
    let down_weight_before = download(down.native_buffer().unwrap(), down.allocated_bytes());
    let mut w = c.mmq_workspace().unwrap();
    let sms = w.experiment.as_ref().unwrap().sms;
    assert!((1..=256).contains(&sms));
    let metadata = String::from_utf8(file(&receipt, 18, T, "metadata.json")).unwrap();
    assert_eq!(integer(&metadata, "nsm"), sms as usize);
    let persistent_charge = c.allocated_bytes();

    // Actual qualified nonresident baseline FIRST, with real original refs.
    let old = c.mmq_experiment().unwrap();
    let input = upload(&c, &data);
    let mut gate = c.allocate(GU_BYTES).unwrap();
    let mut up = c.allocate(GU_BYTES).unwrap();
    let (gate_values, q8) = old
        .project_observed(MmqProfile::OriginalAdaptive, &gu, &input, T, &mut gate)
        .unwrap();
    let (up_values, _) = old
        .project_observed(MmqProfile::OriginalAdaptive, &gu, &input, T, &mut up)
        .unwrap();
    compare(
        &gate_values,
        &file(&receipt, 18, T, "reference_streamk.f32"),
        "original GU",
    );
    same(
        &q8,
        &file(&receipt, 18, T, "reference_q8.bin"),
        "original D4",
    );
    let mut hidden = c.allocate(GU_BYTES).unwrap();
    c.moe_swiglu_columns(&gate, &up, &mut hidden, T as usize)
        .unwrap();
    let hidden_bytes = download(&hidden, GU_BYTES);
    finite(&hidden_bytes);
    let mut old_output = c.allocate(DOWN_BYTES).unwrap();
    let (down_values, down_q8) = old
        .project_observed(
            MmqProfile::OriginalAdaptive,
            &down,
            &hidden,
            T,
            &mut old_output,
        )
        .unwrap();
    let down_bytes = download(&old_output, DOWN_BYTES);
    compare(&down_values, &down_bytes, "qualified actual Down");
    same(
        &download(&input, data.len()),
        &data,
        "baseline source immutable",
    );
    old_output.release().unwrap();
    hidden.release().unwrap();
    up.release().unwrap();
    gate.release().unwrap();
    input.release().unwrap();
    old.close().unwrap();
    assert_eq!(c.allocated_bytes(), persistent_charge);

    let mut a = upload(&c, &vec![0xa5; PACKET_BYTES]);
    let mut b = upload(&c, &vec![0x5a; PACKET_BYTES]);
    let mut d = upload(&c, &vec![0x3c; PACKET_BYTES]);
    let mut short = upload(&c, &[0x7e; 4]);
    let charge = c.allocated_bytes();
    let before = [
        download(&a, PACKET_BYTES),
        download(&b, PACKET_BYTES),
        download(&d, PACKET_BYTES),
    ];
    let mut expected_packets = before.clone();
    {
        let mut prepared = w.prepare_gate_up_chunk(&floats(&data), T).unwrap();
        same(
            &download(prepared.workspace.buffer(INPUT).unwrap(), data.len()),
            &data,
            "queued source immutable",
        );
        same(
            &download(prepared.workspace.buffer(CHUNK).unwrap(), q8.len()),
            &q8,
            "queued chunk Q8",
        );
        let group = prepared.gather_gate_up(&[0, 1, 2, 3]).unwrap();
        same(
            &download(group.workspace.buffer(GROUP).unwrap(), q8.len()),
            &q8,
            "queued identity group Q8+tail",
        );
        let actual_hidden = group.gate_up(&gu, &gu).unwrap();
        same(
            &download(actual_hidden.workspace.buffer(GATE).unwrap(), GU_BYTES),
            &encoded(&gate_values),
            "queued finite Gate",
        );
        same(
            &download(actual_hidden.workspace.buffer(UP).unwrap(), GU_BYTES),
            &encoded(&up_values),
            "queued finite Up",
        );
        same(
            &download(actual_hidden.workspace.buffer(HIDDEN).unwrap(), GU_BYTES),
            &hidden_bytes,
            "queued finite hidden",
        );
        let actual = actual_hidden.down(&down).unwrap();
        same(
            &download(actual.workspace.buffer(DOWN_Q8).unwrap(), down_q8.len()),
            &down_q8,
            "queued Down Q8",
        );
        same(
            &download(actual.workspace.buffer(DOWN).unwrap(), DOWN_BYTES),
            &down_bytes,
            "queued finite Down",
        );
        assert_eq!(c.allocated_bytes(), charge);

        // All full packets, including untouched slots, compared after each bulk copy.
        actual
            .copy_down_columns_to_slots(&mut [(0, &mut a, 1), (3, &mut b, 8)])
            .unwrap();
        for (column, packet, slot) in [(0usize, 0usize, 1usize), (3, 1, 8)] {
            expected_packets[packet][slot * 10240..(slot + 1) * 10240]
                .copy_from_slice(&down_bytes[column * 10240..(column + 1) * 10240]);
        }
        for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
            same(
                &download(packet, PACKET_BYTES),
                expected,
                "two-packet copy+sentinels",
            );
        }
        actual
            .copy_down_columns_to_slots(&mut [(0, &mut a, 9), (1, &mut b, 0), (2, &mut d, 4)])
            .unwrap();
        for (column, packet, slot) in [(0usize, 0usize, 9usize), (1, 1, 0), (2, 2, 4)] {
            expected_packets[packet][slot * 10240..(slot + 1) * 10240]
                .copy_from_slice(&down_bytes[column * 10240..(column + 1) * 10240]);
        }
        for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
            same(
                &download(packet, PACKET_BYTES),
                expected,
                "three-packet copy+sentinels",
            );
        }
        assert_eq!(c.allocated_bytes(), charge);

        // Late-invalid entries must refuse before the earlier valid entry is copied.
        for (columns, slots) in [
            ([0, 0], [2, 2]),
            ([1, 0], [2, 2]),
            ([0, T], [2, 2]),
            ([0, u32::MAX], [2, 2]),
            ([0, 1], [2, 10]),
            ([0, 1], [2, u32::MAX]),
        ] {
            assert!(matches!(
                actual.copy_down_columns_to_slots(&mut [
                    (columns[0], &mut a, slots[0]),
                    (columns[1], &mut b, slots[1])
                ]),
                Err(Error::InvalidProjectionShape)
            ));
            for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
                same(
                    &download(packet, PACKET_BYTES),
                    expected,
                    "all-before-copy refusal",
                );
            }
            assert_eq!(c.allocated_bytes(), charge);
        }
        assert!(matches!(
            actual.copy_down_columns_to_slots(&mut []),
            Err(Error::InvalidProjectionShape)
        ));
        assert!(matches!(
            actual.copy_down_columns_to_slots(&mut [(0, &mut a, 2), (1, &mut short, 1)]),
            Err(Error::InvalidProjectionShape)
        ));
        same(&download(&short, 4), &[0x7e; 4], "short target unchanged");
        // RAII restoration runs on both the ordinary refusal and unwind path.
        let handle = a.handle;
        let mut alias = LivePacketAlias::new(&mut b, handle);
        let alias_result =
            actual.copy_down_columns_to_slots(&mut [(0, &mut a, 2), (1, alias.buffer(), 2)]);
        drop(alias);
        assert!(matches!(alias_result, Err(Error::OutputAliasesInput)));
        for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
            same(
                &download(packet, PACKET_BYTES),
                expected,
                "alias refusal and restored real owner",
            );
        }
        let mut foreign_packet = upload(&foreign, &before[0]);
        assert!(matches!(
            actual.copy_down_columns_to_slots(&mut [(0, &mut a, 2), (1, &mut foreign_packet, 2)]),
            Err(Error::ContextMismatch)
        ));
        same(
            &download(&foreign_packet, PACKET_BYTES),
            &before[0],
            "foreign destination unchanged",
        );
        foreign_packet.release().unwrap();
        assert_eq!(foreign.allocated_bytes(), 0);
        for (packet, expected) in [&a, &b, &d].iter().zip(&expected_packets) {
            same(
                &download(packet, PACKET_BYTES),
                expected,
                "foreign/short refusal no partial write",
            );
        }
        same(
            &download(actual.workspace.buffer(DOWN).unwrap(), DOWN_BYTES),
            &down_bytes,
            "copy source immutable",
        );
        assert!(!c.is_poisoned());
        assert_eq!(c.allocated_bytes(), charge);
        // Test-only actual status observation, not a forged finite producer: last
        // output word NaN must be visible after the queued compact witness completes.
        actual.workspace.buffers[DOWN]
            .as_mut()
            .unwrap()
            .copy_from_range(DOWN_BYTES - 4, &f32::NAN.to_le_bytes())
            .unwrap();
        assert!(matches!(
            actual.workspace.finite(DOWN, DOWN_BYTES / 4, false),
            Err(Error::NonFiniteMmqOutput("Down"))
        ));
        actual.workspace.buffers[DOWN]
            .as_mut()
            .unwrap()
            .copy_from_range(0, &down_bytes)
            .unwrap();
        actual
            .workspace
            .finite(DOWN, DOWN_BYTES / 4, false)
            .unwrap();
        assert!(!c.is_poisoned());
        assert_eq!(c.allocated_bytes(), charge);
        short.release().unwrap();
        d.release().unwrap();
        b.release().unwrap();
        a.release().unwrap();
    } // End exclusive actual lease before observing next immutable source/weights.
    assert_eq!(c.allocated_bytes(), persistent_charge);
    same(
        &download(gu.native_buffer().unwrap(), gu.allocated_bytes()),
        &weight_before,
        "GU full weight owner unchanged",
    );
    same(
        &download(down.native_buffer().unwrap(), down.allocated_bytes()),
        &down_weight_before,
        "Down full weight owner unchanged",
    );
    w.close().unwrap();
    down.close().unwrap();
    gu.close().unwrap();
    assert_eq!(c.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
    c.close().unwrap();
    println!(
        "Queued changed seam exact:7680GUhidden+10240Down+153600packetwords;fullQ8;10bulkguards;lateNaNstatus;allocated0"
    );
}

#[path = "mmq_resident_gpu/digest_fn.rs"]
mod digest_fn;
#[allow(unused_imports)]
use digest_fn::digest;
#[allow(unused_imports)]
use digest_fn::hex;
#[allow(unused_imports)]
use digest_fn::read_regular;
#[allow(unused_imports)]
use digest_fn::field;
#[allow(unused_imports)]
use digest_fn::integer;
#[allow(unused_imports)]
use digest_fn::finite;
#[allow(unused_imports)]
use digest_fn::compare;
#[allow(unused_imports)]
use digest_fn::upload;
#[allow(unused_imports)]
use digest_fn::download;
#[allow(unused_imports)]
use digest_fn::floats;
#[allow(unused_imports)]
use digest_fn::encoded;
#[allow(unused_imports)]
use digest_fn::file;
#[allow(unused_imports)]
use digest_fn::same;
#[allow(unused_imports)]
use digest_fn::raw_format;
#[path = "mmq_resident_gpu/native_owner_fn.rs"]
mod native_owner_fn;
#[allow(unused_imports)]
use native_owner_fn::native_owner;
#[allow(unused_imports)]
use native_owner_fn::direct;
#[allow(unused_imports)]
use native_owner_fn::gather;
#[path = "mmq_resident_gpu/chain_fn.rs"]
mod chain_fn;
#[allow(unused_imports)]
use chain_fn::chain;
#[allow(unused_imports)]
use chain_fn::witness;
#[path = "mmq_resident_gpu/impl_drop_for_livepacketalias.rs"]
mod impl_drop_for_livepacketalias;
