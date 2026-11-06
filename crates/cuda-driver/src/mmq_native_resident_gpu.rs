//! Actual public fixed-ID input and independently extracted expert215; diagnostic, not GateB.
use super::*;
use std::collections::BTreeMap;
use std::fs::{DirBuilder, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
// Restoration happens on panic too; never let two actual allocations drop the same handle.
struct Alias<'a, 'c> {
    workspace: &'a mut MmqWorkspace<'c>,
    saved: Option<ffi::BufferHandle>,
}
/// The native-first products of every stage and the native Q8 bytes of the Gate/Up and Down inputs.
struct Native {
    stages: [Vec<u8>; 4],
    gu_q8: Vec<u8>,
    down_q8: Vec<u8>,
}

/// The expert215 raw slices and the output directory.
struct Real<'a> {
    root: &'a Path,
    data: &'a [u8],
    raw: [&'a [u8]; 3],
}

fn finite_download(buffer: &DeviceBuffer<'_>) -> Vec<u8> {
    let b = download(buffer);
    assert!(finite_f32(&b));
    b
}

fn load_weights<'c>(context: &'c Context<'c>, raw: [&[u8]; 3]) -> ([MmqWeights<'c>; 3], Vec<Vec<u8>>) {
    let weights = [
        context.mmq_weights(MmqFormat::Iq3XxsGateUp, raw[0]).unwrap(),
        context.mmq_weights(MmqFormat::Iq3XxsGateUp, raw[1]).unwrap(),
        context.mmq_weights(MmqFormat::Iq4NlDown, raw[2]).unwrap(),
    ];
    let immutable_weights: Vec<_> = weights.iter().map(|w| download(w.native_buffer().unwrap())).collect();
    for (actual, raw) in immutable_weights.iter().zip(raw) {
        assert_eq!(&actual[..raw.len()], raw);
        assert!(actual[raw.len()..].iter().all(|v| *v == 0));
    }
    (weights, immutable_weights)
}

/// Native FIRST for one row: both genuine scalar GU, original SwiGLU, scalar Down, full finite reads.
fn native_row(context: &Context<'_>, weights: &[MmqWeights<'_>; 3], row: &[u8], native: &mut Native) {
    let input = upload(context, row);
    let prepared = context.prepare_routed_gate_up_q8(&input).unwrap();
    native.gu_q8.extend(download(prepared.scratch.as_ref().unwrap()));
    let mut outputs = [context.allocate(2560).unwrap(), context.allocate(2560).unwrap()];
    for i in 0..2 {
        weights[i].native_gate_up_prepared(&prepared, &mut outputs[i]).unwrap();
        native.stages[i].extend(finite_download(&outputs[i]));
    }
    let mut hidden = context.allocate(2560).unwrap();
    context.moe_swiglu_f32(&outputs[0], &outputs[1], &mut hidden).unwrap();
    native.stages[2].extend(finite_download(&hidden));
    native.down_q8.extend(native_hidden_q8(context, &hidden));
    let mut output = context.allocate(10240).unwrap();
    weights[2].native_q8_1(&hidden, &mut output).unwrap();
    native.stages[3].extend(finite_download(&output));
    assert_eq!(download(&input), row);
    for b in outputs.into_iter().chain([hidden, output]) {
        b.release().unwrap();
    }
    prepared.close().unwrap();
    input.release().unwrap();
}

fn native_first(context: &Context<'_>, weights: &[MmqWeights<'_>; 3], data: &[u8]) -> Native {
    let mut native =
        Native { stages: [Vec::new(), Vec::new(), Vec::new(), Vec::new()], gu_q8: Vec::new(), down_q8: Vec::new() };
    for row in 0..2 {
        native_row(context, weights, &data[row * 10240..(row + 1) * 10240], &mut native);
    }
    native
}

/// Write the finite Gate, Up and hidden products of `hidden` as `{name}.{suffix}.f32`.
fn write_gate_up(root: &Path, hidden: &MmqHidden<'_, '_>, suffix: &str) {
    for (slot, name) in [(GATE, "gate"), (UP, "up"), (HIDDEN, "hidden")] {
        let b = prefix(hidden.workspace.buffer(slot).unwrap(), 5120);
        assert!(finite_f32(&b));
        write_file(root, &format!("{name}.{suffix}.f32"), &b);
    }
}

fn write_down_chain(root: &Path, output: &FiniteMmqOutput<'_, '_>, name: &str) {
    let b = prefix(output.workspace.buffer(DOWN).unwrap(), 20480);
    assert!(finite_f32(&b));
    write_file(root, name, &b);
}

fn native_chunk(
    root: &Path,
    w: &mut MmqWorkspace<'_>,
    weights: &[MmqWeights<'_>; 3],
    (source, gu_q8): (&[f32], &[u8]),
) {
    let mut chunk = w.prepare_gate_up_chunk(source, 2).unwrap();
    let packed = prefix(chunk.workspace.buffer(CHUNK).unwrap(), 14976);
    let q = prefix(chunk.workspace.native_activation.as_ref().unwrap().buffer().unwrap(), 5760);
    assert_eq!(q, gu_q8);
    associate(&q, &packed, 2560);
    write_file(root, "gu.native_q8.bin", &q);
    write_file(root, "gu.native_d4.bin", &packed);
    let group = chunk.gather_gate_up(&[0, 1]).unwrap();
    assert_eq!(prefix(group.workspace.buffer(GROUP).unwrap(), 14976), packed);
    let hidden = group.gate_up(&weights[0], &weights[1]).unwrap();
    write_gate_up(root, &hidden, "native_compatible");
    let output = hidden.down(&weights[2]).unwrap();
    write_down_chain(root, &output, "down_chain.native_compatible.f32");
}

fn original_chunk(root: &Path, original: &mut MmqWorkspace<'_>, weights: &[MmqWeights<'_>; 3], source: &[f32]) {
    let mut chunk = original.prepare_gate_up_chunk(source, 2).unwrap();
    let oldq = prefix(chunk.workspace.buffer(CHUNK).unwrap(), 14976);
    assert!(oldq[5760..].iter().all(|v| *v == 0));
    write_file(root, "gu.original_d4.bin", &oldq);
    let hidden = chunk.gather_gate_up(&[0, 1]).unwrap().gate_up(&weights[0], &weights[1]).unwrap();
    write_gate_up(root, &hidden, "original_d4");
    let output = hidden.down(&weights[2]).unwrap();
    write_down_chain(root, &output, "down_chain.original_d4.f32");
}

/// Same native-hidden isolation uses only an actual raw scratch upload + private numeric helpers.
/// No MmqHidden product is forged from host data.
fn same_source(
    root: &Path,
    (workspace, arm): (&mut MmqWorkspace<'_>, &str),
    weights: &[MmqWeights<'_>; 3],
    (native, down_layout): (&Native, Layout),
) {
    workspace.buffers[HIDDEN].as_mut().unwrap().copy_from_range(0, &native.stages[2]).unwrap();
    workspace.quantize(HIDDEN, DOWN_Q8, down_layout).unwrap();
    let packed = prefix(workspace.buffer(DOWN_Q8).unwrap(), 11520);
    assert!(packed[2304..].iter().all(|v| *v == 0));
    if arm == "native_compatible" {
        let q = prefix(workspace.native_activation.as_ref().unwrap().buffer().unwrap(), 1440);
        assert_eq!(q, native.down_q8);
        associate(&q, &packed, 640);
        write_file(root, "down.native_q8.bin", &q);
    }
    write_file(root, &format!("down.{arm}.d4.bin"), &packed);
    workspace.project(&weights[2], DOWN_Q8, DOWN, 2).unwrap();
    let b = prefix(workspace.buffer(DOWN).unwrap(), 20480);
    assert!(finite_f32(&b));
    write_file(root, &format!("down_same_source.{arm}.f32"), &b);
}

/// The metrics of every stage and arm against the native products.
fn measure_all(root: &Path, native: &Native) -> String {
    let mut metrics = String::new();
    for (i, role) in ["gate", "up", "hidden", "down_chain"].into_iter().enumerate() {
        write_file(root, &format!("{role}.native.f32"), &native.stages[i]);
        for arm in ["native_compatible", "original_d4"] {
            let b = read(&root.join(format!("{role}.{arm}.f32")), native.stages[i].len());
            metrics.push_str(&measure(2, role, arm, &native.stages[i], &b));
        }
    }
    for arm in ["native_compatible", "original_d4"] {
        let b = read(&root.join(format!("down_same_source.{arm}.f32")), 20480);
        metrics.push_str(&measure(2, "down_same_source", arm, &native.stages[3], &b));
    }
    metrics
}

/// Closed new-policy guards, all before any output publication.
fn chunk_guards(foreign: &Context<'_>, w: &mut MmqWorkspace<'_>, gate: &[u8], (source, gu_layout): (&[f32], Layout)) {
    assert!(matches!(w.prepare_gate_up_chunk(source, 0), Err(Error::InvalidProjectionShape)));
    assert!(matches!(w.prepare_gate_up_chunk(source, 65), Err(Error::InvalidProjectionShape)));
    assert!(matches!(w.prepare_gate_up_chunk(&source[..source.len() - 1], 2), Err(Error::InvalidQ8Activation)));
    let foreign_weights = foreign.mmq_weights(MmqFormat::Iq3XxsGateUp, gate).unwrap();
    assert_eq!(w.project(&foreign_weights, CHUNK, GATE, 2), Err(Error::ContextMismatch));
    foreign_weights.close().unwrap();
    let saved = w.buffers[CHUNK].as_ref().unwrap().handle;
    w.buffers[CHUNK].as_mut().unwrap().handle = w.buffers[INPUT].as_ref().unwrap().handle;
    {
        let alias = Alias { workspace: w, saved };
        assert_eq!(alias.workspace.quantize(INPUT, CHUNK, gu_layout), Err(Error::OutputAliasesInput));
    }
}

/// Actual late device NaN: native status admission refuses, context stays unpoisoned.
fn nan_guards(
    context: &Context<'_>,
    w: &mut MmqWorkspace<'_>,
    data: &[u8],
    (native, layouts): (&Native, (Layout, Layout)),
) {
    let (gu_layout, down_layout) = layouts;
    for (slot, packed, layout, valid) in
        [(INPUT, CHUNK, gu_layout, data), (HIDDEN, DOWN_Q8, down_layout, native.stages[2].as_slice())]
    {
        let mut bad = valid.to_vec();
        let n = bad.len();
        bad[n - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        w.buffers[slot].as_mut().unwrap().copy_from_range(0, &bad).unwrap();
        assert_eq!(w.quantize(slot, packed, layout), Err(Error::InvalidQ8Activation));
        assert!(!context.is_poisoned());
        w.buffers[slot].as_mut().unwrap().copy_from_range(0, valid).unwrap();
        w.quantize(slot, packed, layout).unwrap();
    }
}

fn budget_guard(device: &Device<'_>) {
    let small = device.create_context(184319).unwrap();
    assert!(matches!(small.native_mmq_workspace(), Err(Error::BudgetExceeded)));
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
}

/// The whole diagnostic; panics are caught by the caller so the contexts are always closed.
fn diagnose<'c>(real: &Real<'_>, device: &Device<'_>, (context, foreign): (&'c Context<'c>, &Context<'_>)) {
    let (weights, immutable_weights) = load_weights(context, real.raw);
    let native = native_first(context, &weights, real.data);
    let mut w = context.native_mmq_workspace().unwrap();
    let mut original = context.mmq_workspace().unwrap();
    assert_eq!(w.allocated_bytes() - original.allocated_bytes(), 184320);
    let gu_layout = MmqFormat::Iq3XxsGateUp.layout(2).unwrap();
    let down_layout = MmqFormat::Iq4NlDown.layout(2).unwrap();
    assert_eq!((gu_layout.payload, gu_layout.packed), (5760, 14976));
    assert_eq!((down_layout.payload, down_layout.packed), (2304, 11520));
    let source = floats(real.data);
    native_chunk(real.root, &mut w, &weights, (&source[..], &native.gu_q8[..]));
    original_chunk(real.root, &mut original, &weights, &source);
    same_source(real.root, (&mut w, "native_compatible"), &weights, (&native, down_layout));
    same_source(real.root, (&mut original, "original_d4"), &weights, (&native, down_layout));
    let metrics = measure_all(real.root, &native);
    chunk_guards(foreign, &mut w, real.raw[0], (&source[..], gu_layout));
    nan_guards(context, &mut w, real.data, (&native, (gu_layout, down_layout)));
    budget_guard(device);
    assert_eq!(prefix(w.buffer(INPUT).unwrap(), 20480), real.data);
    w.close().unwrap();
    original.close().unwrap();
    for (weight, before) in weights.into_iter().zip(immutable_weights) {
        assert_eq!(download(weight.native_buffer().unwrap()), before);
        weight.close().unwrap();
    }
    write_file(real.root, "DIAGNOSTICS.jsonl", metrics.as_bytes());
}

/// Exact independent raw expert slices, not a whole-model provenance claim.
fn check_raw_digests(gate: &[u8], up: &[u8], down: &[u8]) {
    for (b, sha) in [
        (gate, "fd6f70d60c177b98b30e194c68323a30a4b6c2cb2599ba85f3ab1a73ae6338aa"),
        (up, "228f1c166face5f392c4f52f33dc5c68194c6c2bc12a451d29f58a690d09ffd4"),
        (down, "c02a439a67cca4fe52c303595e8d5aa38ad4734c11d9e95ffe159ad563ff5b75"),
    ] {
        assert_eq!(digest(b), sha);
    }
}

fn create_output_directory() -> PathBuf {
    let root = PathBuf::from(std::env::var("LELEKA_REAL_GU_OUTPUT_DIR").unwrap());
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(root.parent().unwrap().canonicalize().unwrap(), root.parent().unwrap());
    DirBuilder::new().mode(0o700).create(&root).unwrap();
    root
}

/// Close both contexts, then re-raise a caught panic or check that nothing leaked.
fn close_and_check(context: Context<'_>, foreign: Context<'_>, result: std::thread::Result<()>) {
    let sync = context.synchronize();
    let allocated = context.allocated_bytes();
    let closed = context.close();
    let foreign_allocated = foreign.allocated_bytes();
    let foreign_closed = foreign.close();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    sync.unwrap();
    assert_eq!(allocated, 0);
    closed.unwrap();
    assert_eq!(foreign_allocated, 0);
    foreign_closed.unwrap();
}

#[test]
#[ignore = "root-only actual expert215 T2 native transport diagnostic; no quality gate"]
fn actual_expert215_native_resident_gu_and_same_source_down_diagnostic() {
    assert_eq!(std::env::var("LELEKA_RUN_REAL_NATIVE_D4").as_deref(), Ok("yes"));
    let [data, gate, up, down] = fixture();
    check_raw_digests(&gate, &up, &down);
    let root = create_output_directory();
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    // Foreign context outlives every operand and loan in the test.
    let foreign = device.create_context(4 * 1024 * 1024).unwrap();
    let context = device.create_context(32 * 1024 * 1024).unwrap();
    let real = Real { root: &root, data: &data, raw: [&gate, &up, &down] };
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| diagnose(&real, &device, (&context, &foreign))));
    close_and_check(context, foreign, result);
    write_file(
        &root,
        "COMPLETE.json",
        b"{\"completed\":true,\"rows\":2,\"association_codes\":6400,\"association_scales\":200,\
          \"guards\":8,\"diagnostic_pairs\":10,\"allocated\":0,\"quality_pass\":false,\
          \"model_gate_b_pass\":false}\n",
    );
}

#[path = "mmq_native_resident_gpu/digest_fn.rs"]
mod digest_fn;
#[allow(unused_imports)]
use digest_fn::associate;
#[allow(unused_imports)]
use digest_fn::digest;
#[allow(unused_imports)]
use digest_fn::download;
#[allow(unused_imports)]
use digest_fn::fixture;
#[allow(unused_imports)]
use digest_fn::floats;
#[allow(unused_imports)]
use digest_fn::half_bits;
#[allow(unused_imports)]
use digest_fn::measure;
#[allow(unused_imports)]
use digest_fn::ordered;
#[allow(unused_imports)]
use digest_fn::prefix;
#[allow(unused_imports)]
use digest_fn::read;
#[allow(unused_imports)]
use digest_fn::upload;
#[allow(unused_imports)]
use digest_fn::write_file;
#[path = "mmq_native_resident_gpu/native_hidden_q8_fn.rs"]
mod native_hidden_q8_fn;
#[allow(unused_imports)]
use native_hidden_q8_fn::native_hidden_q8;
