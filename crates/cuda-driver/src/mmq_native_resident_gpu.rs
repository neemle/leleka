//! Actual public fixed-ID input and independently extracted expert215; diagnostic, not GateB.
use super::*;
use std::collections::BTreeMap;
use std::fs::{DirBuilder, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
fn digest(b: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for v in crate::qwen_ffi::sha256(b) {
        write!(&mut s, "{v:02x}").unwrap();
    }
    s
}
fn read(path: &Path, max: usize) -> Vec<u8> {
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .unwrap();
    let before = f.metadata().unwrap();
    assert!(before.is_file() && before.len() <= max as u64);
    let mut b = Vec::new();
    std::io::Read::by_ref(&mut f)
        .take(max as u64 + 1)
        .read_to_end(&mut b)
        .unwrap();
    let after = f.metadata().unwrap();
    assert_eq!(
        (
            before.dev(),
            before.ino(),
            before.len(),
            before.mtime(),
            before.mtime_nsec(),
            before.ctime(),
            before.ctime_nsec()
        ),
        (
            after.dev(),
            after.ino(),
            after.len(),
            after.mtime(),
            after.mtime_nsec(),
            after.ctime(),
            after.ctime_nsec()
        )
    );
    assert_eq!(b.len() as u64, before.len());
    b
}
fn fixture() -> [Vec<u8>; 4] {
    let root = PathBuf::from(std::env::var("LELEKA_REAL_GU_DIR").unwrap());
    assert!(root.is_absolute());
    assert_eq!(root.canonicalize().unwrap(), root);
    let manifest = read(&root.join("ROOT-GU-DOWN.tsv"), 8192);
    assert_eq!(
        digest(&manifest),
        std::env::var("LELEKA_REAL_GU_MANIFEST_SHA").unwrap()
    );
    assert_eq!(
        digest(&manifest),
        "6f3b0df514a1228340377fb3566d135ce3e7a8a4055d602db13d7250e98b89b5"
    );
    let text = std::str::from_utf8(&manifest).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some("schema\tstra169-real-gu-v1"));
    let mut pins = BTreeMap::new();
    for line in lines {
        let p: Vec<_> = line.split('\t').collect();
        assert_eq!(p.len(), 4);
        assert_eq!(p[0], "file");
        assert!(matches!(
            p[1],
            "EXTRACTION.json" | "input.f32" | "gate.raw" | "up.raw" | "down.raw"
        ));
        assert!(
            pins.insert(p[1], (p[2].parse::<usize>().unwrap(), p[3]))
                .is_none()
        );
    }
    assert_eq!(pins.len(), 5);
    let mut values = BTreeMap::new();
    for (name, (size, sha)) in pins {
        let limit = match name {
            "EXTRACTION.json" => 65536,
            "input.f32" => 20480,
            "down.raw" => 921600,
            _ => 627200,
        };
        if name != "EXTRACTION.json" {
            assert_eq!(size, limit);
        } else {
            assert!((1..=limit).contains(&size));
        }
        assert_eq!(sha.len(), 64);
        let b = read(&root.join(name), limit);
        assert_eq!(b.len(), size);
        assert_eq!(digest(&b), sha);
        values.insert(name, b);
    }
    let input = values.remove("input.f32").unwrap();
    assert_eq!(
        digest(&input),
        "db757265bb72da9435ef26bf0158b77ec661ad95e635fcb94d0025d378c0d267"
    );
    assert_eq!(
        digest(&input[..10240]),
        "76a3b4c4db8e86b89c4966a4db6068fc46cac2648c6356811ac167e13e8fc8ea"
    );
    assert_eq!(
        digest(&input[10240..]),
        "bdca56ede51d8ff62b3af41ad9bf04ffed09707b4c7e4037f39e7363c18a708c"
    );
    assert!(finite_f32(&input));
    // ROOT pins EXTRACTION.json only after actual GGUF topology/offset and matrix-byte checks.
    [
        input,
        values.remove("gate.raw").unwrap(),
        values.remove("up.raw").unwrap(),
        values.remove("down.raw").unwrap(),
    ]
}
fn upload<'c>(c: &'c Context<'c>, b: &[u8]) -> DeviceBuffer<'c> {
    let mut d = c.allocate(b.len()).unwrap();
    d.copy_from(b).unwrap();
    d
}
fn download(b: &DeviceBuffer<'_>) -> Vec<u8> {
    let mut out = vec![0; b.bytes];
    b.copy_to(&mut out).unwrap();
    out
}
fn half_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let e = u32::from(h >> 10 & 31);
    let mut m = u32::from(h & 1023);
    if e == 0 {
        if m == 0 {
            return sign;
        }
        let mut exp = 113;
        while m & 1024 == 0 {
            m <<= 1;
            exp -= 1;
        }
        return sign | exp << 23 | (m & 1023) << 13;
    }
    assert_ne!(e, 31);
    sign | (e + 112) << 23 | m << 13
}
// Independent literal mapping: native rows are contiguous; D4 is block-major, row-minor.
fn associate(native: &[u8], d4: &[u8], columns: usize) {
    let native_blocks = columns / 32;
    let padded_blocks = columns.div_ceil(512) * 4;
    assert_eq!(native.len(), 2 * native_blocks * 36);
    let payload = 2 * padded_blocks * 144;
    assert_eq!(d4.len(), payload + 9216);
    for row in 0..2 {
        for block in 0..padded_blocks {
            let out = &d4[(block * 2 + row) * 144..(block * 2 + row + 1) * 144];
            for sub in 0..4 {
                let nb = block * 4 + sub;
                if nb < native_blocks {
                    let n = &native
                        [(row * native_blocks + nb) * 36..(row * native_blocks + nb + 1) * 36];
                    let scale = half_bits(u16::from_le_bytes([n[0], n[1]]));
                    assert_ne!(u16::from_le_bytes([n[2], n[3]]) & 0x7c00, 0x7c00);
                    assert_eq!(&out[sub * 4..sub * 4 + 4], &scale.to_le_bytes());
                    assert_eq!(&out[16 + sub * 32..16 + (sub + 1) * 32], &n[4..]);
                } else {
                    assert!(out[sub * 4..sub * 4 + 4].iter().all(|v| *v == 0));
                    assert!(
                        out[16 + sub * 32..16 + (sub + 1) * 32]
                            .iter()
                            .all(|v| *v == 0)
                    );
                }
            }
        }
    }
    assert!(d4[payload..].iter().all(|v| *v == 0));
}
fn write_file(root: &Path, name: &str, b: &[u8]) {
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(root.join(name))
        .unwrap();
    f.write_all(b).unwrap();
}
fn ordered(v: f32) -> u32 {
    let b = v.to_bits();
    if b >> 31 != 0 { !b } else { b | 0x80000000 }
}
fn measure(row: usize, role: &str, arm: &str, a: &[u8], b: &[u8]) -> String {
    assert_eq!(a.len(), b.len());
    assert!(finite_f32(a) && finite_f32(b));
    let mut diff = 0;
    let mut first = None;
    let mut abs = 0.0f64;
    let mut ulp = 0u32;
    for (i, (x, y)) in a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .enumerate()
    {
        let x = f32::from_le_bytes(*x);
        let y = f32::from_le_bytes(*y);
        if x.to_bits() != y.to_bits() {
            diff += 1;
            first.get_or_insert(i);
        }
        abs = abs.max((f64::from(x) - f64::from(y)).abs());
        ulp = ulp.max(ordered(x).abs_diff(ordered(y)));
    }
    format!(
        "{{\"row\":{row},\"role\":\"{role}\",\"arm\":\"{arm}\",\"words\":{},\"different\":{diff},\"first\":{},\"max_abs\":{abs},\"max_ulp\":{ulp},\"quality_pass\":false}}\n",
        a.len() / 4,
        first.map_or("null".to_owned(), |v| v.to_string())
    )
}
fn prefix(b: &DeviceBuffer<'_>, amount: usize) -> Vec<u8> {
    download(b)[..amount].to_vec()
}
fn floats(b: &[u8]) -> Vec<f32> {
    assert!(finite_f32(b));
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect()
}
// The original CommonQuantize kernel, independently invoked on a real native hidden row.
fn native_hidden_q8(context: &Context<'_>, input: &DeviceBuffer<'_>) -> Vec<u8> {
    let q = context.allocate(720).unwrap();
    let mut status = context.allocate(4).unwrap();
    status.copy_from(&[0; 4]).unwrap();
    let guard = context.enter().unwrap();
    let k = context
        .fixed_kernel(FixedOperation::CommonQuantize)
        .unwrap();
    guard.finish().unwrap();
    let mut args = ffi::Q8QuantizeArguments::new(
        input.handle.unwrap(),
        q.handle.unwrap(),
        status.handle.unwrap(),
        640,
    );
    let guard = context.enter().unwrap();
    let launch = context
        .driver
        .api
        .launch_q8_quantize(k.function, 3, &mut args);
    context.complete_launch(launch, args, guard).unwrap();
    assert_eq!(download(&status), [0; 4]);
    let result = download(&q);
    status.release().unwrap();
    q.release().unwrap();
    result
}
// Restoration happens on panic too; never let two actual allocations drop the same handle.
struct Alias<'a, 'c> {
    workspace: &'a mut MmqWorkspace<'c>,
    saved: Option<ffi::BufferHandle>,
}
impl Drop for Alias<'_, '_> {
    fn drop(&mut self) {
        self.workspace.buffers[CHUNK].as_mut().unwrap().handle = self.saved;
    }
}
#[test]
#[ignore = "root-only actual expert215 T2 native transport diagnostic; no quality gate"]
fn actual_expert215_native_resident_gu_and_same_source_down_diagnostic() {
    assert_eq!(
        std::env::var("LELEKA_RUN_REAL_NATIVE_D4").as_deref(),
        Ok("yes")
    );
    let [data, gate, up, down] = fixture();
    // Exact independent raw expert slices, not a whole-model provenance claim.
    for (b, sha) in [
        (
            &gate,
            "fd6f70d60c177b98b30e194c68323a30a4b6c2cb2599ba85f3ab1a73ae6338aa",
        ),
        (
            &up,
            "228f1c166face5f392c4f52f33dc5c68194c6c2bc12a451d29f58a690d09ffd4",
        ),
        (
            &down,
            "c02a439a67cca4fe52c303595e8d5aa38ad4734c11d9e95ffe159ad563ff5b75",
        ),
    ] {
        assert_eq!(digest(b), sha);
    }
    let root = PathBuf::from(std::env::var("LELEKA_REAL_GU_OUTPUT_DIR").unwrap());
    assert!(root.is_absolute() && !root.exists());
    assert_eq!(
        root.parent().unwrap().canonicalize().unwrap(),
        root.parent().unwrap()
    );
    DirBuilder::new().mode(0o700).create(&root).unwrap();
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    // Foreign context outlives every operand and loan in the test.
    let foreign = device.create_context(4 * 1024 * 1024).unwrap();
    let context = device.create_context(32 * 1024 * 1024).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let weights = [
            context.mmq_weights(MmqFormat::Iq3XxsGateUp, &gate).unwrap(),
            context.mmq_weights(MmqFormat::Iq3XxsGateUp, &up).unwrap(),
            context.mmq_weights(MmqFormat::Iq4NlDown, &down).unwrap(),
        ];
        let immutable_weights: Vec<_> = weights
            .iter()
            .map(|w| download(w.native_buffer().unwrap()))
            .collect();
        for (actual, raw) in immutable_weights.iter().zip([&gate, &up, &down]) {
            assert_eq!(&actual[..raw.len()], raw);
            assert!(actual[raw.len()..].iter().all(|v| *v == 0));
        }
        let mut native = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut native_gu_q8 = Vec::new();
        let mut native_down_q8 = Vec::new();
        // Native FIRST: both genuine scalar GU, original SwiGLU, scalar Down, full finite reads.
        for row in 0..2 {
            let input = upload(&context, &data[row * 10240..(row + 1) * 10240]);
            let prepared = context.prepare_routed_gate_up_q8(&input).unwrap();
            native_gu_q8.extend(download(prepared.scratch.as_ref().unwrap()));
            let mut outputs = [
                context.allocate(2560).unwrap(),
                context.allocate(2560).unwrap(),
            ];
            for i in 0..2 {
                weights[i]
                    .native_gate_up_prepared(&prepared, &mut outputs[i])
                    .unwrap();
                let b = download(&outputs[i]);
                assert!(finite_f32(&b));
                native[i].extend(b);
            }
            let mut hidden = context.allocate(2560).unwrap();
            context
                .moe_swiglu_f32(&outputs[0], &outputs[1], &mut hidden)
                .unwrap();
            let b = download(&hidden);
            assert!(finite_f32(&b));
            native[2].extend(b);
            native_down_q8.extend(native_hidden_q8(&context, &hidden));
            let mut output = context.allocate(10240).unwrap();
            weights[2].native_q8_1(&hidden, &mut output).unwrap();
            let b = download(&output);
            assert!(finite_f32(&b));
            native[3].extend(b);
            assert_eq!(download(&input), data[row * 10240..(row + 1) * 10240]);
            for b in outputs.into_iter().chain([hidden, output]) {
                b.release().unwrap();
            }
            prepared.close().unwrap();
            input.release().unwrap();
        }
        let mut w = context.native_mmq_workspace().unwrap();
        let mut original = context.mmq_workspace().unwrap();
        assert_eq!(w.allocated_bytes() - original.allocated_bytes(), 184320);
        let gu_layout = MmqFormat::Iq3XxsGateUp.layout(2).unwrap();
        let down_layout = MmqFormat::Iq4NlDown.layout(2).unwrap();
        assert_eq!((gu_layout.payload, gu_layout.packed), (5760, 14976));
        assert_eq!((down_layout.payload, down_layout.packed), (2304, 11520));
        let source = floats(&data);
        {
            let mut chunk = w.prepare_gate_up_chunk(&source, 2).unwrap();
            let packed = prefix(chunk.workspace.buffer(CHUNK).unwrap(), 14976);
            let q = prefix(
                chunk
                    .workspace
                    .native_activation
                    .as_ref()
                    .unwrap()
                    .buffer()
                    .unwrap(),
                5760,
            );
            assert_eq!(q, native_gu_q8);
            associate(&q, &packed, 2560);
            write_file(&root, "gu.native_q8.bin", &q);
            write_file(&root, "gu.native_d4.bin", &packed);
            let group = chunk.gather_gate_up(&[0, 1]).unwrap();
            assert_eq!(
                prefix(group.workspace.buffer(GROUP).unwrap(), 14976),
                packed
            );
            let hidden = group.gate_up(&weights[0], &weights[1]).unwrap();
            for (slot, name) in [(GATE, "gate"), (UP, "up"), (HIDDEN, "hidden")] {
                let b = prefix(hidden.workspace.buffer(slot).unwrap(), 5120);
                assert!(finite_f32(&b));
                write_file(&root, &format!("{name}.native_compatible.f32"), &b);
            }
            let output = hidden.down(&weights[2]).unwrap();
            let b = prefix(output.workspace.buffer(DOWN).unwrap(), 20480);
            assert!(finite_f32(&b));
            write_file(&root, "down_chain.native_compatible.f32", &b);
        }
        {
            let mut chunk = original.prepare_gate_up_chunk(&source, 2).unwrap();
            let oldq = prefix(chunk.workspace.buffer(CHUNK).unwrap(), 14976);
            assert!(oldq[5760..].iter().all(|v| *v == 0));
            write_file(&root, "gu.original_d4.bin", &oldq);
            let hidden = chunk
                .gather_gate_up(&[0, 1])
                .unwrap()
                .gate_up(&weights[0], &weights[1])
                .unwrap();
            for (slot, name) in [(GATE, "gate"), (UP, "up"), (HIDDEN, "hidden")] {
                let b = prefix(hidden.workspace.buffer(slot).unwrap(), 5120);
                assert!(finite_f32(&b));
                write_file(&root, &format!("{name}.original_d4.f32"), &b);
            }
            let output = hidden.down(&weights[2]).unwrap();
            let b = prefix(output.workspace.buffer(DOWN).unwrap(), 20480);
            assert!(finite_f32(&b));
            write_file(&root, "down_chain.original_d4.f32", &b);
        }
        // Same native-hidden isolation uses only an actual raw scratch upload + private numeric helpers.
        // No MmqHidden product is forged from host data.
        for (workspace, arm) in [
            (&mut w, "native_compatible"),
            (&mut original, "original_d4"),
        ] {
            workspace.buffers[HIDDEN]
                .as_mut()
                .unwrap()
                .copy_from_range(0, &native[2])
                .unwrap();
            workspace.quantize(HIDDEN, DOWN_Q8, down_layout).unwrap();
            let packed = prefix(workspace.buffer(DOWN_Q8).unwrap(), 11520);
            assert!(packed[2304..].iter().all(|v| *v == 0));
            if arm == "native_compatible" {
                let q = prefix(
                    workspace
                        .native_activation
                        .as_ref()
                        .unwrap()
                        .buffer()
                        .unwrap(),
                    1440,
                );
                assert_eq!(q, native_down_q8);
                associate(&q, &packed, 640);
                write_file(&root, "down.native_q8.bin", &q);
            }
            write_file(&root, &format!("down.{arm}.d4.bin"), &packed);
            workspace.project(&weights[2], DOWN_Q8, DOWN, 2).unwrap();
            let b = prefix(workspace.buffer(DOWN).unwrap(), 20480);
            assert!(finite_f32(&b));
            write_file(&root, &format!("down_same_source.{arm}.f32"), &b);
        }
        let mut metrics = String::new();
        for (i, role) in ["gate", "up", "hidden", "down_chain"]
            .into_iter()
            .enumerate()
        {
            write_file(&root, &format!("{role}.native.f32"), &native[i]);
            for arm in ["native_compatible", "original_d4"] {
                let b = read(&root.join(format!("{role}.{arm}.f32")), native[i].len());
                metrics.push_str(&measure(2, role, arm, &native[i], &b));
            }
        }
        for arm in ["native_compatible", "original_d4"] {
            let b = read(&root.join(format!("down_same_source.{arm}.f32")), 20480);
            metrics.push_str(&measure(2, "down_same_source", arm, &native[3], &b));
        }
        // Closed new-policy guards, all before any output publication.
        assert!(matches!(
            w.prepare_gate_up_chunk(&source, 0),
            Err(Error::InvalidProjectionShape)
        ));
        assert!(matches!(
            w.prepare_gate_up_chunk(&source, 65),
            Err(Error::InvalidProjectionShape)
        ));
        assert!(matches!(
            w.prepare_gate_up_chunk(&source[..source.len() - 1], 2),
            Err(Error::InvalidQ8Activation)
        ));
        let foreign_weights = foreign.mmq_weights(MmqFormat::Iq3XxsGateUp, &gate).unwrap();
        assert_eq!(
            w.project(&foreign_weights, CHUNK, GATE, 2),
            Err(Error::ContextMismatch)
        );
        foreign_weights.close().unwrap();
        let saved = w.buffers[CHUNK].as_ref().unwrap().handle;
        w.buffers[CHUNK].as_mut().unwrap().handle = w.buffers[INPUT].as_ref().unwrap().handle;
        {
            let alias = Alias {
                workspace: &mut w,
                saved,
            };
            assert_eq!(
                alias.workspace.quantize(INPUT, CHUNK, gu_layout),
                Err(Error::OutputAliasesInput)
            );
        }
        // Actual late device NaN: native status admission refuses, context stays unpoisoned.
        for (slot, packed, layout, valid) in [
            (INPUT, CHUNK, gu_layout, &data),
            (HIDDEN, DOWN_Q8, down_layout, &native[2]),
        ] {
            let mut bad = valid.to_vec();
            let n = bad.len();
            bad[n - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
            w.buffers[slot]
                .as_mut()
                .unwrap()
                .copy_from_range(0, &bad)
                .unwrap();
            assert_eq!(
                w.quantize(slot, packed, layout),
                Err(Error::InvalidQ8Activation)
            );
            assert!(!context.is_poisoned());
            w.buffers[slot]
                .as_mut()
                .unwrap()
                .copy_from_range(0, valid)
                .unwrap();
            w.quantize(slot, packed, layout).unwrap();
        }
        let small = device.create_context(184319).unwrap();
        assert!(matches!(
            small.native_mmq_workspace(),
            Err(Error::BudgetExceeded)
        ));
        assert_eq!(small.allocated_bytes(), 0);
        small.close().unwrap();
        assert_eq!(prefix(w.buffer(INPUT).unwrap(), 20480), data);
        w.close().unwrap();
        original.close().unwrap();
        for (weight, before) in weights.into_iter().zip(immutable_weights) {
            assert_eq!(download(weight.native_buffer().unwrap()), before);
            weight.close().unwrap();
        }
        write_file(&root, "DIAGNOSTICS.jsonl", metrics.as_bytes());
    }));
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
    write_file(&root,"COMPLETE.json",b"{\"completed\":true,\"rows\":2,\"association_codes\":6400,\"association_scales\":200,\"guards\":8,\"diagnostic_pairs\":10,\"allocated\":0,\"quality_pass\":false,\"model_gate_b_pass\":false}\n");
}
