//! Owner-equivalence checks of the resident MMQ tests: the native dual weights (gate/up prepared and grouped,
//! down columns) must produce the same bytes as the raw routed projections; plus the direct and gather checks.

use super::{
    CHUNK, Context, DOWN, DeviceBuffer, DownColumns, Error, GATE, GROUP, INPUT, MmqWeights, MmqWorkspace, Receipt,
    download, file, finite, floats, integer, raw_format, same, upload,
};

pub(super) fn native_owner(c: &Context<'_>, dual: &MmqWeights<'_>, raw: &[u8], data: &[u8]) {
    let spec = dual.native_spec();
    let raw_weight = upload(c, raw);
    let input = upload(c, &data[..spec.columns * 4]);
    let mut old = c.allocate(spec.rows * 4).unwrap();
    let mut new = c.allocate(spec.rows * 4).unwrap();
    // Genuine unchanged native projection runs FIRST, then padded-owner consumer.
    c.project_q8_1(&raw_weight, &input, &mut old, spec).unwrap();
    let reference = download(&old, spec.rows * 4);
    finite(&reference);
    let charge = c.allocated_bytes();
    dual.native_q8_1(&input, &mut new).unwrap();
    same(&download(&new, spec.rows * 4), &reference, "raw vs dual native");
    assert_eq!(c.allocated_bytes(), charge);
    same(&download(&input, spec.columns * 4), &data[..spec.columns * 4], "native input immutable");
    if spec.rows == 640 {
        native_gate_up_owner(c, dual, &raw_weight, &input, [&mut old, &mut new]);
    } else {
        native_down_owner(c, dual, &raw_weight, &input, [&mut old, &mut new]);
    }
    new.release().unwrap();
    old.release().unwrap();
    input.release().unwrap();
    raw_weight.release().unwrap();
}
fn native_gate_up_owner(
    c: &Context<'_>,
    dual: &MmqWeights<'_>,
    raw_weight: &DeviceBuffer<'_>,
    input: &DeviceBuffer<'_>,
    [old, new]: [&mut DeviceBuffer<'_>; 2],
) {
    let prepared = c.prepare_routed_gate_up_q8(input).unwrap();
    c.project_routed_gate_up_prepared(raw_weight, &prepared, old, raw_format(dual.format)).unwrap();
    dual.native_gate_up_prepared(&prepared, new).unwrap();
    same(&download(new, 2560), &download(old, 2560), "dual prepared");
    c.project_routed_gate_up_columns(raw_weight, &[&prepared], old, raw_format(dual.format)).unwrap();
    dual.native_gate_up_columns(&[&prepared], new).unwrap();
    same(&download(new, 2560), &download(old, 2560), "dual grouped GU");
    prepared.close().unwrap();
}
fn native_down_owner(
    c: &Context<'_>,
    dual: &MmqWeights<'_>,
    raw_weight: &DeviceBuffer<'_>,
    input: &DeviceBuffer<'_>,
    [old, new]: [&mut DeviceBuffer<'_>; 2],
) {
    c.project_routed_down_columns(raw_weight, input, old, DownColumns { total: 1, format: raw_format(dual.format) })
        .unwrap();
    dual.native_down_columns(input, 1, new).unwrap();
    same(&download(new, 10240), &download(old, 10240), "dual grouped Down");
}
pub(super) fn direct(
    r: &Receipt,
    w: &mut MmqWorkspace<'_>,
    kind: u32,
    t: u32,
    weights: &MmqWeights<'_>,
) -> (usize, usize) {
    let data = file(r, kind, t, "input.f32");
    let expected_q8 = file(r, kind, t, "reference_q8.bin");
    let expected_output = file(r, kind, t, "reference_streamk.f32");
    let metadata = String::from_utf8(file(r, kind, t, "metadata.json")).unwrap();
    assert_eq!(integer(&metadata, "nsm"), w.experiment.as_ref().unwrap().sms as usize);
    let l = weights.format.layout(t).unwrap();
    assert_eq!(data.len(), l.input);
    assert_eq!(expected_q8.len(), l.packed);
    assert_eq!(expected_output.len(), l.output);
    finite(&data);
    finite(&expected_output);
    let charge = w.context.allocated_bytes();
    // Numeric child calls SAME actual resident producers. No finite-owner constructor.
    w.buffers[INPUT].as_mut().unwrap().copy_from_range(0, &data).unwrap();
    w.quantize(INPUT, CHUNK, l).unwrap();
    let out = if kind == 18 || kind == 22 { GATE } else { DOWN };
    w.project(weights, CHUNK, out, t).unwrap();
    same(&download(w.buffer(CHUNK).unwrap(), l.packed), &expected_q8, "resident original D4");
    same(&download(w.buffer(out).unwrap(), l.output), &expected_output, "resident sameT original adaptive");
    same(&download(w.buffer(INPUT).unwrap(), l.input), &data, "resident original source immutable");
    assert_eq!(w.context.allocated_bytes(), charge);
    (l.output / 4, l.packed)
}
fn gathered_expected(original: &[u8], ids: &[u32]) -> Vec<u8> {
    let mut expected = vec![0; 20 * ids.len() * 144 + 9216];
    for block in 0..20 {
        for (col, row) in ids.iter().enumerate() {
            let src = (block * 64 + *row as usize) * 144;
            let dst = (block * ids.len() + col) * 144;
            expected[dst..dst + 144].copy_from_slice(&original[src..src + 144]);
        }
    }
    expected
}
pub(super) fn gather(r: &Receipt, w: &mut MmqWorkspace<'_>) -> usize {
    let input = floats(&file(r, 18, 64, "input.f32"));
    let original = file(r, 18, 64, "reference_q8.bin");
    let mut source = w.prepare_gate_up_chunk(&input, 64).unwrap();
    same(&download(source.workspace.buffer(CHUNK).unwrap(), original.len()), &original, "gather source original");
    for bad in [vec![], vec![0; 65], vec![64], vec![0, 0], vec![2, 1]] {
        assert!(matches!(source.gather_gate_up(&bad), Err(Error::InvalidProjectionShape)));
        same(
            &download(source.workspace.buffer(CHUNK).unwrap(), original.len()),
            &original,
            "rejected gather source immutable",
        );
    }
    let mut checked = 0;
    for ids in [(0..64).collect::<Vec<u32>>(), vec![0, 7, 32, 63], (0..16).map(|i| i * 4).collect()] {
        let group = source.gather_gate_up(&ids).unwrap();
        let expected = gathered_expected(&original, &ids);
        same(&download(group.workspace.buffer(GROUP).unwrap(), expected.len()), &expected, "entire gathered D4/tail");
        same(
            &download(group.workspace.buffer(CHUNK).unwrap(), original.len()),
            &original,
            "successful gather source immutable",
        );
        checked += expected.len();
        // Lease ends naturally; actual workspace remains unique and borrowed.
    }
    checked
}
