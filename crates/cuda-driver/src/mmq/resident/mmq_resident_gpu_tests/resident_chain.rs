//! The resident MMQ chain test: runs gate/up, SwiGLU and down through the workspace against the original-first
//! nonresident baseline, checks hidden rows, slot output, short and foreign packets, and the witness probes.

use super::{
    Context, DOWN, DeviceBuffer, Error, FiniteMmqOutput, GATE, GROUP, HIDDEN, LivePacketAlias, MmqHidden, MmqProfile,
    MmqRequest, MmqWeights, MmqWorkspace, Receipt, STATUS, UP, compare, download, encoded, file, finite, floats, same,
    upload,
};

/// Original-first nonresident values the resident chain must reproduce.
struct ChainBaseline {
    input_bytes: Vec<u8>,
    gate_values: Box<[f32]>,
    up_values: Box<[f32]>,
    hidden_values: Vec<u8>,
    down_bytes: Vec<u8>,
}
/// Immutable qualified modules + original native SwiGLU baseline FIRST.
fn chain_baseline(
    r: &Receipt,
    c: &Context<'_>,
    (kind, t): (u32, u32),
    (gu, down): (&MmqWeights<'_>, &MmqWeights<'_>),
) -> ChainBaseline {
    let old = c.mmq_experiment().unwrap();
    let request = MmqRequest { profile: MmqProfile::OriginalAdaptive, tokens: t };
    let input_bytes = file(r, kind, t, "input.f32");
    let input = upload(c, &input_bytes);
    let (mut gate, mut up) = (c.allocate(t as usize * 2560).unwrap(), c.allocate(t as usize * 2560).unwrap());
    let (gate_values, q8) = old.project_observed(request, gu, &input, &mut gate).unwrap();
    let (up_values, _) = old.project_observed(request, gu, &input, &mut up).unwrap();
    compare(&gate_values, &file(r, kind, t, "reference_streamk.f32"), "baseline GU original");
    same(&q8, &file(r, kind, t, "reference_q8.bin"), "baseline original Q8");
    let mut hidden = c.allocate(t as usize * 2560).unwrap();
    c.moe_swiglu_columns(&gate, &up, &mut hidden, t as usize).unwrap();
    let hidden_values = download(&hidden, t as usize * 2560);
    finite(&hidden_values);
    let mut output = c.allocate(t as usize * 10240).unwrap();
    let (down_values, _) = old.project_observed(request, down, &hidden, &mut output).unwrap();
    let down_bytes = download(&output, t as usize * 10240);
    finite(&down_bytes);
    compare(&down_values, &down_bytes, "baseline Down actual");
    for buffer in [output, hidden, up, gate, input] {
        buffer.release().unwrap();
    }
    old.close().unwrap();
    ChainBaseline { input_bytes, gate_values, up_values, hidden_values, down_bytes }
}
pub(super) fn chain(
    r: &Receipt,
    w: &mut MmqWorkspace<'_>,
    (kind, t): (u32, u32),
    (gu, down): (&MmqWeights<'_>, &MmqWeights<'_>),
) -> usize {
    let c = w.context;
    let base = chain_baseline(r, c, (kind, t), (gu, down));
    let charge = c.allocated_bytes();
    let mut prepared = w.prepare_gate_up_chunk(&floats(&base.input_bytes), t).unwrap();
    let ids: Vec<_> = (0..t).collect();
    let group = prepared.gather_gate_up(&ids).unwrap();
    let actual_hidden = group.gate_up(gu, gu).unwrap();
    chain_hidden_checks(&actual_hidden, &base, t);
    let actual = actual_hidden.down(down).unwrap();
    let down_bytes = &base.down_bytes;
    same(&download(actual.workspace.buffer(DOWN).unwrap(), down_bytes.len()), down_bytes, "resident actual Down");
    chain_slot_checks(c, &actual, down_bytes, t);
    assert_eq!(c.allocated_bytes(), charge);
    t as usize * (640 * 3 + 2560)
}
fn chain_hidden_checks(actual_hidden: &MmqHidden<'_, '_>, base: &ChainBaseline, t: u32) {
    let n = t as usize * 2560;
    same(&download(actual_hidden.workspace.buffer(GATE).unwrap(), n), &encoded(&base.gate_values), "resident Gate");
    same(&download(actual_hidden.workspace.buffer(UP).unwrap(), n), &encoded(&base.up_values), "resident Up");
    same(
        &download(actual_hidden.workspace.buffer(HIDDEN).unwrap(), n),
        &base.hidden_values,
        "resident original SwiGLU",
    );
}
fn chain_slot_checks(c: &Context<'_>, actual: &FiniteMmqOutput<'_, '_>, down_bytes: &[u8], t: u32) {
    let mut packet = upload(c, &vec![0xa5; 102400]);
    let before = download(&packet, 102400);
    for (column, slot) in [(0, 0), (t / 2, 4), (t - 1, 9)] {
        actual.copy_down_column_to_slot(column, &mut packet, slot).unwrap();
    }
    let mut expected = before.clone();
    for (column, slot) in [(0, 0), (t / 2, 4), (t - 1, 9)] {
        let s = column as usize * 10240;
        let d = slot as usize * 10240;
        expected[d..d + 10240].copy_from_slice(&down_bytes[s..s + 10240]);
    }
    same(&download(&packet, 102400), &expected, "full slotpacket + untouched slots");
    chain_slot_refusals(actual, &mut packet, &expected, t);
    chain_short_packet(c, actual);
    if t == 4 {
        chain_foreign_packet(c, actual, &before);
    }
    // Source-only exclusive lifetime: no second mutable workspace use while actual exists.
    packet.release().unwrap();
}
fn chain_slot_refusals(actual: &FiniteMmqOutput<'_, '_>, packet: &mut DeviceBuffer<'_>, expected: &[u8], t: u32) {
    for (column, slot) in [(t, 0), (u32::MAX, 0), (0, 10), (0, u32::MAX)] {
        assert!(matches!(actual.copy_down_column_to_slot(column, packet, slot), Err(Error::InvalidProjectionShape)));
        same(&download(packet, 102400), expected, "refused slot immutable");
    }
}
fn chain_short_packet(c: &Context<'_>, actual: &FiniteMmqOutput<'_, '_>) {
    let mut short = upload(c, &[0xa5; 4]);
    assert!(matches!(actual.copy_down_column_to_slot(0, &mut short, 0), Err(Error::InvalidProjectionShape)));
    same(&download(&short, 4), &[0xa5; 4], "short packet immutable");
    short.release().unwrap();
}
fn chain_foreign_packet(c: &Context<'_>, actual: &FiniteMmqOutput<'_, '_>, before: &[u8]) {
    let foreign = c.driver.device(0).unwrap().create_context(102400).unwrap();
    let mut destination = upload(&foreign, before);
    assert!(matches!(actual.copy_down_column_to_slot(0, &mut destination, 0), Err(Error::ContextMismatch)));
    same(&download(&destination, 102400), before, "foreign slot destination immutable");
    destination.release().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
}
pub(super) fn witness(w: &mut MmqWorkspace<'_>, reference: &[u8]) -> usize {
    let gate = witness_gate(w);
    let q8 = witness_q8(w, reference);
    witness_zero(w);
    gate + q8
}
fn witness_gate(w: &mut MmqWorkspace<'_>) -> usize {
    let mut checked = 0;
    let mut base = vec![0u8; 163840];
    for (i, b) in base.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *b = [0.0_f32, -0.0, f32::from_bits(1), -1.0][i % 4].to_le_bytes();
    }
    for bad in [None, Some(f32::NAN), Some(f32::INFINITY), Some(f32::NEG_INFINITY)] {
        let mut data = base.clone();
        if let Some(v) = bad {
            let n = data.len();
            data[n - 4..].copy_from_slice(&v.to_le_bytes());
        }
        w.buffers[GATE].as_mut().unwrap().copy_from(&data).unwrap();
        let result = w.finite(GATE, data.len() / 4, false);
        if bad.is_none() {
            result.unwrap();
        } else {
            assert!(matches!(result, Err(Error::NonFiniteMmqOutput("Gate"))));
        }
        assert_eq!(download(w.buffer(STATUS).unwrap(), 4), u32::from(bad.is_some()).to_le_bytes());
        assert!(!w.context.is_poisoned());
        checked += 1;
    }
    checked
}
fn witness_check_q8(w: &mut MmqWorkspace<'_>, amount: usize, data: &[u8], expected: u32) {
    w.buffers[GROUP].as_mut().unwrap().copy_from_range(0, data).unwrap();
    let r = w.finite(GROUP, amount, true);
    match expected {
        0 => r.unwrap(),
        1 | 3 => assert!(matches!(r, Err(Error::InvalidQ8Activation))),
        2 => assert!(matches!(r, Err(Error::InvalidDriverValue("MMQ dirty Q8 tail")))),
        _ => unreachable!(),
    }
    assert_eq!(download(w.buffer(STATUS).unwrap(), 4), expected.to_le_bytes());
    assert!(!w.context.is_poisoned());
}
fn witness_q8(w: &mut MmqWorkspace<'_>, reference: &[u8]) -> usize {
    let mut checked = 0;
    let amount = (reference.len() - 9216) / 144;
    witness_check_q8(w, amount, reference, 0);
    checked += 1;
    for scale in 0..4 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut data = reference.to_vec();
            let at = (amount - 1) * 144 + scale * 4;
            data[at..at + 4].copy_from_slice(&bad.to_le_bytes());
            witness_check_q8(w, amount, &data, 1);
            checked += 1;
        }
    }
    for at in [reference.len() - 9216, reference.len() - 1] {
        let mut data = reference.to_vec();
        data[at] = 1;
        witness_check_q8(w, amount, &data, 2);
        checked += 1;
    }
    let mut data = reference.to_vec();
    data[(amount - 1) * 144 + 16..(amount - 1) * 144 + 20].copy_from_slice(&f32::NAN.to_le_bytes());
    witness_check_q8(w, amount, &data, 0);
    checked += 1;
    data[(amount - 1) * 144..(amount - 1) * 144 + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    *data.last_mut().unwrap() = 1;
    witness_check_q8(w, amount, &data, 3);
    checked + 1
}
fn witness_zero(w: &mut MmqWorkspace<'_>) {
    w.buffers[GATE].as_mut().unwrap().copy_from(&vec![0xa5; 163840]).unwrap();
    w.zero(GATE, 16).unwrap();
    let zeros = download(w.buffer(GATE).unwrap(), 163840);
    assert_eq!(&zeros[..16], &[0; 16]);
    assert!(zeros[16..].iter().all(|v| *v == 0xa5));
}
impl<'borrow, 'ctx> LivePacketAlias<'borrow, 'ctx> {
    pub(super) fn new(buffer: &'borrow mut DeviceBuffer<'ctx>, handle: Option<crate::ffi::BufferHandle>) -> Self {
        let original = std::mem::replace(&mut buffer.handle, handle);
        Self { buffer, original }
    }
    pub(super) fn buffer(&mut self) -> &mut DeviceBuffer<'ctx> {
        self.buffer
    }
}
