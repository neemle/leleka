//! Phases of the queued finite chain / bulk Down packet proof, split out of the test entry by STRA-338.

use super::{
    CHUNK, Context, DOWN, DOWN_Q8, DeviceBuffer, Error, FiniteMmqOutput, GATE, GROUP, HIDDEN, INPUT, LivePacketAlias,
    MmqHidden, MmqProfile, MmqRequest, MmqWeights, MmqWorkspace, Receipt, UP, compare, download, encoded, file, finite,
    floats, integer, same, upload,
};

const QT: u32 = 4;
const GU_BYTES: usize = 4 * 2560;
const DOWN_BYTES: usize = 4 * 10240;
const PACKET_BYTES: usize = 102400;

/// Original-first nonresident baseline the queued transport must reproduce bit for bit.
pub(super) struct Baseline {
    gate_values: Box<[f32]>,
    up_values: Box<[f32]>,
    q8: Box<[u8]>,
    hidden_bytes: Vec<u8>,
    down_q8: Box<[u8]>,
    down_bytes: Vec<u8>,
}
/// Four real device packets (three full, one short) with the bytes each must hold after every step.
pub(super) struct Packets<'c> {
    c: &'c Context<'c>,
    foreign: &'c Context<'c>,
    a: DeviceBuffer<'c>,
    b: DeviceBuffer<'c>,
    d: DeviceBuffer<'c>,
    short: DeviceBuffer<'c>,
    charge: usize,
    before: [Vec<u8>; 3],
    expected: [Vec<u8>; 3],
}

pub(super) fn check_sms(w: &MmqWorkspace<'_>, receipt: &Receipt) {
    let sms = w.experiment.as_ref().unwrap().sms;
    assert!((1..=256).contains(&sms));
    let metadata = String::from_utf8(file(receipt, 18, QT, "metadata.json")).unwrap();
    assert_eq!(integer(&metadata, "nsm"), sms as usize);
}
pub(super) fn owner_bytes(owner: &MmqWeights<'_>) -> Vec<u8> {
    download(owner.native_buffer().unwrap(), owner.allocated_bytes())
}
/// Actual qualified nonresident baseline FIRST, with real original refs.
pub(super) fn queued_baseline<'c>(
    receipt: &Receipt,
    c: &'c Context<'c>,
    (gu, down): (&MmqWeights<'_>, &MmqWeights<'_>),
    data: &[u8],
) -> Baseline {
    let old = c.mmq_experiment().unwrap();
    let request = MmqRequest { profile: MmqProfile::OriginalAdaptive, tokens: QT };
    let input = upload(c, data);
    let mut gate = c.allocate(GU_BYTES).unwrap();
    let mut up = c.allocate(GU_BYTES).unwrap();
    let (gate_values, q8) = old.project_observed(request, gu, &input, &mut gate).unwrap();
    let (up_values, _) = old.project_observed(request, gu, &input, &mut up).unwrap();
    compare(&gate_values, &file(receipt, 18, QT, "reference_streamk.f32"), "original GU");
    same(&q8, &file(receipt, 18, QT, "reference_q8.bin"), "original D4");
    let mut hidden = c.allocate(GU_BYTES).unwrap();
    c.moe_swiglu_columns(&gate, &up, &mut hidden, QT as usize).unwrap();
    let hidden_bytes = download(&hidden, GU_BYTES);
    finite(&hidden_bytes);
    let mut old_output = c.allocate(DOWN_BYTES).unwrap();
    let (down_values, down_q8) = old.project_observed(request, down, &hidden, &mut old_output).unwrap();
    let down_bytes = download(&old_output, DOWN_BYTES);
    compare(&down_values, &down_bytes, "qualified actual Down");
    same(&download(&input, data.len()), data, "baseline source immutable");
    for buffer in [old_output, hidden, up, gate, input] {
        buffer.release().unwrap();
    }
    old.close().unwrap();
    Baseline { gate_values, up_values, q8, hidden_bytes, down_q8, down_bytes }
}
impl<'c> Packets<'c> {
    pub(super) fn new(c: &'c Context<'c>, foreign: &'c Context<'c>) -> Self {
        let a = upload(c, &vec![0xa5; PACKET_BYTES]);
        let b = upload(c, &vec![0x5a; PACKET_BYTES]);
        let d = upload(c, &vec![0x3c; PACKET_BYTES]);
        let short = upload(c, &[0x7e; 4]);
        let charge = c.allocated_bytes();
        let before = [download(&a, PACKET_BYTES), download(&b, PACKET_BYTES), download(&d, PACKET_BYTES)];
        let expected = before.clone();
        Self { c, foreign, a, b, d, short, charge, before, expected }
    }
    fn assert_expected(&self, label: &str) {
        for (packet, expected) in [&self.a, &self.b, &self.d].iter().zip(&self.expected) {
            same(&download(packet, PACKET_BYTES), expected, label);
        }
    }
    /// Record the `(column, packet, slot)` copies in the bytes every packet must now hold.
    fn record(&mut self, down_bytes: &[u8], copies: &[(usize, usize, usize)]) {
        for &(column, packet, slot) in copies {
            self.expected[packet][slot * 10240..(slot + 1) * 10240]
                .copy_from_slice(&down_bytes[column * 10240..(column + 1) * 10240]);
        }
    }
    /// All full packets, including untouched slots, compared after each bulk copy.
    fn bulk_copies(&mut self, actual: &FiniteMmqOutput<'_, '_>, down_bytes: &[u8]) {
        actual.copy_down_columns_to_slots(&mut [(0, &mut self.a, 1), (3, &mut self.b, 8)]).unwrap();
        self.record(down_bytes, &[(0, 0, 1), (3, 1, 8)]);
        self.assert_expected("two-packet copy+sentinels");
        actual
            .copy_down_columns_to_slots(&mut [(0, &mut self.a, 9), (1, &mut self.b, 0), (2, &mut self.d, 4)])
            .unwrap();
        self.record(down_bytes, &[(0, 0, 9), (1, 1, 0), (2, 2, 4)]);
        self.assert_expected("three-packet copy+sentinels");
        assert_eq!(self.c.allocated_bytes(), self.charge);
    }
    /// Late-invalid entries must refuse before the earlier valid entry is copied.
    fn refusals(&mut self, actual: &FiniteMmqOutput<'_, '_>) {
        for (columns, slots) in [
            ([0, 0], [2, 2]),
            ([1, 0], [2, 2]),
            ([0, QT], [2, 2]),
            ([0, u32::MAX], [2, 2]),
            ([0, 1], [2, 10]),
            ([0, 1], [2, u32::MAX]),
        ] {
            let refused = actual.copy_down_columns_to_slots(&mut [
                (columns[0], &mut self.a, slots[0]),
                (columns[1], &mut self.b, slots[1]),
            ]);
            assert!(matches!(refused, Err(Error::InvalidProjectionShape)));
            self.assert_expected("all-before-copy refusal");
            assert_eq!(self.c.allocated_bytes(), self.charge);
        }
        assert!(matches!(actual.copy_down_columns_to_slots(&mut []), Err(Error::InvalidProjectionShape)));
        assert!(matches!(
            actual.copy_down_columns_to_slots(&mut [(0, &mut self.a, 2), (1, &mut self.short, 1)]),
            Err(Error::InvalidProjectionShape)
        ));
        same(&download(&self.short, 4), &[0x7e; 4], "short target unchanged");
    }
    fn alias_and_foreign(&mut self, actual: &FiniteMmqOutput<'_, '_>) {
        // RAII restoration runs on both the ordinary refusal and unwind path.
        let handle = self.a.handle;
        let mut alias = LivePacketAlias::new(&mut self.b, handle);
        let alias_result = actual.copy_down_columns_to_slots(&mut [(0, &mut self.a, 2), (1, alias.buffer(), 2)]);
        drop(alias);
        assert!(matches!(alias_result, Err(Error::OutputAliasesInput)));
        self.assert_expected("alias refusal and restored real owner");
        let mut foreign_packet = upload(self.foreign, &self.before[0]);
        assert!(matches!(
            actual.copy_down_columns_to_slots(&mut [(0, &mut self.a, 2), (1, &mut foreign_packet, 2)]),
            Err(Error::ContextMismatch)
        ));
        same(&download(&foreign_packet, PACKET_BYTES), &self.before[0], "foreign destination unchanged");
        foreign_packet.release().unwrap();
        assert_eq!(self.foreign.allocated_bytes(), 0);
        self.assert_expected("foreign/short refusal no partial write");
    }
    fn late_nan_status(&self, actual: &mut FiniteMmqOutput<'_, '_>, down_bytes: &[u8]) {
        same(&download(actual.workspace.buffer(DOWN).unwrap(), DOWN_BYTES), down_bytes, "copy source immutable");
        assert!(!self.c.is_poisoned());
        assert_eq!(self.c.allocated_bytes(), self.charge);
        // Test-only actual status observation, not a forged finite producer: last
        // output word NaN must be visible after the queued compact witness completes.
        actual.workspace.buffers[DOWN]
            .as_mut()
            .unwrap()
            .copy_from_range(DOWN_BYTES - 4, &f32::NAN.to_le_bytes())
            .unwrap();
        assert!(matches!(actual.workspace.finite(DOWN, DOWN_BYTES / 4, false), Err(Error::NonFiniteMmqOutput("Down"))));
        actual.workspace.buffers[DOWN].as_mut().unwrap().copy_from_range(0, down_bytes).unwrap();
        actual.workspace.finite(DOWN, DOWN_BYTES / 4, false).unwrap();
        assert!(!self.c.is_poisoned());
        assert_eq!(self.c.allocated_bytes(), self.charge);
    }
    fn release(self) {
        self.short.release().unwrap();
        self.d.release().unwrap();
        self.b.release().unwrap();
        self.a.release().unwrap();
    }
}
pub(super) fn queued_chain(
    w: &mut MmqWorkspace<'_>,
    base: &Baseline,
    data: &[u8],
    (gu, down): (&MmqWeights<'_>, &MmqWeights<'_>),
    packets: Packets<'_>,
) {
    let mut prepared = w.prepare_gate_up_chunk(&floats(data), QT).unwrap();
    same(&download(prepared.workspace.buffer(INPUT).unwrap(), data.len()), data, "queued source immutable");
    same(&download(prepared.workspace.buffer(CHUNK).unwrap(), base.q8.len()), &base.q8, "queued chunk Q8");
    let group = prepared.gather_gate_up(&[0, 1, 2, 3]).unwrap();
    same(&download(group.workspace.buffer(GROUP).unwrap(), base.q8.len()), &base.q8, "queued identity group Q8+tail");
    queued_hidden(group.gate_up(gu, gu).unwrap(), base, down, packets);
}
fn queued_hidden(actual_hidden: MmqHidden<'_, '_>, base: &Baseline, down: &MmqWeights<'_>, packets: Packets<'_>) {
    same(
        &download(actual_hidden.workspace.buffer(GATE).unwrap(), GU_BYTES),
        &encoded(&base.gate_values),
        "queued finite Gate",
    );
    same(
        &download(actual_hidden.workspace.buffer(UP).unwrap(), GU_BYTES),
        &encoded(&base.up_values),
        "queued finite Up",
    );
    same(
        &download(actual_hidden.workspace.buffer(HIDDEN).unwrap(), GU_BYTES),
        &base.hidden_bytes,
        "queued finite hidden",
    );
    let actual = actual_hidden.down(down).unwrap();
    queued_down(actual, base, packets);
}
fn queued_down(mut actual: FiniteMmqOutput<'_, '_>, base: &Baseline, mut packets: Packets<'_>) {
    let q8 = &base.down_q8;
    same(&download(actual.workspace.buffer(DOWN_Q8).unwrap(), q8.len()), q8, "queued Down Q8");
    same(&download(actual.workspace.buffer(DOWN).unwrap(), DOWN_BYTES), &base.down_bytes, "queued finite Down");
    assert_eq!(packets.c.allocated_bytes(), packets.charge);
    packets.bulk_copies(&actual, &base.down_bytes);
    packets.refusals(&actual);
    packets.alias_and_foreign(&actual);
    packets.late_nan_status(&mut actual, &base.down_bytes);
    packets.release();
}
pub(super) fn queued_close(
    c: &Context<'_>,
    foreign: Context<'_>,
    w: MmqWorkspace<'_>,
    (gu, down): (MmqWeights<'_>, MmqWeights<'_>),
) {
    w.close().unwrap();
    down.close().unwrap();
    gu.close().unwrap();
    assert_eq!(c.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
}
