//! Phases of the resident chain/gather/dual-native proof, split out of the test entry by STRA-338.

use super::{
    BUDGET, CHUNK, Context, Driver, Error, GATE, MmqFormat, MmqWeights, MmqWorkspace, PathBuf, ROOT_REFERENCE_SHA,
    Receipt, chain, direct, download, file, floats, gather, native_owner, same, witness,
};

pub(super) type ProofFormats = [(u32, MmqFormat, u32); 4];

pub(super) fn reference_receipt() -> Receipt {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_MMQ_NUMERIC").as_deref(), Ok("yes"));
    let expected = std::env::var("LELEKA_STRA169_MMQ_REFERENCE_MANIFEST_SHA").unwrap();
    assert_eq!(expected, ROOT_REFERENCE_SHA);
    Receipt::load(PathBuf::from(std::env::var_os("LELEKA_STRA169_MMQ_REFERENCE_DIR").unwrap()), &expected)
}
pub(super) fn prove_owner_formats<'c>(
    receipt: &Receipt,
    c: &'c Context<'c>,
    w: &mut MmqWorkspace<'c>,
    formats: ProofFormats,
) -> (Vec<MmqWeights<'c>>, usize, usize) {
    let mut owners = Vec::new();
    let mut words = 0;
    let mut packed = 0;
    for (kind, format, t) in formats {
        let (owner, n, q) = prove_owner(receipt, c, w, (kind, format, t));
        words += n;
        packed += q;
        owners.push(owner);
    }
    (owners, words, packed)
}
fn owner_padding(kind: u32) -> usize {
    match kind {
        20 => 216,
        42 => 108,
        _ => 0,
    }
}
fn prove_owner<'c>(
    receipt: &Receipt,
    c: &'c Context<'c>,
    w: &mut MmqWorkspace<'c>,
    (kind, format, t): (u32, MmqFormat, u32),
) -> (MmqWeights<'c>, usize, usize) {
    let raw = file(receipt, kind, 4, "weights.bin");
    let data = file(receipt, kind, t, "input.f32");
    let owner = c.mmq_weights(format, &raw).unwrap();
    assert_eq!(owner.allocated_bytes(), raw.len() + owner_padding(kind));
    let before = download(owner.native_buffer().unwrap(), owner.allocated_bytes());
    same(&before[..raw.len()], &raw, "dual raw identity");
    assert!(before[raw.len()..].iter().all(|v| *v == 0));
    native_owner(c, &owner, &raw, &data);
    let (n, q) = direct(receipt, w, kind, t, &owner);
    same(
        &download(owner.native_buffer().unwrap(), owner.allocated_bytes()),
        &before,
        "dual entire allocation immutable",
    );
    (owner, n, q)
}
pub(super) fn prove_gather_chain_abandon(receipt: &Receipt, w: &mut MmqWorkspace<'_>, owners: &[MmqWeights<'_>]) {
    let gathered = gather(receipt, w);
    assert_eq!(gathered, 269568);
    let chain_words =
        chain(receipt, w, (18, 4), (&owners[0], &owners[2])) + chain(receipt, w, (22, 64), (&owners[1], &owners[3]));
    assert_eq!(chain_words, 304640);
    // Abandon a completed group without publication, then next genuine invocation.
    {
        let input = floats(&file(receipt, 18, 4, "input.f32"));
        let mut chunk = w.prepare_gate_up_chunk(&input, 4).unwrap();
        let _private = chunk.gather_gate_up(&[0, 3]).unwrap();
    }
    assert_eq!(direct(receipt, w, 18, 4, &owners[0]), (2560, 20736));
    assert_eq!(witness(w, &file(receipt, 18, 4, "reference_q8.bin")), 21);
}
pub(super) fn prove_guards<'c>(receipt: &Receipt, driver: &Driver, c: &'c Context<'c>, w: &mut MmqWorkspace<'c>) {
    let charge = c.allocated_bytes();
    for t in [0, 65, u32::MAX] {
        assert!(matches!(w.prepare_gate_up_chunk(&[0.0; 2560], t), Err(Error::InvalidProjectionShape)));
    }
    let mut invalid = floats(&file(receipt, 18, 4, "input.f32"));
    *invalid.last_mut().unwrap() = f32::NAN;
    assert!(matches!(w.prepare_gate_up_chunk(&invalid, 4), Err(Error::InvalidQ8Activation)));
    assert_eq!(c.allocated_bytes(), charge);
    assert!(!c.is_poisoned());
    prove_foreign_weight(receipt, driver, w);
}
fn prove_foreign_weight(receipt: &Receipt, driver: &Driver, w: &mut MmqWorkspace<'_>) {
    let foreign = driver.device(0).unwrap().create_context(BUDGET).unwrap();
    let foreign_weight = foreign.mmq_weights(MmqFormat::Iq3XxsGateUp, &file(receipt, 18, 4, "weights.bin")).unwrap();
    assert!(matches!(w.project(&foreign_weight, CHUNK, GATE, 4), Err(Error::ContextMismatch)));
    foreign_weight.close().unwrap();
    assert_eq!(foreign.allocated_bytes(), 0);
    foreign.close().unwrap();
}
pub(super) fn close_owners(receipt: &Receipt, formats: ProofFormats, owners: Vec<MmqWeights<'_>>) {
    for ((kind, _, _), owner) in formats.into_iter().zip(owners) {
        let raw = file(receipt, kind, 4, "weights.bin");
        let all = download(owner.native_buffer().unwrap(), owner.allocated_bytes());
        same(&all[..raw.len()], &raw, "all operations weight immutability");
        assert!(all[raw.len()..].iter().all(|v| *v == 0));
        owner.close().unwrap();
    }
}
pub(super) fn prove_small_budget(driver: &Driver, sms: u32) {
    let small = driver.device(0).unwrap().create_context(2272515 + sms as usize * 32768).unwrap();
    assert!(matches!(small.mmq_workspace(), Err(Error::BudgetExceeded)));
    assert_eq!(small.allocated_bytes(), 0);
    small.close().unwrap();
}
pub(super) const PROOF_FORMATS: ProofFormats = [
    (18, MmqFormat::Iq3XxsGateUp, 4),
    (22, MmqFormat::Iq2SGateUp, 64),
    (20, MmqFormat::Iq4NlDown, 4),
    (42, MmqFormat::Q2Down, 64),
];
