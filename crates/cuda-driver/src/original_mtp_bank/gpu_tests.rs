//! Root-only device proofs for the RT bank and the draft-head gather. They need
//! a CUDA device and run only with the enabling variable; on every other host
//! they are compile-checked, never executed. Synthetic payloads certify the
//! loader's placement/ordering/refusal behaviour, not model quality.
use super::*;
use crate::Driver;
use crate::original_mtp_draft_head::OriginalMainHead;
use crate::original_mtp_loader::EXPERT_BLOB_BYTES;
use crate::original_mtp_rt::fixtures::{self as fx, TempDir};

const ENABLE: &str = "LELEKA_MTP_RT_BANK_GPU";
const BLOB: usize = EXPERT_BLOB_BYTES as usize;

fn read(buffer: &DeviceBuffer<'_>) -> Vec<u8> {
    let mut bytes = vec![0; buffer.len()];
    buffer.copy_to(&mut bytes).unwrap();
    bytes
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn rt_bank_places_every_tensor_and_the_expert_chunks_exactly() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(256 << 20).expect("context");
    let dir = TempDir::new("bank-gpu");
    let (text, blob) = fx::dense();
    let experts = fx::experts(3, BLOB);
    fx::write(&dir, "dense.txt", text.as_bytes());
    fx::write(&dir, "dense.bin", &blob);
    fx::write(&dir, "experts.bin", &experts);
    let baseline = context.allocated_bytes();

    bank_places_tensors_and_chunks(
        &context,
        BankFixture { dir: &dir, text: &text, blob: &blob, experts: &experts },
        baseline,
    );
    bank_refusals_leave_no_allocation(&context, &dir, &text, &experts, baseline);
    // the budget refusal plays cudaMalloc's: Original text plus the sizes
    let tight = device.create_context(blob.len() + 16).expect("tight context");
    bank_budget_refusal(&tight, &dir, &experts);
}

/// The files of the fixture bank: its directory, the dense index text, the dense blob and the expert bytes.
struct BankFixture<'a> {
    dir: &'a TempDir,
    text: &'a str,
    blob: &'a [u8],
    experts: &'a [u8],
}

fn bank_places_tensors_and_chunks(context: &Context<'_>, fixture: BankFixture<'_>, baseline: usize) {
    let BankFixture { dir, text, blob, experts } = fixture;
    let bank = context.original_mtp_rt_bank(&dir.0, 3).expect("bank");
    assert_eq!(bank.device(), 0);
    assert_eq!(bank.vram_bytes(), (blob.len() + experts.len()) as u64);
    // `vram_bytes()` mirrors the Original's `vram_` (whole dense.bin + experts); the device allocations are one per
    // indexed tensor, so the inter-tensor alignment padding of dense.bin is never allocated.
    let index = rt::DenseIndex::parse(text).unwrap();
    let tensor_bytes: usize = index.tensors().iter().map(|t| t.bytes as usize).sum();
    assert!(tensor_bytes < blob.len(), "the fixture must contain alignment padding");
    assert_eq!(context.allocated_bytes() - baseline, tensor_bytes + experts.len());
    assert_eq!(bank.expert_count(), 3);
    bank.validate_context(context).unwrap();
    assert_eq!(read(&bank.experts()), experts);
    for entry in index.tensors() {
        let tensor = bank.tensor(&entry.name, entry.kind).expect(&entry.name);
        assert_eq!((tensor.rows() as u64, tensor.columns() as u64), (entry.rows, entry.columns));
        assert_eq!(read(&tensor.buffer()), index.slice(entry, blob).unwrap(), "{}", entry.name);
    }
    // kind is part of the lookup: the q8 tensor is not a bf16 one
    assert!(bank.tensor("fc_hidden.weight", OriginalMtpTensorKind::Bf16).is_none());
    drop(bank);
    assert_eq!(context.allocated_bytes(), baseline);
}

fn bank_refusals_leave_no_allocation(
    context: &Context<'_>,
    dir: &TempDir,
    text: &str,
    experts: &[u8],
    baseline: usize,
) {
    // Original order: the nine-name check is LAST, after both banks were placed
    // (so a missing name leaves no allocation behind once the failure drops).
    let missing: String =
        text.lines().filter(|l| !l.starts_with("self_attn.v_proj.weight ")).map(|l| format!("{l}\n")).collect();
    fx::write(dir, "dense.txt", missing.as_bytes());
    let error = context.original_mtp_rt_bank(&dir.0, 3).err().expect("missing name");
    assert_eq!(error.message(), "mtp: self_attn.v_proj.weight is missing (q8_0)");
    assert_eq!(context.allocated_bytes(), baseline);
    // truncated experts are found only after the dense bank was uploaded
    fx::write(dir, "dense.txt", text.as_bytes());
    fx::write(dir, "experts.bin", &experts[..experts.len() - 1]);
    let error = context.original_mtp_rt_bank(&dir.0, 3).err().expect("truncated");
    assert_eq!(error.message(), "mtp: experts.bin is truncated");
    assert_eq!(context.allocated_bytes(), baseline);
    // an Inf scale half in the second chunk refuses before the checks run
    let mut bad = experts.to_vec();
    let at = BLOB + rt::EXPERT_SCALE_OFFSET as usize + 8;
    bad[at] = 0x00;
    bad[at + 1] = 0x7c;
    fx::write(dir, "experts.bin", &bad);
    let error = context.original_mtp_rt_bank(&dir.0, 3).err().expect("non-finite");
    assert!(error.message().contains("non-finite"), "{error}");
}

fn bank_budget_refusal(tight: &Context<'_>, dir: &TempDir, experts: &[u8]) {
    fx::write(dir, "experts.bin", experts);
    let error = tight.original_mtp_rt_bank(&dir.0, 3).err().expect("budget");
    assert!(error.message().starts_with("mtp: dense weights allocation failed"), "{error}");
    assert_eq!(tight.allocated_bytes(), 0);
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn draft_head_gather_matches_a_host_gather_for_each_kernel_width() {
    
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(256 << 20).expect("context");
    let dir = TempDir::new("head-gpu");
    let vocabulary = 50usize;
    let ids = [7i32, 3, 49, 3, 0];
    // Q8_0 native head (kind 8): 2560 cols -> 2720 B rows (16-byte kernel),
    // 64 cols -> 68 B (4-byte kernel), 32 cols -> 34 B (byte kernel).
    for columns in [2560usize, 64, 32] {
        let head = gather_width_matches(&context, &dir, columns, vocabulary, &ids);
        gather_rejects_ids_outside_the_vocabulary(&context, &dir, &head, columns, vocabulary);
    }
    assert!(!context.is_poisoned());
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
fn gather_width_matches<'c>(
    context: &'c Context<'c>,
    dir: &TempDir,
    columns: usize,
    vocabulary: usize,
    ids: &[i32],
) -> DeviceBuffer<'c> {
    use crate::original_mtp_coupled::subset_inverse;
    let row_bytes = crate::native_head_row_bytes(8, columns).unwrap();
    let host: Vec<u8> = (0..vocabulary * row_bytes).map(|i| (i * 31 + columns) as u8).collect();
    let mut head = context.allocate(host.len()).unwrap();
    head.copy_from(&host).unwrap();
    // absent file: Original ignores it
    let main = OriginalMainHead { weights: &head, kind: 8, columns, vocabulary };
    assert!(context.original_mtp_draft_head(&dir.0, main).unwrap().is_none());
    fx::write(dir, "draft_vocab.bin", &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
    let draft = context.original_mtp_draft_head(&dir.0, main).unwrap().expect("subset head");
    assert_eq!((draft.count(), draft.row_bytes()), (ids.len(), row_bytes));
    let expected: Vec<u8> =
        ids.iter().flat_map(|&id| host[id as usize * row_bytes..(id as usize + 1) * row_bytes].to_vec()).collect();
    assert_eq!(read(&draft.rows()), expected, "columns {columns}");
    let ids_back: Vec<i32> =
        read(&draft.ids()).chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    assert_eq!(ids_back, ids);
    let inverse: Vec<i32> =
        read(&draft.inverse()).chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    assert_eq!(inverse, subset_inverse(vocabulary, ids).unwrap());
    assert_eq!(inverse[3], 1, "first occurrence wins");
    head
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
fn gather_rejects_ids_outside_the_vocabulary(
    context: &Context<'_>,
    dir: &TempDir,
    head: &DeviceBuffer<'_>,
    columns: usize,
    vocabulary: usize,
) {
    // an id outside the vocabulary never reaches the kernel
    fx::write(dir, "draft_vocab.bin", &50i32.to_le_bytes());
    let main = OriginalMainHead { weights: head, kind: 8, columns, vocabulary };
    let error = context.original_mtp_draft_head(&dir.0, main).err().expect("range");
    assert!(error.message().contains("outside the vocabulary"));
    std::fs::remove_file(dir.0.join("draft_vocab.bin")).unwrap();
}
