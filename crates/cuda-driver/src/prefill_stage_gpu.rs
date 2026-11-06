//! Model-free GPU proof of the batched input staging: `initialize_staged` against the per-token fixed KAR PLE kernels
//! (`kar_ple_scatter` / `kar_ple_decode`, 16 rows per call) and against the host assembly of the residual rows.
//! Bit-identical required. Enable with `LELEKA_PREFILL_STAGE_GPU=yes` (needs a CUDA device; no model).
use super::*;
use crate::{Driver, PrefillKvStage, PrefillLayoutOptions};

const ENABLE: &str = "LELEKA_PREFILL_STAGE_GPU";

fn options(capacity: usize) -> PrefillLayoutOptions {
    let cells = 262_144usize;
    PrefillLayoutOptions {
        capacity,
        n_expert: 512,
        qsa_heads: 24,
        qsa_selection: 2051,
        qsa_max_blocks: cells / 4 + 2,
        mmq_any: true,
        mmq_fallback: false,
        mmq_gu_max: 1_408_000,
        mmq_down_max: 921_600,
        max_expert_blob: 2_329_600,
        pinned_share: 1.0,
        stream_all_min: 1024,
        ring_override: None,
        gr_unfused: false,
        bf16x2: false,
        bf16x2_hc: false,
        kv_stage: PrefillKvStage::Int8 { rows: cells * 2, head_dim: 256, without_key: false },
        kv_stage_own: false,
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A finite f16 bit pattern (exponent 1..=30).
    fn f16(&mut self) -> u16 {
        let r = self.next();
        (((r >> 3) & 1) as u16) << 15 | ((1 + (r >> 8) % 30) as u16) << 10 | ((r >> 20) & 0x3ff) as u16
    }
}

fn read(context: &Context<'_>, handle: BufferHandle, bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    let guard = context.enter().expect("enter");
    context.driver.api.copy_to(handle, &mut out).expect("copy_to");
    guard.finish().expect("finish");
    out
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn staged_input_equals_the_per_token_kernels_bit_for_bit() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(6usize << 30).expect("context");
    let (capacity, t, pool, unique) = (256usize, 200usize, 1500usize, 40usize);
    let mut rng = Rng(0x9e3779b97f4a7c15);

    // three partitions of four finite book entries
    let books_host: Vec<u16> = (0..12).map(|_| rng.f16()).collect();
    let mut books_bytes = Vec::new();
    books_host.iter().for_each(|b| books_bytes.extend_from_slice(&b.to_le_bytes()));
    let mut books = context.allocate(24).expect("books");
    books.copy_from(&books_bytes).expect("books upload");

    // a pool of packets (5 f16 scales, two 5-word bit planes, partition) and the 16 rows of every chunk position
    let mut records: Vec<u8> = Vec::new();
    for p in 0..pool {
        records.extend_from_slice(&(p as u32).to_le_bytes());
        for _ in 0..5 {
            records.extend_from_slice(&rng.f16().to_le_bytes());
        }
        for _ in 0..40 {
            records.push(rng.next() as u8);
        }
        records.extend_from_slice(&((rng.next() % 3) as u16).to_le_bytes());
    }
    assert_eq!(records.len(), pool * 56);
    let slots: Vec<u32> = (0..t * 16).map(|_| (rng.next() % pool as u64) as u32).collect();

    // reference: the fixed per-token kernels, 16 rows per call
    let mut old_cache = context.allocate(64 << 20).expect("old cache");
    for group in records.chunks(16 * 56) {
        let mut updates = context.allocate(16 * 56).expect("updates");
        // the fixed kernel always takes 16 records: pad with copies of the last one (the same slot and bytes again)
        let mut padded = group.to_vec();
        while padded.len() < 16 * 56 {
            let last = padded[padded.len() - 56..].to_vec();
            padded.extend_from_slice(&last);
        }
        updates.copy_from(&padded).expect("updates upload");
        context.kar_ple_scatter(&mut old_cache, &updates, 16).expect("old scatter");
        updates.release().expect("release");
    }
    let mut reference = Vec::<f32>::new();
    for position in 0..t {
        let mut slot_bytes = Vec::new();
        slots[position * 16..position * 16 + 16].iter().for_each(|s| slot_bytes.extend_from_slice(&s.to_le_bytes()));
        let mut slot_buf = context.allocate(64).expect("slots");
        slot_buf.copy_from(&slot_bytes).expect("slots upload");
        let mut out = context.allocate(16 * 160 * 4).expect("out");
        context.kar_ple_decode(&old_cache, &slot_buf, &books, &mut out).expect("old decode");
        let raw = out.copy_to_owned(16 * 160 * 4).expect("old readback");
        reference.extend(raw.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)));
        slot_buf.release().expect("release");
        out.release().expect("release");
    }
    assert!(reference.iter().all(|v| v.is_finite()));

    // the staged path
    let embedding: Vec<f32> = (0..unique * 2560).map(|_| (rng.next() % 2001) as f32 / 1000.0 - 1.0).collect();
    let mut embedding_bytes = Vec::new();
    embedding.iter().for_each(|v| embedding_bytes.extend_from_slice(&v.to_le_bytes()));
    let index: Vec<u32> = (0..t).map(|_| (rng.next() % unique as u64) as u32).collect();
    let mut cache = context.allocate(64 << 20).expect("cache");
    let mut prompt = context
        .original_prompt_device(capacity, PleBf16Mode::HighOnly, GrNativeProfile::HighOnly)
        .expect("prompt device");
    let mut workspace = context.native_batch_workspace().expect("workspace");
    let mut arena = context.original_prefill_arena(options(capacity)).expect("arena");
    let lease = arena.begin_rows(t).expect("rows");
    let mut residual = prompt
        .initialize_staged(
            lease,
            &mut workspace,
            PromptInputStage {
                embedding_rows: &embedding_bytes,
                embedding_index: &index,
                ple_cache: &mut cache,
                ple_books: &books,
                ple_updates: &records,
                ple_slots: &slots,
            },
        )
        .expect("initialize_staged");
    // R rows: four copies of the selected embedding row
    for row in [0usize, 1, 57, t - 1] {
        let streams = residual.read_prompt_row(row).expect("R row");
        let source = &embedding[index[row] as usize * 2560..][..2560];
        for stream in 0..4 {
            for (i, v) in streams[stream * 2560..][..2560].iter().enumerate() {
                assert_eq!(v.to_bits(), source[i].to_bits(), "row {row} stream {stream} value {i}");
            }
        }
    }
    // PLE embedding span: bit-identical to the per-token decode
    let (handle, span_bytes) = residual.lease().common_span(S::PleEmbedding).expect("ple span");
    let raw = read(&context, handle, t * 10240);
    assert!(span_bytes >= t * 10240);
    let staged: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect();
    assert_eq!(staged.len(), reference.len());
    let mismatches = staged.iter().zip(&reference).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(mismatches, 0, "PLE values differ from the per-token decode");
    eprintln!("PREFILL-STAGE equal: {} PLE values, {} R rows", staged.len(), 4);
    drop(residual);

    // refusals: a non-finite embedding value and a non-finite PLE scale
    for case in 0..2 {
        let lease = arena.begin_rows(t).expect("rows");
        let mut bad_embedding = embedding_bytes.clone();
        let mut bad_records = records.clone();
        if case == 0 {
            bad_embedding[3 * 4..3 * 4 + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        } else {
            bad_records[4..6].copy_from_slice(&0x7c00u16.to_le_bytes());
        }
        let mut bad_index = index.clone();
        bad_index.iter_mut().for_each(|i| *i = 0);
        let mut bad_slots = slots.clone();
        bad_slots.iter_mut().for_each(|s| *s = 0);
        let result = prompt.initialize_staged(
            lease,
            &mut workspace,
            PromptInputStage {
                embedding_rows: &bad_embedding,
                embedding_index: &bad_index,
                ple_cache: &mut cache,
                ple_books: &books,
                ple_updates: &bad_records,
                ple_slots: &bad_slots,
            },
        );
        assert!(matches!(result, Err(Error::NonFiniteMmqOutput(_))), "case {case}: {:?}", result.as_ref().err());
    }
    drop(arena);
    prompt.close().expect("prompt close");
}
