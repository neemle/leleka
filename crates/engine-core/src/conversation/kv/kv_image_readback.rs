//! Read-back check of a restored K/V layer: the saved bytes and the drafter ring's resident pages are compared with
//! the device and the authoritative payload is fingerprinted. Diagnostic only; it never changes model state.

use super::{
    ConvResult, ConversationKv, KvLayer, KvPool, KvTarget, QsaDesc, StateMemory, Verifier, kv_validate, region,
};

/// Compare the pages of the drafter ring (the last `st.n_slots` pages of the saved pool) with the device's resident
/// copy of them; false once a page differs or cannot be read (the verifier holds the failure).
fn verify_ring<M: StateMemory + ?Sized>(
    v: &mut Verifier<'_, M>,
    saved: &crate::conversation::buffer::ConversationBuffer,
    (begin, end): (i64, i64),
    (layer, pool, st): (KvLayer, KvPool, &QsaDesc),
) -> bool {
    let page_bytes = saved.size() / end as usize;
    for page in begin..end {
        let first = page as usize * page_bytes;
        let ring = (page % st.n_slots) as usize * page_bytes;
        let ok = saved.visit(first, page_bytes, |chunk, at| {
            v.compare(region(layer, pool, true), ring + at - first, chunk, false)
        });
        if !ok {
            return false;
        }
    }
    true
}

/// Diagnostic read-back after a synchronised restore: compares the
/// authoritative bytes (and the resident draft-ring pages), fingerprinting the
/// authoritative payload only (FNV-1a 64). Never changes model state.
pub fn kv_verify<M: StateMemory + ?Sized>(
    image: &ConversationKv,
    target: KvTarget<'_>,
    mem: &mut M,
) -> ConvResult<u64> {
    let KvTarget { layer, st, g, upto, has_index_rows: index } = target;
    kv_validate(image, st, g, upto, index)?;
    let mut v = Verifier { mem, buffer: vec![0; 65536], hash: 1469598103934665603, error: None };
    for (saved, pool) in image.buffers().into_iter().zip(KvPool::ALL) {
        if !saved.visit(0, saved.size(), |chunk, at| v.compare(region(layer, pool, false), at, chunk, true)) {
            return Err(v.failure());
        }
    }
    if st.kv_mode == 2 && image.cells > 0 {
        let end = image.cells / image.page_size;
        let begin = (end - st.n_slots).max(0);
        for (saved, pool) in image.buffers().into_iter().take(4).zip(KvPool::ALL) {
            if !saved.is_empty() && !verify_ring(&mut v, saved, (begin, end), (layer, pool, st)) {
                return Err(v.failure());
            }
        }
    }
    Ok(v.hash)
}
