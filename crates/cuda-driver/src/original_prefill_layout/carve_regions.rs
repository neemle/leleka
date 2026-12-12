//! The three halves of the shared attention / MoE region of the prefill arena, sized from the model's `Dims`.

use super::{Alloc, PrefillLayoutOptions, PrefillPhase, Result, add, mul};

fn q8_bytes(rows: usize, columns: usize) -> Result<usize> {
    let padded = add(columns, 511)? & !511;
    // block_q8_1_mmq = 144 bytes / 128 values; original spare128 blocks.
    add(mul(mul(rows, padded / 128)?, 144)?, 128 * 144)
}

pub(super) fn gdn(o: &PrefillLayoutOptions) -> Result<Alloc> {
    let (m, t) = (o.model, o.capacity);
    let mut a = Alloc::new(PrefillPhase::Gdn);
    for (name, columns, width) in [
        ("qkv", m.conv_channels(), 4),
        ("z", m.value_width(), 4),
        ("ab", 2 * m.value_heads, 4),
        ("gate", m.value_heads, 4),
        ("beta", m.value_heads, 4),
        ("hbuf", m.conv_channels(), 4),
        ("y", m.value_width(), 4),
        ("y_h", m.value_width(), 2),
    ] {
        a.rows(name, t, columns, width)?;
    }
    Ok(a)
}

pub(super) fn qsa(o: &PrefillLayoutOptions) -> Result<Alloc> {
    let (m, t) = (o.model, o.capacity);
    let (kv, attended) = (m.kv_heads * m.head_dim, m.heads * m.head_dim);
    let mut a = Alloc::new(PrefillPhase::Qsa);
    for (name, columns, width) in [
        ("Kc", kv, 4),
        ("Vc", kv, 4),
        ("Qf", 2 * attended, 4),
        ("q", attended, 4),
        ("idx_raw", m.index_dim, 4),
        ("q_idx", m.index_heads * m.index_dim, 4),
        ("attn", attended, 4),
        ("attn_h", attended, 2),
        ("sel_ids", o.qsa_selection, 4),
    ] {
        a.rows(name, t, columns, width)?;
    }
    a.rows("sel_scores", 256, o.qsa_max_blocks, 4)?;
    // qsa_decode_attn_scratch_floats: ceil(cap/64)*heads*(head_dim+2)+64.
    let chunks = add(o.qsa_selection, 63)? / 64;
    let per_query = add(mul(mul(chunks, o.qsa_heads)?, m.head_dim + 2)?, 64)?;
    a.rows("attn_scratch", 32, per_query, 4)?;
    Ok(a)
}

pub(super) fn moe(o: &PrefillLayoutOptions) -> Result<Alloc> {
    let tk = mul(o.capacity, o.model.experts_used)?;
    let mut a = Alloc::new(PrefillPhase::Moe);
    moe_routed(&mut a, o, tk)?;
    moe_shared(&mut a, o)?;
    if o.mmq_any {
        moe_mmq(&mut a, o, tk)?;
    }
    Ok(a)
}

fn moe_routed(a: &mut Alloc, o: &PrefillLayoutOptions, tk: usize) -> Result<()> {
    let m = o.model;
    a.rows("logits", o.capacity, o.n_expert, 4)?;
    for name in ["w", "ids", "slot_dev", "src_dev"] {
        a.take(name, tk, 4)?;
    }
    if o.mmq_fallback {
        a.rows("Xs", tk, m.n, 2)?;
    }
    a.rows("GU", tk, 2 * m.ff, 4)?;
    if o.mmq_fallback {
        a.rows("Hh", tk, m.ff, 2)?;
    }
    a.rows("Dm", tk, m.n, 4)?;
    Ok(())
}

fn moe_shared(a: &mut Alloc, o: &PrefillLayoutOptions) -> Result<()> {
    let m = o.model;
    for (name, columns, width) in
        [("sgate", m.shared_ff, 4), ("sup", m.shared_ff, 4), ("sh_h", m.shared_ff, 2), ("shared", m.n, 4), ("sg", 1, 4)]
    {
        a.rows(name, o.capacity, columns, width)?;
    }
    Ok(())
}

fn moe_mmq(a: &mut Alloc, o: &PrefillLayoutOptions, tk: usize) -> Result<()> {
    a.take("Xq", q8_bytes(tk, o.model.n)?, 1)?;
    a.rows("H", tk, o.model.ff, 4)?;
    a.take("Hq", q8_bytes(tk, o.model.ff)?, 1)?;
    Ok(())
}
