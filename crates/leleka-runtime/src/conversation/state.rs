//! Running-state sizing and checkpoint capture/validation/restore, port of
//! `core/conversation_state.cpp`.
//!
//! A checkpoint is the recurrent state at a token position: the GDN
//! recurrence and convolution history, the PLE history window and the QSA
//! indexer tails. K/V cells are positional and are not part of it.

use super::cache::{ConversationCheckpoint, ConversationImageKey};
use super::checked::{add, product};
use super::model::{
    ConvError, ConvResult, IDX_BLOCK, IdxKind, KvLayer, KvPool, ModelGeometry, NG_HC_DIM, NG_HIST,
    SessionSpec, StateMemory, StateRegion, fail,
};

/// Byte sizes of one session's running state (`ConversationStateSizes`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateSizes {
    pub gdn: usize,
    pub ple: usize,
    pub tail: usize,
    pub dead: usize,
    pub block_pos: usize,
}

/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per
/// QSA layer.
pub fn state_sizes(g: &ModelGeometry) -> ConvResult<StateSizes> {
    let key = g.key();
    for (i, &value) in key.iter().enumerate() {
        if value < 0 || (i != 1 && value == 0) {
            return fail("invalid model geometry");
        }
    }
    let overflow = || ConvError("conversation snapshot: running-state byte count overflow".into());
    let recurrence = product(&[
        g.ssm_state_size as u64,
        g.ssm_v_heads as u64,
        g.ssm_state_size as u64,
    ])
    .ok_or_else(overflow)?;
    let convolution =
        product(&[g.ssm_conv_channels as u64, (g.ssm_d_conv - 1) as u64]).ok_or_else(overflow)?;
    let mut recurrence = recurrence;
    if !add(&mut recurrence, convolution) {
        return Err(overflow());
    }
    let gdn = product(&[g.n_gdn_layers() as u64, recurrence as u64, 4]).ok_or_else(overflow)?;
    let ple = product(&[NG_HIST, NG_HC_DIM, 4]).ok_or_else(overflow)?;
    let tail = product(&[(IDX_BLOCK - 1) as u64, g.idx_key_dim as u64, 4]).ok_or_else(overflow)?;
    let dead = product(&[g.idx_key_dim as u64, 4]).ok_or_else(overflow)?;
    let z = StateSizes {
        gdn,
        ple,
        tail,
        dead,
        block_pos: 4,
    };
    for part in [z.tail, z.dead, z.block_pos] {
        if product(&[g.n_qsa_layers() as u64, part as u64]).is_none() {
            return fail("indexer byte count overflow");
        }
    }
    Ok(z)
}

/// The same for one session's layer carve (#216): `gdn` covers its `gdn_alloc`
/// rows, the per-QSA-layer sizes apply to each owned state. Checkpoints,
/// snapshots and their validation all use this: a session saves and restores
/// only the state it owns.
pub fn session_sizes(g: &ModelGeometry, ss: &SessionSpec) -> ConvResult<StateSizes> {
    let mut z = state_sizes(g)?;
    let (n_gdn, n_qsa) = (g.n_gdn_layers(), g.n_qsa_layers());
    let s = &ss.shape;
    if s.gdn_alloc < 0
        || s.gdn_alloc > n_gdn
        || s.qsa_ord0 < 0
        || s.qsa_alloc < 0
        || s.qsa_ord0 > n_qsa
        || s.qsa_alloc > n_qsa - s.qsa_ord0
    {
        return fail("invalid session layer carve");
    }
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them.
    z.gdn = if n_gdn > 0 {
        z.gdn / n_gdn as usize * s.gdn_alloc as usize
    } else {
        0
    };
    Ok(z)
}

/// Strictly increasing, in-range image positions.
pub fn image_keys(images: &[ConversationImageKey], tokens: usize) -> bool {
    let mut previous = -1i64;
    for image in images {
        if image.start <= previous || image.start < 0 || image.start as u64 >= tokens as u64 {
            return false;
        }
        previous = image.start;
    }
    true
}

/// `checkpoint_targets`: the session can hold `tokens` and owns every buffer a
/// checkpoint reads or writes.
pub fn checkpoint_targets(
    ss: &SessionSpec,
    g: &ModelGeometry,
    tokens: usize,
) -> ConvResult<StateSizes> {
    let z = session_sizes(g, ss)?;
    let s = &ss.shape;
    let invalid =
        || ConvError("conversation snapshot: invalid session running-state targets".into());
    if s.max_cells < 0
        || tokens as u64 > s.max_cells as u64
        || (z.gdn != 0 && !s.has_gdn_state)
        || (ss.owned_qsa() != 0 && ss.qsa.is_empty())
    {
        return Err(invalid());
    }
    for j in 0..ss.owned_qsa() {
        let bad =
            || ConvError("conversation snapshot: invalid indexer running-state target".into());
        let st = ss.owned(j).ok_or_else(bad)?;
        let block = IDX_BLOCK as u64;
        let pooled_bytes = product(&[tokens as u64 / block + 1, g.idx_key_dim as u64, 4]);
        if !st.idx_tail
            || !st.idx_dead
            || !st.idx_block_pos
            || !st.idx_pooled
            || st.max_cells < 0
            || tokens as u64 > st.max_cells as u64
            || (tokens != 0 && tokens as u64 / block >= st.idx_pooled_rows.max(0) as u64)
            || pooled_bytes.is_none()
        {
            return Err(bad());
        }
    }
    Ok(z)
}

/// `exact_zeroed`: a zero-filled vector whose capacity is exactly `n` (the
/// cache charges capacity), reporting allocation failure instead of aborting.
pub(crate) fn exact_zeroed(n: usize) -> ConvResult<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| ConvError("conversation snapshot: allocation failed".into()))?;
    v.resize(n, 0);
    Ok(v)
}

fn copy_error(message: String) -> ConvError {
    ConvError(format!(
        "conversation snapshot running-state copy: {message}"
    ))
}

/// Validate a checkpoint's payload sizes against the session that would
/// restore it. No device access.
pub fn checkpoint_validate(
    c: &ConversationCheckpoint,
    ss: &SessionSpec,
    g: &ModelGeometry,
) -> ConvResult<()> {
    let z = checkpoint_targets(ss, g, c.ids.len())?;
    let layers = ss.owned_qsa();
    let times = |n: usize| layers.checked_mul(n);
    if c.gdn.len() != z.gdn
        || c.ple.len() != if ss.shape.has_ple_hist { z.ple } else { 0 }
        || Some(c.tails.len()) != times(z.tail)
        || Some(c.dead.len()) != times(z.dead)
        || Some(c.block_pos.len()) != times(z.block_pos)
        || !image_keys(&c.imgs, c.ids.len())
    {
        return fail("invalid checkpoint running-state payload");
    }
    Ok(())
}

fn read_into(mem: &mut dyn StateMemory, region: StateRegion, dst: &mut [u8]) -> ConvResult<()> {
    if dst.is_empty() {
        return Ok(());
    }
    mem.read(region, 0, dst).map_err(copy_error)
}

fn write_from(
    mem: &mut dyn StateMemory,
    region: StateRegion,
    offset: usize,
    src: &[u8],
) -> ConvResult<()> {
    if src.is_empty() {
        return Ok(());
    }
    mem.write(region, offset, src).map_err(copy_error)
}

/// Capture the running state at `c.ids.len()` tokens into `c`'s payloads.
/// The caller synchronises the device first.
pub fn checkpoint_save(
    c: &mut ConversationCheckpoint,
    ss: &SessionSpec,
    g: &ModelGeometry,
    mem: &mut dyn StateMemory,
) -> ConvResult<()> {
    let z = checkpoint_targets(ss, g, c.ids.len())?;
    let layers = ss.owned_qsa();
    let (tails, dead, block_pos) = (layers * z.tail, layers * z.dead, layers * z.block_pos);
    c.gdn = exact_zeroed(z.gdn)?;
    c.ple = exact_zeroed(if ss.shape.has_ple_hist { z.ple } else { 0 })?;
    c.tails = exact_zeroed(tails)?;
    c.dead = exact_zeroed(dead)?;
    c.block_pos = exact_zeroed(block_pos)?;
    read_into(mem, StateRegion::Gdn, &mut c.gdn)?;
    read_into(mem, StateRegion::PleHist, &mut c.ple)?;
    for j in 0..layers {
        let idx = |kind| StateRegion::Idx { layer: j, kind };
        read_into(
            mem,
            idx(IdxKind::Tail),
            &mut c.tails[j * z.tail..(j + 1) * z.tail],
        )?;
        read_into(
            mem,
            idx(IdxKind::Dead),
            &mut c.dead[j * z.dead..(j + 1) * z.dead],
        )?;
        read_into(
            mem,
            idx(IdxKind::BlockPos),
            &mut c.block_pos[j * z.block_pos..(j + 1) * z.block_pos],
        )?;
    }
    Ok(())
}

/// Restore a validated checkpoint; invalid input writes nothing.
pub fn checkpoint_restore(
    c: &ConversationCheckpoint,
    ss: &SessionSpec,
    g: &ModelGeometry,
    mem: &mut dyn StateMemory,
) -> ConvResult<()> {
    checkpoint_validate(c, ss, g)?;
    let z = session_sizes(g, ss)?;
    write_from(mem, StateRegion::Gdn, 0, &c.gdn)?;
    write_from(mem, StateRegion::PleHist, 0, &c.ple)?;
    for j in 0..ss.owned_qsa() {
        let idx = |kind| StateRegion::Idx { layer: j, kind };
        write_from(
            mem,
            idx(IdxKind::Tail),
            0,
            &c.tails[j * z.tail..(j + 1) * z.tail],
        )?;
        write_from(
            mem,
            idx(IdxKind::Dead),
            0,
            &c.dead[j * z.dead..(j + 1) * z.dead],
        )?;
        write_from(
            mem,
            idx(IdxKind::BlockPos),
            0,
            &c.block_pos[j * z.block_pos..(j + 1) * z.block_pos],
        )?;
        if !c.ids.is_empty() {
            // The spare (moving) pooled row is reconstructed from the dead key.
            let row = c.ids.len() / IDX_BLOCK as usize;
            let region = StateRegion::Kv {
                layer: KvLayer::Main(j),
                pool: KvPool::Pooled,
                resident: false,
            };
            write_from(
                mem,
                region,
                row * g.idx_key_dim as usize * 4,
                &c.dead[j * z.dead..(j + 1) * z.dead],
            )?;
        }
    }
    let tokens = c.ids.len();
    mem.set_ple_prev([
        if tokens >= 2 { c.ids[tokens - 2] } else { -1 },
        if tokens >= 1 { c.ids[tokens - 1] } else { -1 },
    ]);
    mem.synchronize()
        .map_err(|message| ConvError(format!("conversation snapshot synchronize: {message}")))
}
