//! Running-state sizing and checkpoint capture/validation/restore, port of
//! `core/conversation_state.cpp`.
//!
//! A checkpoint is the recurrent state at a token position: the GDN
//! recurrence and convolution history, the PLE history window and the QSA
//! indexer tails. K/V cells are positional and are not part of it.

use super::cache::{ConversationCheckpoint, ConversationImageKey};
use super::checked::{add, product};
use super::model::{
    ConvError, ConvResult, IDX_BLOCK, IdxKind, KvLayer, KvPool, ModelGeometry, NG_HC_DIM, NG_HIST, QsaDesc,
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

//// The model geometry key is non-negative, and every entry but the second (the draft position) is non-zero.
fn geometry_valid(key: &[i64]) -> bool {
    key.iter().enumerate().all(|(i, &value)| !(value < 0 || (i != 1 && value == 0)))
}

/// Bytes of the GDN state of the whole model: the recurrence and the convolution history of every GDN layer.
fn gdn_bytes(g: &ModelGeometry) -> Option<usize> {
    let mut recurrence = product(&[g.ssm_state_size as u64, g.ssm_v_heads as u64, g.ssm_state_size as u64])?;
    let convolution = product(&[g.ssm_conv_channels as u64, (g.ssm_d_conv - 1) as u64])?;
    if !add(&mut recurrence, convolution) {
        return None;
    }
    product(&[g.n_gdn_layers() as u64, recurrence as u64, 4])
}

/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per
/// QSA layer.
pub fn state_sizes(g: &ModelGeometry) -> ConvResult<StateSizes> {
    if !geometry_valid(&g.key()) {
        return fail("invalid model geometry");
    }
    let overflow = || ConvError("conversation snapshot: running-state byte count overflow".into());
    let gdn = gdn_bytes(g).ok_or_else(overflow)?;
    let ple = product(&[NG_HIST, NG_HC_DIM, 4]).ok_or_else(overflow)?;
    let tail = product(&[(IDX_BLOCK - 1) as u64, g.idx_key_dim as u64, 4]).ok_or_else(overflow)?;
    let dead = product(&[g.idx_key_dim as u64, 4]).ok_or_else(overflow)?;
    let z = StateSizes { gdn, ple, tail, dead, block_pos: 4 };
    if [z.tail, z.dead, z.block_pos].into_iter().any(|part| product(&[g.n_qsa_layers() as u64, part as u64]).is_none())
    {
        return fail("indexer byte count overflow");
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
    z.gdn = if n_gdn > 0 { z.gdn / n_gdn as usize * s.gdn_alloc as usize } else { 0 };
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

/// The session can hold `tokens` and has its GDN state and its QSA states where the sizes say they are.
fn session_targets_ok(z: &StateSizes, ss: &SessionSpec, tokens: usize) -> bool {
    let s = &ss.shape;
    !(s.max_cells < 0
        || tokens as u64 > s.max_cells as u64
        || (z.gdn != 0 && !s.has_gdn_state)
        || (ss.owned_qsa() != 0 && ss.qsa.is_empty()))
}

/// One owned QSA state has every indexer buffer a checkpoint reads or writes, and room for `tokens`.
fn indexer_target_ok(st: &QsaDesc, g: &ModelGeometry, tokens: usize) -> bool {
    let block = IDX_BLOCK as u64;
    let pooled_bytes = product(&[tokens as u64 / block + 1, g.idx_key_dim as u64, 4]);
    st.idx_tail
        && st.idx_dead
        && st.idx_block_pos
        && st.idx_pooled
        && st.max_cells >= 0
        && tokens as u64 <= st.max_cells as u64
        && !(tokens != 0 && tokens as u64 / block >= st.idx_pooled_rows.max(0) as u64)
        && pooled_bytes.is_some()
}

/// `checkpoint_targets`: the session can hold `tokens` and owns every buffer a
/// checkpoint reads or writes.
pub fn checkpoint_targets(ss: &SessionSpec, g: &ModelGeometry, tokens: usize) -> ConvResult<StateSizes> {
    let z = session_sizes(g, ss)?;
    if !session_targets_ok(&z, ss, tokens) {
        return Err(ConvError("conversation snapshot: invalid session running-state targets".into()));
    }
    for j in 0..ss.owned_qsa() {
        let bad = || ConvError("conversation snapshot: invalid indexer running-state target".into());
        let st = ss.owned(j).ok_or_else(bad)?;
        if !indexer_target_ok(st, g, tokens) {
            return Err(bad());
        }
    }
    Ok(z)
}

/// `exact_zeroed`: a zero-filled vector whose capacity is exactly `n` (the
/// cache charges capacity), reporting allocation failure instead of aborting.
pub fn exact_zeroed(n: usize) -> ConvResult<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| ConvError("conversation snapshot: allocation failed".into()))?;
    v.resize(n, 0);
    Ok(v)
}

fn copy_error(message: String) -> ConvError {
    ConvError(format!("conversation snapshot running-state copy: {message}"))
}

/// Validate a checkpoint's payload sizes against the session that would
/// restore it. No device access.
pub fn checkpoint_validate(c: &ConversationCheckpoint, ss: &SessionSpec, g: &ModelGeometry) -> ConvResult<()> {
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

fn read_into(mem: &mut (impl StateMemory + ?Sized), region: StateRegion, dst: &mut [u8]) -> ConvResult<()> {
    if dst.is_empty() {
        return Ok(());
    }
    mem.read(region, 0, dst).map_err(copy_error)
}

fn write_from(mem: &mut (impl StateMemory + ?Sized), region: StateRegion, offset: usize, src: &[u8]) -> ConvResult<()> {
    if src.is_empty() {
        return Ok(());
    }
    mem.write(region, offset, src).map_err(copy_error)
}

//// Allocate the payloads of a checkpoint of `ss` at the sizes `z`.
fn alloc_payloads(c: &mut ConversationCheckpoint, ss: &SessionSpec, z: &StateSizes) -> ConvResult<()> {
    let layers = ss.owned_qsa();
    c.gdn = exact_zeroed(z.gdn)?;
    c.ple = exact_zeroed(if ss.shape.has_ple_hist { z.ple } else { 0 })?;
    c.tails = exact_zeroed(layers * z.tail)?;
    c.dead = exact_zeroed(layers * z.dead)?;
    c.block_pos = exact_zeroed(layers * z.block_pos)?;
    Ok(())
}

/// Capture the running state at `c.ids.len()` tokens into `c`'s payloads.
/// The caller synchronises the device first.
pub fn checkpoint_save<M: StateMemory + ?Sized>(
    c: &mut ConversationCheckpoint,
    ss: &SessionSpec,
    g: &ModelGeometry,
    mem: &mut M,
) -> ConvResult<()> {
    let z = checkpoint_targets(ss, g, c.ids.len())?;
    alloc_payloads(c, ss, &z)?;
    read_into(mem, StateRegion::Gdn, &mut c.gdn)?;
    read_into(mem, StateRegion::PleHist, &mut c.ple)?;
    for j in 0..ss.owned_qsa() {
        let idx = |kind| StateRegion::Idx { layer: j, kind };
        read_into(mem, idx(IdxKind::Tail), &mut c.tails[j * z.tail..(j + 1) * z.tail])?;
        read_into(mem, idx(IdxKind::Dead), &mut c.dead[j * z.dead..(j + 1) * z.dead])?;
        read_into(mem, idx(IdxKind::BlockPos), &mut c.block_pos[j * z.block_pos..(j + 1) * z.block_pos])?;
    }
    Ok(())
}

/// Restore the indexer state of QSA layer `j`; the spare (moving) pooled row is reconstructed from the dead key.
fn restore_indexer<M: StateMemory + ?Sized>(
    c: &ConversationCheckpoint,
    j: usize,
    (z, g): (&StateSizes, &ModelGeometry),
    mem: &mut M,
) -> ConvResult<()> {
    let idx = |kind| StateRegion::Idx { layer: j, kind };
    let dead = &c.dead[j * z.dead..(j + 1) * z.dead];
    write_from(mem, idx(IdxKind::Tail), 0, &c.tails[j * z.tail..(j + 1) * z.tail])?;
    write_from(mem, idx(IdxKind::Dead), 0, dead)?;
    write_from(mem, idx(IdxKind::BlockPos), 0, &c.block_pos[j * z.block_pos..(j + 1) * z.block_pos])?;
    if !c.ids.is_empty() {
        let row = c.ids.len() / IDX_BLOCK as usize;
        let region = StateRegion::Kv { layer: KvLayer::Main(j), pool: KvPool::Pooled, resident: false };
        write_from(mem, region, row * g.idx_key_dim as usize * 4, dead)?;
    }
    Ok(())
}

/// Restore a validated checkpoint; invalid input writes nothing.
pub fn checkpoint_restore<M: StateMemory + ?Sized>(
    c: &ConversationCheckpoint,
    ss: &SessionSpec,
    g: &ModelGeometry,
    mem: &mut M,
) -> ConvResult<()> {
    checkpoint_validate(c, ss, g)?;
    let z = session_sizes(g, ss)?;
    write_from(mem, StateRegion::Gdn, 0, &c.gdn)?;
    write_from(mem, StateRegion::PleHist, 0, &c.ple)?;
    for j in 0..ss.owned_qsa() {
        restore_indexer(c, j, (&z, g), mem)?;
    }
    let tokens = c.ids.len();
    mem.set_ple_prev([
        if tokens >= 2 { c.ids[tokens - 2] } else { -1 },
        if tokens >= 1 { c.ids[tokens - 1] } else { -1 },
    ]);
    mem.synchronize().map_err(|message| ConvError(format!("conversation snapshot synchronize: {message}")))
}
