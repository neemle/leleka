//! Whole-session snapshot sizing, capture, validation and restore, port of
//! `core/conversation_snapshot.cpp` (`conversation_snapshot_*`) and the view
//! validation of `conversation_state.cpp`.
//!
//! An invalid image is rejected before the first device write. A transfer
//! failure may leave partial state: the caller MUST NOT continue inference
//! from that session.

use super::cache::{
    ConversationCheckpoint, ConversationImageKey, ConversationKv, ConversationKvReuse,
    SavedConversation,
};
use super::checked::{add, product};
use super::kv::{kv_bytes, kv_capture_bytes, kv_restore, kv_save, kv_validate};
use super::model::{
    ConvError, ConvResult, KvLayer, ModelGeometry, QsaDesc, SessionSpec, StateMemory, fail,
};
use super::state::{
    StateSizes, checkpoint_restore, checkpoint_save, checkpoint_targets, checkpoint_validate,
    image_keys, session_sizes,
};
use std::mem::size_of;

/// What a snapshot would capture: the live tokens and image identity, the
/// checkpoint chain, and the steering mode.
#[derive(Clone, Copy, Debug)]
pub struct ConversationView<'a> {
    pub ids: &'a [i32],
    pub images: &'a [ConversationImageKey],
    pub checkpoints: &'a [ConversationCheckpoint],
    pub cvec: bool,
}

/// Outcome of [`snapshot_restore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestoreOutcome {
    Restored,
    /// Rejected before any device write; the session is untouched.
    Invalid(String),
    /// A device transfer failed; the session may be partially overwritten.
    TransferFailed(String),
}

fn view_validate(
    view: &ConversationView<'_>,
    ss: &SessionSpec,
    g: &ModelGeometry,
) -> ConvResult<()> {
    checkpoint_targets(ss, g, view.ids.len())?;
    if view.ids.is_empty()
        || !image_keys(view.images, view.ids.len())
        || view.ids.iter().any(|&id| id < 0)
    {
        return fail("invalid live token/image metadata");
    }
    for c in view.checkpoints {
        if !c.stage_parts.is_empty()
            || c.ids.is_empty()
            || c.ids.len() > view.ids.len()
            || c.ids[..] != view.ids[..c.ids.len()]
        {
            return fail("checkpoint is not a live token prefix");
        }
        checkpoint_validate(c, ss, g)?;
        let mut image = 0;
        for key in view.images {
            if key.start as u64 >= c.ids.len() as u64 {
                break;
            }
            if image >= c.imgs.len() || c.imgs[image] != *key {
                return fail("checkpoint image identity differs");
            }
            image += 1;
        }
        if image != c.imgs.len() {
            return fail("checkpoint image prefix differs");
        }
    }
    Ok(())
}

fn metadata_bytes(c: &ConversationCheckpoint, total: &mut usize) -> bool {
    let (Some(ids), Some(images)) = (
        product(&[c.ids.len() as u64, size_of::<i32>() as u64]),
        product(&[
            c.imgs.len() as u64,
            size_of::<ConversationImageKey>() as u64,
        ]),
    ) else {
        return false;
    };
    [
        ids,
        images,
        c.gdn.len(),
        c.ple.len(),
        c.tails.len(),
        c.dead.len(),
        c.block_pos.len(),
    ]
    .into_iter()
    .all(|n| add(total, n))
}

fn layer_state<'a>(ss: &'a SessionSpec, draft: &'a QsaDesc, i: usize) -> ConvResult<&'a QsaDesc> {
    if i == ss.owned_qsa() {
        Ok(draft)
    } else {
        ss.owned(i)
            .ok_or_else(|| ConvError("conversation snapshot: missing QSA state".into()))
    }
}

/// `conversation_snapshot_bytes`: exact bytes a fresh capture of `view` takes.
pub fn snapshot_bytes(
    view: &ConversationView<'_>,
    ss: &SessionSpec,
    g: &ModelGeometry,
    draft: &QsaDesc,
) -> ConvResult<usize> {
    view_validate(view, ss, g)?;
    let z: StateSizes = session_sizes(g, ss)?;
    let qsa = ss.owned_qsa() as u64;
    let overflow =
        || ConvError("conversation snapshot: snapshot metadata byte count overflow".into());
    let ids = product(&[view.ids.len() as u64, size_of::<i32>() as u64]).ok_or_else(overflow)?;
    let images = product(&[
        view.images.len() as u64,
        size_of::<ConversationImageKey>() as u64,
    ])
    .ok_or_else(overflow)?;
    let checkpoints = product(&[
        view.checkpoints.len() as u64,
        size_of::<ConversationCheckpoint>() as u64,
    ])
    .ok_or_else(overflow)?;
    let layers = product(&[qsa + 1, size_of::<ConversationKv>() as u64]).ok_or_else(overflow)?;
    let tails = product(&[qsa, z.tail as u64]).ok_or_else(overflow)?;
    let dead = product(&[qsa, z.dead as u64]).ok_or_else(overflow)?;
    let positions = product(&[qsa, z.block_pos as u64]).ok_or_else(overflow)?;
    let mut bytes = 0usize;
    let ple = if ss.shape.has_ple_hist { z.ple } else { 0 };
    for n in [
        ids,
        images,
        checkpoints,
        layers,
        tails,
        dead,
        positions,
        z.gdn,
        ple,
    ] {
        if !add(&mut bytes, n) {
            return fail("snapshot byte count overflow");
        }
    }
    for c in view.checkpoints {
        if !metadata_bytes(c, &mut bytes) {
            return fail("checkpoint byte count overflow");
        }
    }
    let upto = view.ids.len() as i64; // view_validate bounds this by signed max_cells
    for i in 0..=ss.owned_qsa() {
        let st = layer_state(ss, draft, i)?;
        let n = kv_bytes(st, g, upto, i != ss.owned_qsa());
        if n == 0 || !add(&mut bytes, n) {
            return fail("invalid or overflowing K/V byte estimate");
        }
    }
    Ok(bytes)
}

/// `conversation_snapshot_capture_bytes`: the capture estimate including
/// retained capacity and transient segment directories. Only the estimate
/// minus `reuse.bytes()` requires additional physical RAM.
pub fn snapshot_capture_bytes(
    reuse: &ConversationKvReuse,
    view: &ConversationView<'_>,
    ss: &SessionSpec,
    g: &ModelGeometry,
    draft: &QsaDesc,
) -> ConvResult<usize> {
    let mut bytes = snapshot_bytes(view, ss, g, draft)?;
    if reuse.kv.is_empty() {
        return Ok(bytes);
    }
    let layers = ss.owned_qsa() + 1;
    if reuse.kv.len() != layers
        || reuse.unchanged_tokens < 0
        || reuse.unchanged_tokens > reuse.captured_tokens
        || reuse.unchanged_tokens > view.ids.len() as i64
    {
        return fail("invalid retained K/V prefix");
    }
    for (i, image) in reuse.kv.iter().enumerate() {
        let index = i + 1 != layers;
        let st = layer_state(ss, draft, i)?;
        kv_validate(image, st, g, reuse.captured_tokens, index)?;
        let fresh = kv_bytes(st, g, view.ids.len() as i64, index);
        let retained = kv_capture_bytes(image, st, g, view.ids.len() as i64, index)?;
        bytes -= fresh;
        if !add(&mut bytes, retained) {
            return fail("retained K/V allocation overflow");
        }
    }
    let directory = product(&[
        (reuse.kv.capacity() - layers) as u64,
        size_of::<ConversationKv>() as u64,
    ])
    .ok_or_else(|| ConvError("conversation snapshot: retained K/V directory overflow".into()))?;
    if !add(&mut bytes, directory) {
        return fail("retained K/V directory overflow");
    }
    Ok(bytes)
}

fn synchronize(mem: &mut dyn StateMemory) -> ConvResult<()> {
    mem.synchronize()
        .map_err(|message| ConvError(format!("conversation snapshot synchronize: {message}")))
}

/// `conversation_snapshot_save`: capture the live session into a new image.
/// Builds into a new object so a failure cannot publish a partial snapshot.
/// `reuse` is consumed, including on failure. The caller admits the estimate
/// first; the active session is never modified by capture.
#[allow(clippy::too_many_arguments)]
pub fn snapshot_save(
    view: &ConversationView<'_>,
    ss: &SessionSpec,
    g: &ModelGeometry,
    draft: &QsaDesc,
    mem: &mut dyn StateMemory,
    reuse: ConversationKvReuse,
    reused_bytes: Option<&mut usize>,
) -> ConvResult<SavedConversation> {
    snapshot_capture_bytes(&reuse, view, ss, g, draft)?;
    synchronize(mem)?;
    let mut captured = SavedConversation {
        geometry: g.key(),
        layer_lo: ss.shape.layer_lo,
        layer_hi: ss.shape.layer_hi,
        cvec: view.cvec,
        ..SavedConversation::default()
    };
    captured.live.ids = view.ids.to_vec();
    captured.live.imgs = view.images.to_vec();
    captured.checkpoints = view.checkpoints.to_vec();
    let unchanged = if reuse.kv.is_empty() {
        0
    } else {
        reuse.unchanged_tokens
    };
    captured.kv = reuse.kv;
    let layers = ss.owned_qsa();
    let missing = (layers + 1).saturating_sub(captured.kv.len());
    captured
        .kv
        .try_reserve_exact(missing)
        .map_err(|_| ConvError("conversation snapshot: allocation failed".into()))?;
    captured.kv.resize_with(layers + 1, ConversationKv::default);
    checkpoint_save(&mut captured.live, ss, g, mem)?;
    let upto = view.ids.len() as i64;
    let mut reused = 0usize;
    for j in 0..layers {
        let st = ss
            .owned(j)
            .ok_or_else(|| ConvError("conversation snapshot: missing QSA state".into()))?;
        kv_save(
            &mut captured.kv[j],
            KvLayer::Main(j),
            st,
            g,
            upto,
            true,
            unchanged,
            mem,
            Some(&mut reused),
        )?;
    }
    // The draft's final cell may not have been computed when the output cap was
    // reached. Refresh that page even when the main prefix continued unchanged.
    kv_save(
        &mut captured.kv[layers],
        KvLayer::Draft,
        draft,
        g,
        upto,
        false,
        (unchanged - 1).max(0),
        mem,
        Some(&mut reused),
    )?;
    if let Some(total) = reused_bytes {
        *total += reused;
    }
    Ok(captured)
}

/// Structural validation of a whole image against the target session. No
/// device access.
pub fn snapshot_validate(
    image: &SavedConversation,
    ss: &SessionSpec,
    g: &ModelGeometry,
    draft: &QsaDesc,
) -> ConvResult<()> {
    if !image.live.stage_parts.is_empty() {
        return fail("layer-split parking is not supported");
    }
    if image.geometry != g.key() {
        return fail("incompatible runtime geometry");
    }
    // An image holds exactly one carve's running state and K/V: same range or nothing.
    if image.layer_lo != ss.shape.layer_lo || image.layer_hi != ss.shape.layer_hi {
        return fail("snapshot from another session layer range");
    }
    let view = ConversationView {
        ids: &image.live.ids,
        images: &image.live.imgs,
        checkpoints: &image.checkpoints,
        cvec: image.cvec,
    };
    view_validate(&view, ss, g)?;
    checkpoint_validate(&image.live, ss, g)?;
    let layers = ss.owned_qsa();
    if image.kv.len() != layers + 1 {
        return fail("invalid K/V layer count");
    }
    let upto = image.live.ids.len() as i64;
    for j in 0..layers {
        let st = ss
            .owned(j)
            .ok_or_else(|| ConvError("conversation snapshot: missing QSA state".into()))?;
        kv_validate(&image.kv[j], st, g, upto, true)?;
    }
    kv_validate(&image.kv[layers], draft, g, upto, false)
}

/// Restore a whole image. Invalid images are rejected before any device
/// write; a transfer failure may leave partial state.
pub fn snapshot_restore(
    image: &SavedConversation,
    ss: &SessionSpec,
    g: &ModelGeometry,
    draft: &QsaDesc,
    mem: &mut dyn StateMemory,
) -> RestoreOutcome {
    if let Err(e) = snapshot_validate(image, ss, g, draft) {
        return RestoreOutcome::Invalid(e.0);
    }
    if let Err(e) = synchronize(mem) {
        return RestoreOutcome::TransferFailed(e.0);
    }
    let upto = image.live.ids.len() as i64;
    let restore = |mem: &mut dyn StateMemory| -> ConvResult<()> {
        for j in 0..ss.owned_qsa() {
            let st = ss
                .owned(j)
                .ok_or_else(|| ConvError("conversation snapshot: missing QSA state".into()))?;
            kv_restore(&image.kv[j], KvLayer::Main(j), st, g, upto, true, mem)?;
        }
        kv_restore(
            &image.kv[ss.owned_qsa()],
            KvLayer::Draft,
            draft,
            g,
            upto,
            false,
            mem,
        )?;
        checkpoint_restore(&image.live, ss, g, mem)
    };
    match restore(mem) {
        Ok(()) => RestoreOutcome::Restored,
        Err(e) => RestoreOutcome::TransferFailed(e.0),
    }
}
