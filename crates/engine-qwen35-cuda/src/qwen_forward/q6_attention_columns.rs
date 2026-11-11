//! Isolated exact-math attention-column adapter. No serving route selects it.
//! Actual GR producers are borrowed until each corresponding row is consumed.
//! Full finite readback is retained; consuming GDN uploads that certified row.
#![allow(dead_code)]
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::qsa_index::{download, driver_error};
use super::{
    contract::{Error, LayerId, Result, Stage},
    dense_weight_cache::DenseWeightCache,
    gr::ResidualReady,
    qsa_index::validate_values,
    session::{QwenStepTxn, TargetStepOrigin, chunk::QwenChunkTxn},
};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole, ModelBinding, QsaMatrixKind, QsaMatrixRole,
    QsaWeights,
};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Role {
    GdnQkv,
    QsaQ,
    QsaK,
    QsaV,
}
/// Which attention input projection a row belongs to: its layer and the matrix role.
#[derive(Clone, Copy)]
pub(super) struct ColumnKey {
    pub(super) layer: LayerId,
    pub(super) role: Role,
}

/// What one projection produces and where its output stays: the row key, and whether the device output is retained
/// instead of downloaded (GDN QKV only).
#[derive(Clone, Copy)]
pub(super) struct ColumnTarget {
    pub(super) key: ColumnKey,
    pub(super) is_retained: bool,
}

/// The binding, weight cache and step transaction that admit a projection row.
#[derive(Clone, Copy)]
pub(super) struct RowAdmission<'a, 'x, 'step, 'driver> {
    pub(super) binding: &'a ModelBinding,
    pub(super) cache: &'a DenseWeightCache<'x>,
    pub(super) txn: &'a QwenStepTxn<'step, 'driver>,
}

#[derive(Clone)]
enum Provider {
    Gdn(Rc<GdnWeights>),
    Qsa(Rc<QsaWeights>),
}

/// The actual whole `tokens x 10,240` F32 output of ONE batched QKV projection,
/// kept on device (no readback, no re-upload) for the opt-in queued GDN rows.
/// Row `t` is bytes `[t*40,960, (t+1)*40,960)`; only the GDN row queue derives
/// that fixed range, and it scans it before use. The last holder releases the
/// allocation; a failed release poisons the shared transport flag.
pub(super) struct RetainedColumns<'ctx> {
    failed: Rc<Cell<bool>>,
    tokens: usize,
    buffer: Option<DeviceBuffer<'ctx>>,
}
/// One certified, one-use device row: the shared owner and its row index.
pub(super) struct RetainedRow<'ctx> {
    columns: Rc<RetainedColumns<'ctx>>,
    row: usize,
}

pub(super) struct ProjectionRow<'source, 'ctx> {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    role: Role,
    source: &'source ResidualReady,
    provider: Provider,
    values: Option<Box<[f32]>>,
    // Exactly one of `values` / `retained` is present until the row is taken.
    retained: Option<(Rc<RetainedColumns<'ctx>>, usize)>,
}

mod projection_row;
#[allow(unused_imports)]
pub(super) use projection_row::project;
#[allow(unused_imports)]
pub(super) use projection_row::project_retained;
mod column_projection;
#[allow(unused_imports)]
use column_projection::project_impl;
mod q6_numeric;
#[allow(unused_imports)]
use q6_numeric::Q6Job;
#[allow(unused_imports)]
use q6_numeric::numeric;
#[allow(unused_imports)]
use q6_numeric::numeric_retained;
