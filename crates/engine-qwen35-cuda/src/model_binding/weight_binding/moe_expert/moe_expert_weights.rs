//! Accessors of the admitted `MoeExpertWeights` and `MoeExpertBlock`, and the decoding of raw tensor kinds into
//! `MoeMatrixKind` for routed and shared matrices, with the selection and row-range checks.

use super::{
    BindingIdentity, E, InputResult, Matrix, MoeExpertBlock, MoeExpertSelection, MoeExpertWeights, MoeMatrixKind,
    MoeMatrixRole, RoutedShape, TILE,
};
use leleka_model_format::qwen4exp::TRELLIS_EXPERT_KIND;

impl MoeExpertWeights {
    pub(crate) fn matches(&self, binding: &BindingIdentity, layer: u32) -> bool {
        self.binding.matches(binding) && self.layer == layer
    }
    pub(super) fn matrix(&self, selection: MoeExpertSelection, role: MoeMatrixRole) -> InputResult<Matrix> {
        match selection {
            MoeExpertSelection::Routed { slot } if slot < self.selected.len() => Ok(self.routed[index(role)]),
            MoeExpertSelection::Routed { .. } => Err(E::Range),
            MoeExpertSelection::Shared => Ok(self.shared[index(role)]),
        }
    }
    pub(crate) fn shape(&self, selection: MoeExpertSelection, role: MoeMatrixRole) -> InputResult<(usize, usize)> {
        let m = self.matrix(selection, role)?;
        Ok((m.columns, m.rows))
    }
    pub(crate) fn kind(&self, selection: MoeExpertSelection, role: MoeMatrixRole) -> InputResult<MoeMatrixKind> {
        Ok(self.matrix(selection, role)?.kind)
    }
}
impl MoeExpertBlock {
    pub(crate) fn kind(&self) -> MoeMatrixKind {
        self.kind
    }
    pub(crate) fn columns(&self) -> usize {
        self.columns
    }
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    // Consume the already admitted encoded owner; no recopy or new admission.
    pub(crate) fn into_bytes(self) -> Box<[u8]> {
        self.bytes
    }
}
pub(super) fn index(role: MoeMatrixRole) -> usize {
    match role {
        MoeMatrixRole::Gate => 0,
        MoeMatrixRole::Up => 1,
        MoeMatrixRole::Down => 2,
    }
}
pub(super) fn matrix_kind(raw: u32, routed: bool, down: bool) -> InputResult<MoeMatrixKind> {
    let kind = if routed { routed_matrix_kind(raw, down) } else { shared_matrix_kind(raw, down) };
    kind.ok_or(E::UnsupportedKind)
}
/// The routed formats Gate/Up and Down share; the rest belong to one of them.
fn routed_matrix_kind(raw: u32, down: bool) -> Option<MoeMatrixKind> {
    use MoeMatrixKind as K;
    match raw {
        // Q8_0 and trellis experts: a bank built from expert weight files.
        8 => Some(K::Q8_0),
        TRELLIS_EXPERT_KIND => Some(K::TrellisRows),
        18 => Some(K::Iq3Xxs),
        21 => Some(K::Iq3S),
        22 => Some(K::Iq2S),
        _ => one_sided_matrix_kind(raw, down),
    }
}
fn one_sided_matrix_kind(raw: u32, down: bool) -> Option<MoeMatrixKind> {
    use MoeMatrixKind as K;
    match (down, raw) {
        (false, 16) => Some(K::Iq2Xxs),
        (false, 17) => Some(K::Iq2Xs),
        (false, 29) => Some(K::Iq1M),
        (false, 23) => Some(K::RoutedIq4Xs),
        (true, 20) => Some(K::RoutedIq4Nl),
        (true, 42) => Some(K::Q2_0),
        _ => None,
    }
}
fn shared_matrix_kind(raw: u32, down: bool) -> Option<MoeMatrixKind> {
    use MoeMatrixKind as K;
    match (down, raw) {
        (false, 12) => Some(K::Q4K),
        (false, 13) => Some(K::Q5K),
        (false, 14) => Some(K::Q6K),
        (false, 23) => Some(K::DenseIq4Xs),
        (false, 8) | (true, 8) => Some(K::Q8_0),
        (true, 20) => Some(K::DenseIq4Nl),
        _ => None,
    }
}
/// The kind and row bytes of a matrix given as `(raw kind, dimensions, byte length)` and `(routed, down)`, checked
/// against the expected kind, shape and packed extent of the model.
pub(super) fn descriptor(
    shape: RoutedShape,
    (raw, dimensions, bytes): (u32, &[u64], u64),
    (routed, down): (bool, bool),
) -> InputResult<(MoeMatrixKind, usize)> {
    let kind = matrix_kind(raw, routed, down)?;
    let (columns, rows) = shape.matrix(down);
    let expected = [columns as u64, rows as u64, shape.experts as u64];
    if dimensions != &expected[..if routed { 3 } else { 2 }] {
        return Err(E::Geometry);
    }
    let row_bytes = super::super::decode::row_bytes(raw, columns)?;
    let extent = row_bytes
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(if routed { shape.experts } else { 1 }))
        .ok_or(E::Geometry)?;
    if bytes != extent as u64 {
        return Err(E::Geometry);
    }
    Ok((kind, row_bytes))
}
/// Exactly the model's number of distinct experts, each below its expert count.
pub(super) fn validate_selected(shape: RoutedShape, ids: &[u32]) -> InputResult<()> {
    if ids.len() != shape.selected {
        return Err(E::Range);
    }
    let mut seen = vec![false; shape.experts];
    for id in ids {
        let index = usize::try_from(*id).map_err(|_| E::Range)?;
        if index >= shape.experts || seen[index] {
            return Err(E::Range);
        }
        seen[index] = true;
    }
    Ok(())
}
pub(super) fn validate_range(shape: RoutedShape, first: usize, count: usize, rows: usize) -> InputResult<()> {
    let complete = first == 0 && count == rows && [shape.ff, shape.n].contains(&rows);
    if count == 0 || (count > TILE && !complete) || first.checked_add(count).is_none_or(|end| end > rows) {
        return Err(E::Range);
    }
    Ok(())
}
