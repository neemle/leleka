//! Accessors of the admitted `MoeExpertWeights` and `MoeExpertBlock`, and the decoding of raw tensor kinds into
//! `MoeMatrixKind` for routed and shared matrices, with the selection and row-range checks.

use super::{
    BindingIdentity, E, EXPERTS, FF, InputResult, Matrix, MoeExpertBlock, MoeExpertSelection, MoeExpertWeights,
    MoeMatrixKind, MoeMatrixRole, N, SELECTED, TILE,
};

impl MoeExpertWeights {
    pub(crate) fn matches(&self, binding: &BindingIdentity, layer: u32) -> bool {
        self.binding.matches(binding) && self.layer == layer
    }
    pub(super) fn matrix(&self, selection: MoeExpertSelection, role: MoeMatrixRole) -> InputResult<Matrix> {
        match selection {
            MoeExpertSelection::Routed { slot } if slot < SELECTED => Ok(self.routed[index(role)]),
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
fn routed_matrix_kind(raw: u32, down: bool) -> Option<MoeMatrixKind> {
    use MoeMatrixKind as K;
    match (down, raw) {
        (false, 18) => Some(K::Iq3Xxs),
        (false, 21) => Some(K::Iq3S),
        (false, 22) => Some(K::Iq2S),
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
        (true, 8) => Some(K::Q8_0),
        (true, 20) => Some(K::DenseIq4Nl),
        _ => None,
    }
}
pub(super) fn descriptor(
    raw: u32,
    dimensions: &[u64],
    bytes: u64,
    routed: bool,
    down: bool,
) -> InputResult<(MoeMatrixKind, usize)> {
    let kind = matrix_kind(raw, routed, down)?;
    let (columns, rows) = if down { (FF, N) } else { (N, FF) };
    let expected = [columns as u64, rows as u64, EXPERTS as u64];
    if dimensions != &expected[..if routed { 3 } else { 2 }] {
        return Err(E::Geometry);
    }
    let row_bytes = super::super::decode::row_bytes(raw, columns)?;
    let extent =
        row_bytes.checked_mul(rows).and_then(|v| v.checked_mul(if routed { EXPERTS } else { 1 })).ok_or(E::Geometry)?;
    if bytes != extent as u64 {
        return Err(E::Geometry);
    }
    Ok((kind, row_bytes))
}
pub(super) fn validate_selected(ids: &[u32; SELECTED]) -> InputResult<()> {
    let mut seen = [false; EXPERTS];
    for id in ids {
        let index = usize::try_from(*id).map_err(|_| E::Range)?;
        if index >= EXPERTS || seen[index] {
            return Err(E::Range);
        }
        seen[index] = true;
    }
    Ok(())
}
pub(super) fn validate_range(first: usize, count: usize, rows: usize) -> InputResult<()> {
    let complete = first == 0 && count == rows && [FF, N].contains(&rows);
    if count == 0 || (count > TILE && !complete) || first.checked_add(count).is_none_or(|end| end > rows) {
        return Err(E::Range);
    }
    Ok(())
}
