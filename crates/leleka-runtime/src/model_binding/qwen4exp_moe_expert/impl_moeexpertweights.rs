//! Moved out of the parent module by STRA-338: impl MoeExpertWeights, impl MoeExpertBlock, fn index, fn matrix_kind, fn descriptor, fn validate_selected ....

#[allow(unused_imports)]
use super::*;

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
    pub(crate) fn shape(
        &self,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
    ) -> InputResult<(usize, usize)> {
        let m = self.matrix(selection, role)?;
        Ok((m.columns, m.rows))
    }
    pub(crate) fn kind(
        &self,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
    ) -> InputResult<MoeMatrixKind> {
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
    use MoeMatrixKind as K;
    Ok(match (routed, down, raw) {
        (true, false, 18) => K::Iq3Xxs,
        (true, false, 21) => K::Iq3S,
        (true, false, 22) => K::Iq2S,
        (true, false, 23) => K::RoutedIq4Xs,
        (true, true, 20) => K::RoutedIq4Nl,
        (true, true, 42) => K::Q2_0,
        (false, false, 12) => K::Q4K,
        (false, false, 13) => K::Q5K,
        (false, false, 14) => K::Q6K,
        (false, false, 23) => K::DenseIq4Xs,
        (false, true, 8) => K::Q8_0,
        (false, true, 20) => K::DenseIq4Nl,
        _ => return Err(E::UnsupportedKind),
    })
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
    let extent = row_bytes
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(if routed { EXPERTS } else { 1 }))
        .ok_or(E::Geometry)?;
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
    if count == 0
        || (count > TILE && !complete)
        || first.checked_add(count).is_none_or(|end| end > rows)
    {
        return Err(E::Range);
    }
    Ok(())
}
