//! Accessors and validation of the capabilities a prefill chunk mints around the rolling GDN state: the chunk anchor,
//! its rows, micro windows and seal, and their construction from an Original prompt transaction. Each is checked
//! against the binding, layer extent and row cursor before the chunk accepts it.

use super::{
    BindingIdentity, ChunkAttentionRow, ChunkCommit, ChunkFfnRow, Error, GdnChunkAnchor, GdnChunkMicro, GdnChunkRow,
    GdnChunkSeal, GdnChunkStart, GdnPrior, GrRole, LayerId, Position, Rc, Result, TargetStepOrigin, TokenId,
    TokenLayer, host_charge_bounded,
};
use leleka_cuda_driver::Dims;

impl GdnChunkStart {
    pub(in crate::qwen_forward) fn prior(&self) -> &GdnPrior {
        &self.0.prior
    }
    pub(in crate::qwen_forward) fn count(&self) -> usize {
        self.0.count
    }
    pub(in crate::qwen_forward) fn binding(&self) -> BindingIdentity {
        self.0.binding.clone()
    }
    pub(in crate::qwen_forward) fn validate_binding(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.0.binding.matches(binding)
            || !(1..=8192).contains(&self.0.count)
            || self.0.prior.next_position() != self.0.first.get()
            || self.0.prior.layer() != self.0.layer
            || self.0.first.get().checked_add(self.0.count as u64) != Some(self.0.end)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
impl GdnChunkRow {
    pub(in crate::qwen_forward) fn ordinal(&self) -> usize {
        self.index
    }
    pub(in crate::qwen_forward) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in crate::qwen_forward) fn readout_key(&self) -> Rc<()> {
        self.key.clone()
    }
    pub(in crate::qwen_forward) fn matches_readout(&self, key: &Rc<()>, identity: TokenLayer) -> bool {
        Rc::ptr_eq(&self.key, key) && self.identity == identity
    }
    pub(in crate::qwen_forward) fn validate(
        &self,
        start: &GdnChunkStart,
        cursor: usize,
        binding: &BindingIdentity,
    ) -> Result<()> {
        start.validate_binding(binding)?;
        if !Rc::ptr_eq(&self.start.0, &start.0)
            || self.index != cursor
            || cursor >= start.0.count
            || self.identity.layer() != start.0.layer
            || start.0.first.get().checked_add(cursor as u64) != Some(self.identity.position().get())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl GdnChunkMicro {
    pub(in crate::qwen_forward) fn len(&self) -> usize {
        self.rows.len()
    }
    pub(in crate::qwen_forward) fn first(&self) -> usize {
        self.first
    }
    pub(in crate::qwen_forward) fn row(&self, local: usize) -> Result<&GdnChunkRow> {
        self.rows.get(local).ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn input(&self, local: usize) -> Result<&super::super::super::gr::ResidualReady> {
        self.reads.get(local).map(|read| read.ready()).ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn validate(
        &self,
        start: &GdnChunkStart,
        cursor: usize,
        binding: &BindingIdentity,
    ) -> Result<()> {
        start.validate_binding(binding)?;
        self.check_extent(start, cursor)?;
        for (local, (row, read)) in self.rows.iter().zip(&self.reads).enumerate() {
            self.check_row(start, binding, (cursor + local, row), read)?;
        }
        Ok(())
    }
    fn check_extent(&self, start: &GdnChunkStart, cursor: usize) -> Result<()> {
        if !Rc::ptr_eq(&self.start.0, &start.0)
            || self.first != cursor
            || !(1..=64).contains(&self.rows.len())
            || self.reads.len() != self.rows.len()
            || cursor.checked_add(self.rows.len()).is_none_or(|end| end > start.count())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn check_row(
        &self,
        start: &GdnChunkStart,
        binding: &BindingIdentity,
        (ordinal, row): (usize, &GdnChunkRow),
        read: &Rc<super::super::super::gr::DetachedGrRead>,
    ) -> Result<()> {
        row.validate(start, ordinal, binding)?;
        if !Rc::ptr_eq(&row.start.0.chunk, &start.0.chunk) || !same_window_proof(&row.window, &self.rows[0].window) {
            return Err(Error::IdentityMismatch);
        }
        read.ready().validate_origin(binding, GrRole::Attention(row.identity.layer().get()))?;
        if read.ready().identity() != row.identity {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) fn same_window_proof(a: &Option<Rc<()>>, b: &Option<Rc<()>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Rc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}
impl GdnChunkSeal {
    pub(in crate::qwen_forward) fn validate(&self, start: &GdnChunkStart, cursor: usize) -> Result<()> {
        start.validate_binding(&self.start.binding())?;
        if !Rc::ptr_eq(&self.start.0, &start.0) || cursor != start.0.count {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate_prior(&self, prior: &GdnPrior) -> Result<u64> {
        self.start.validate_binding(&self.start.binding())?;
        if !self.start.prior().same_state(prior) {
            return Err(Error::IdentityMismatch);
        }
        Ok(self.start.0.end)
    }
}

// Physical Original prompt adapter. Legacy begin/begin_windowed limits and
// scalar completion paths remain unchanged; these rows have a real GPU phase.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl GdnChunkStart {
    pub(in crate::qwen_forward) fn from_original_prompt(
        txn: &super::super::original_prompt::OriginalPromptTxn<'_, '_>,
        layer: LayerId,
        prior: &GdnPrior,
    ) -> Result<(Self, Vec<GdnChunkRow>)> {
        txn.validate_phase(GrRole::Attention(layer.get()), true)?;
        let actual = txn.gdn_prior(layer)?;
        if !actual.same_state(prior) {
            return Err(Error::IdentityMismatch);
        }
        let phase = txn.phase();
        let owner = phase.journal_owner();
        let start = Self(Rc::new(GdnChunkAnchor {
            binding: txn.original_session().binding.clone(),
            chunk: owner,
            prior: prior.clone(),
            layer,
            first: Position::new(txn.start_position(), txn.original_session().binding.position_dimension())?,
            end: txn.end_position(),
            count: txn.len(),
        }));
        start.validate_binding(&txn.original_session().binding)?;
        let rows = start.prompt_rows(txn, layer)?;
        Ok((start, rows))
    }
    /// One row per prompt position, each keyed and validated against the Original prompt transaction.
    fn prompt_rows(
        &self,
        txn: &super::super::original_prompt::OriginalPromptTxn<'_, '_>,
        layer: LayerId,
    ) -> Result<Vec<GdnChunkRow>> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(txn.len()).map_err(|_| Error::InputAllocation)?;
        for index in 0..txn.len() {
            let input = txn.input(index)?;
            let key = txn.row_key(index)?;
            let identity =
                key.validate(&txn.original_session().binding, &input, GrRole::Attention(layer.get()), true)?;
            let proof = Rc::clone(&self.0.chunk);
            rows.push(GdnChunkRow { start: self.clone(), index, identity, proof, window: None, key: Rc::new(()) });
        }
        Ok(rows)
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl GdnChunkSeal {
    pub(in crate::qwen_forward) fn from_original_prompt(
        txn: &super::super::original_prompt::OriginalPromptTxn<'_, '_>,
        start: &GdnChunkStart,
        edges: Vec<super::super::super::gdn::chunk_device::ChunkEdge>,
    ) -> Result<Self> {
        txn.validate_phase(GrRole::Attention(start.0.layer.get()), true)?;
        let owner = txn.phase().journal_owner();
        Self::check_prompt_extent(txn, start, (&owner, edges.len()))?;
        for (index, edge) in edges.into_iter().enumerate() {
            Self::check_edge(txn, start, &owner, (index, edge))?;
        }
        Ok(Self { start: start.clone() })
    }
    fn check_prompt_extent(
        txn: &super::super::original_prompt::OriginalPromptTxn<'_, '_>,
        start: &GdnChunkStart,
        (owner, edges): (&Rc<()>, usize),
    ) -> Result<()> {
        if edges != txn.len()
            || !Rc::ptr_eq(owner, &start.0.chunk)
            || start.0.count != txn.len()
            || start.0.first.get() != txn.start_position()
            || start.0.end != txn.end_position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn check_edge(
        txn: &super::super::original_prompt::OriginalPromptTxn<'_, '_>,
        start: &GdnChunkStart,
        owner: &Rc<()>,
        (index, edge): (usize, super::super::super::gdn::chunk_device::ChunkEdge),
    ) -> Result<()> {
        let (row, verified) = edge.into_parts();
        row.validate(start, index, &txn.original_session().binding)?;
        let input = txn.input(index)?;
        if verified.is_some()
            || !Rc::ptr_eq(&row.proof, owner)
            || row.identity.token() != input.token()
            || row.identity.position() != input.position()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
impl ChunkFfnRow {
    pub(in crate::qwen_forward) fn row(&self) -> &super::super::super::moe_expert::PreparedMoeRow {
        &self.row
    }
}
impl ChunkAttentionRow {
    pub(in crate::qwen_forward) fn ready(&self) -> &super::super::super::gr::ResidualReady {
        self.read.ready()
    }
}
impl ChunkCommit {
    pub(in crate::qwen_forward) fn into_target_product(
        self,
    ) -> Option<super::super::super::executor::TargetStepProduct> {
        super::super::super::executor::TargetStepProduct::from_chunk_commit(self)
    }
    pub(in crate::qwen_forward) fn into_parts(
        self,
    ) -> (BindingIdentity, TokenId, Position, Option<TokenId>, Box<[f32]>, TargetStepOrigin) {
        (self.binding, self.token, self.position, self.output, self.streams, self.origin)
    }
}

// Charge new rolling GDN/PLE, two QSA pointer vectors and appended pages,
// all T inputs + residuals + copied warm witnesses; baseline owners/caches
// remain charged externally. Does not retain T full recurrent snapshots.
pub(super) fn host_charge(dims: Dims, tokens: usize, end: u64, serving_cells: u64) -> Result<usize> {
    host_charge_bounded(dims, tokens, end, (64, serving_cells))
}
