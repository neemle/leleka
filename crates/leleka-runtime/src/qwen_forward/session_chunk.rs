//! Private layer-major staging. Original committed owner never advances here.
#![allow(dead_code)]
use super::*;

#[path = "session_chunk_verify.rs"]
mod verify;
pub(in crate::qwen_forward) use verify::{VerifiedDraftPublication, VerifiedTargetPrefix};

// Genuine chunk/layer anchor; ordinary GdnPrior stays at the canonical boundary.
#[derive(Clone)]
pub(in crate::qwen_forward) struct GdnChunkStart(Rc<GdnChunkAnchor>);
struct GdnChunkAnchor {
    binding: BindingIdentity,
    chunk: Rc<()>,
    prior: GdnPrior,
    layer: LayerId,
    first: Position,
    end: u64,
    count: usize,
}
impl GdnChunkStart {
    pub(in crate::qwen_forward) fn prior(&self) -> &GdnPrior {
        &self.0.prior
    }
    pub(in crate::qwen_forward) fn count(&self) -> usize { self.0.count }
    pub(in crate::qwen_forward) fn binding(&self) -> BindingIdentity {
        self.0.binding.clone()
    }
    pub(in crate::qwen_forward) fn validate_binding(
        &self,
        binding: &BindingIdentity,
    ) -> Result<()> {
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
struct GdnChunkJournal {
    start: GdnChunkStart,
    accepted: usize,
}
#[derive(Clone)]
pub(in crate::qwen_forward) struct GdnChunkRow {
    start: GdnChunkStart,
    index: usize,
    identity: TokenLayer,
    proof: Rc<()>,
    window: Option<Rc<()>>,
    key: Rc<()>,
}
impl GdnChunkRow {
    pub(in crate::qwen_forward) fn ordinal(&self) -> usize { self.index }
    pub(in crate::qwen_forward) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in crate::qwen_forward) fn readout_key(&self) -> Rc<()> {
        self.key.clone()
    }
    pub(in crate::qwen_forward) fn matches_readout(
        &self,
        key: &Rc<()>,
        identity: TokenLayer,
    ) -> bool {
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
            || start.0.first.get().checked_add(cursor as u64)
                != Some(self.identity.position().get())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
pub(in crate::qwen_forward) struct GdnChunkSeal {
    start: GdnChunkStart,
}
/// Authentic current prompt micro-window, minted only from this chunk's
/// registered attention sources. Numerical completion is separate; these
/// identities neither certify finite state nor allow a final state to stand
/// for an earlier row. The capability has no caller constructor or Clone.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) struct GdnChunkMicro {
    start: GdnChunkStart,
    first: usize,
    rows: Vec<GdnChunkRow>,
    reads: Vec<Rc<super::super::gr::DetachedGrRead>>,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl GdnChunkMicro {
    pub(in crate::qwen_forward) fn len(&self) -> usize { self.rows.len() }
    pub(in crate::qwen_forward) fn first(&self) -> usize { self.first }
    pub(in crate::qwen_forward) fn row(&self, local: usize) -> Result<&GdnChunkRow> {
        self.rows.get(local).ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn input(
        &self, local: usize,
    ) -> Result<&super::super::gr::ResidualReady> {
        self.reads.get(local).map(|read| read.ready()).ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn validate(
        &self, start: &GdnChunkStart, cursor: usize, binding: &BindingIdentity,
    ) -> Result<()> {
        start.validate_binding(binding)?;
        if !Rc::ptr_eq(&self.start.0, &start.0)
            || self.first != cursor
            || !(1..=64).contains(&self.rows.len())
            || self.reads.len() != self.rows.len()
            || cursor.checked_add(self.rows.len()).is_none_or(|end| end > start.count())
        {
            return Err(Error::IdentityMismatch);
        }
        for (local, (row, read)) in self.rows.iter().zip(&self.reads).enumerate() {
            row.validate(start, cursor + local, binding)?;
            if !Rc::ptr_eq(&row.start.0.chunk, &start.0.chunk)
                || !same_window_proof(&row.window, &self.rows[0].window)
            {
                return Err(Error::IdentityMismatch);
            }
            read.ready().validate_origin(binding, GrRole::Attention(row.identity.layer().get()))?;
            if read.ready().identity() != row.identity {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn same_window_proof(a: &Option<Rc<()>>, b: &Option<Rc<()>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Rc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}
impl GdnChunkSeal {
    pub(in crate::qwen_forward) fn validate(
        &self,
        start: &GdnChunkStart,
        cursor: usize,
    ) -> Result<()> {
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
#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
impl GdnChunkStart {
    pub(in crate::qwen_forward) fn from_original_prompt(
        txn:&super::original_prompt::OriginalPromptTxn<'_, '_>,layer:LayerId,prior:&GdnPrior,
    )->Result<(Self,Vec<GdnChunkRow>)>{
        txn.validate_phase(GrRole::Attention(layer.get()),true)?;
        let actual=txn.gdn_prior(layer)?;
        if !actual.same_state(prior){return Err(Error::IdentityMismatch)}
        let phase=txn.phase();let owner=phase.journal_owner();
        let start=Self(Rc::new(GdnChunkAnchor{binding:txn.original_session().binding.clone(),
            chunk:Rc::clone(&owner),prior:prior.clone(),layer,
            first:Position::new(txn.start_position(),crate::qwen_forward::contract::position_dimension())?,
            end:txn.end_position(),count:txn.len()}));
        start.validate_binding(&txn.original_session().binding)?;
        let mut rows=Vec::new();rows.try_reserve_exact(txn.len()).map_err(|_|Error::InputAllocation)?;
        for index in 0..txn.len(){let input=txn.input(index)?;
            let key=txn.row_key(index)?;
            let identity=key.validate(&txn.original_session().binding,&input,GrRole::Attention(layer.get()),true)?;
            rows.push(GdnChunkRow{start:start.clone(),index,identity,proof:Rc::clone(&owner),window:None,key:Rc::new(())});
        }
        Ok((start,rows))
    }
}
#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
impl GdnChunkSeal {
    pub(in crate::qwen_forward) fn from_original_prompt(
        txn:&super::original_prompt::OriginalPromptTxn<'_, '_>,start:&GdnChunkStart,
        edges:Vec<super::super::gdn::chunk_device::ChunkEdge>,
    )->Result<Self>{
        txn.validate_phase(GrRole::Attention(start.0.layer.get()),true)?;
        let owner=txn.phase().journal_owner();
        if edges.len()!=txn.len()||!Rc::ptr_eq(&owner,&start.0.chunk)
            || start.0.count!=txn.len()||start.0.first.get()!=txn.start_position()
            || start.0.end!=txn.end_position(){return Err(Error::IdentityMismatch)}
        for(index,edge)in edges.into_iter().enumerate(){let(row,verified)=edge.into_parts();
            row.validate(start,index,&txn.original_session().binding)?;
            let input=txn.input(index)?;
            if verified.is_some()||!Rc::ptr_eq(&row.proof,&owner)||row.identity.token()!=input.token()
                ||row.identity.position()!=input.position(){return Err(Error::IdentityMismatch)}
        }
        Ok(Self{start:start.clone()})
    }
}

#[derive(Clone)]
pub(in crate::qwen_forward) struct ChunkRowResidual {
    binding: BindingIdentity,
    chunk: Rc<()>,
    origin: TargetStepOrigin,
    token: TokenId,
    position: Position,
    known_next: Option<TokenId>,
    streams: Rc<Box<[f32]>>,
}

pub(in crate::qwen_forward) struct PreparedLayerRow {
    chunk: Rc<()>,
    proof: Rc<()>,
    index: usize,
    layer: LayerId,
    window: Option<Rc<()>>,
    // Actual registered read retained by this causal completion. This is
    // provenance for a later whole-window Out projection, not a float witness.
    attention_source: Option<Rc<super::super::gr::DetachedGrRead>>,
}

pub(in crate::qwen_forward) struct ChunkFfnRow {
    proof: PreparedLayerRow,
    row: super::super::moe_expert::PreparedMoeRow,
}
impl ChunkFfnRow {
    pub(in crate::qwen_forward) fn row(&self) -> &super::super::moe_expert::PreparedMoeRow {
        &self.row
    }
}

pub(in crate::qwen_forward) struct ChunkAttentionRow {
    chunk: Rc<()>,
    proof: Rc<()>,
    index: usize,
    layer: LayerId,
    read: Rc<super::super::gr::DetachedGrRead>,
    window: Option<Rc<()>>,
}
impl ChunkAttentionRow {
    pub(in crate::qwen_forward) fn ready(&self) -> &super::super::gr::ResidualReady {
        self.read.ready()
    }
}
// A one-use capability minted only by its actual outer transaction. The
// global range never changes the identity/position of a kernel column.
pub(in crate::qwen_forward) struct ChunkMicroWindow {
    chunk: Rc<()>,
    proof: Rc<()>,
    layer: LayerId,
    first: usize,
    end: usize,
}
struct ActiveMicroWindow {
    proof: Rc<()>,
    layer: LayerId,
    first: usize,
    end: usize,
}
struct AttentionSource {
    proof: Rc<()>,
    read: Rc<super::super::gr::DetachedGrRead>,
}

struct Row {
    token: TokenId,
    position: Position,
    predecessors: [i32; 2],
    input: Option<Rc<InputReady>>,
    completed: u32,
}

pub(in crate::qwen_forward) trait ChunkDraftPublication {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<()>;
    fn publish(self);
}

pub(in crate::qwen_forward) struct ChunkCommit {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    output: Option<TokenId>,
    streams: Box<[f32]>,
    origin: TargetStepOrigin,
}
impl ChunkCommit {
    pub(in crate::qwen_forward) fn into_target_product(
        self,
    ) -> Option<super::super::executor::TargetStepProduct> {
        super::super::executor::TargetStepProduct::from_chunk_commit(self)
    }
    pub(in crate::qwen_forward) fn into_parts(
        self,
    ) -> (
        BindingIdentity,
        TokenId,
        Position,
        Option<TokenId>,
        Box<[f32]>,
        TargetStepOrigin,
    ) {
        (
            self.binding,
            self.token,
            self.position,
            self.output,
            self.streams,
            self.origin,
        )
    }
}

pub(in crate::qwen_forward) struct QwenChunkTxn<'session, 'driver> {
    session: &'session mut QwenSession<'driver>,
    origin: TargetStepOrigin,
    chunk: Rc<()>,
    rows: Vec<Row>,
    witnesses: Vec<ChunkRowResidual>,
    verification: Option<verify::VerificationJournal>,
    next_ple: Option<PlePrior>,
    next_gdn: [Option<GdnPrior>; STATE_CAPACITY],
    gdn_chunk: Option<GdnChunkJournal>,
    next_qsa: [Option<QsaIndexPrior>; STATE_CAPACITY],
    next_layer: u32,
    next_row: usize,
    batch_layer: Option<LayerId>,
    batch_rows: Vec<Option<Rc<()>>>,
    batch_completed: usize,
    attention_layer: Option<LayerId>,
    attention_next: usize,
    attention_sources: Vec<Option<AttentionSource>>,
    attention_authorized: Option<usize>,
    known_next: Option<TokenId>,
    output: Option<TokenId>,
    finished: bool,
    aborted: bool,
    end: u64,
    windowed: bool,
    micro_cursor: usize,
    active_micro: Option<ActiveMicroWindow>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    test_micro_width: usize,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    test_window_journal: Vec<(u32, usize, usize)>,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    test_partial_words: usize,
}

// Charge new rolling GDN/PLE, two QSA pointer vectors and appended pages,
// all T inputs + residuals + copied warm witnesses; baseline owners/caches
// remain charged externally. Does not retain T full recurrent snapshots.
fn host_charge(tokens: usize, end: u64) -> Result<usize> {
    host_charge_bounded(tokens, end, 64)
}
fn host_charge_bounded(tokens: usize, end: u64, limit: usize) -> Result<usize> {
    if !(1..=limit).contains(&tokens) || end > crate::qwen_forward::contract::serving_cells() {
        return Err(Error::InvalidDimension);
    }
    let rolling: usize = 36 * (786432 + 30720) * 4 + 9 * 10240 * 4;
    // Actual detached GR host rows plus conservative simultaneous Q6
    // output/readback/copy and input packing admission, separate from FFN.
    let attention = tokens
        .checked_mul((10240 + 2560 + 4 + 3 * (12288 + 512 + 512) + 2560) * 4 + 2048)
        .ok_or(Error::Overflow)?;
    let columns = tokens
        .checked_mul(
            (10240 * 4 * 3) + 16 * 2560 * 4 + 8192 + (10240 + 2560 + 4) * 4 + 10 * 640 * 4 * 3,
        )
        .ok_or(Error::Overflow)?;
    let metadata = usize::try_from(end)
        .map_err(|_| Error::Overflow)?
        .checked_mul(12 * 2 * std::mem::size_of::<Rc<()>>())
        .ok_or(Error::Overflow)?;
    rolling
        .checked_add(2 * (786432 + 30720) * 4)
        .and_then(|v| v.checked_add(10240 * 4))
        // Maximum MTP key/value half-window readback plus bounded scalar
        // stage host temporaries, privately forked KV vector and warm rows.
        .and_then(|v| v.checked_add(98 * 1024 * 1024))
        .ok_or(Error::Overflow)?
        .checked_add(columns)
        .and_then(|v| v.checked_add(attention))
        .and_then(|v| v.checked_add(metadata))
        .and_then(|v| v.checked_add(12 * tokens * (2 * 2048 * 2 + 512)))
        .ok_or(Error::Overflow)
}

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// Actual extra simultaneous owners of the selected native prompt PLE
    /// batch. Caller reserves this before begin; default and verification
    /// admission retain their existing exact charge and 512 MiB ceiling.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_prefill_host_charge(tokens: usize) -> Result<usize> {
        if !(1..=256).contains(&tokens) { return Err(Error::InvalidDimension); }
        tokens.min(64).checked_mul(409600 + 51200)
            .and_then(|bytes| bytes.checked_add(3_645_440 + 819_200 + 8192))
            // Genuine pooled flatten + end readback bytes/F32 + driver upload
            // staging may coexist; persistent canonical pages stay separately
            // admitted by the model owner. Construction/directory/attention
            // readback temporaries also remain within this request charge.
            .and_then(|bytes| bytes.checked_add(4 * 33_556_992 + 4 * 1024 * 1024))
            // Whole native router/shared host staging, route readback and the
            // complete combined-output bytes/F32/row copies coexist with GR.
            .and_then(|bytes| bytes.checked_add(tokens.min(64) * 50_000 + 8192))
            .ok_or(Error::Overflow)
    }
    pub(in crate::qwen_forward) fn begin(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        host_remaining: usize,
    ) -> Result<Self> {
        Self::begin_bounded(session, binding, tokens, known_next, host_remaining, false)
    }
    /// Private experimental admission. Normal serving's begin still caps64.
    pub(in crate::qwen_forward) fn begin_windowed256(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        host_remaining: usize,
    ) -> Result<Self> {
        Self::begin_bounded(
            session,
            binding,
            tokens,
            known_next,
            host_remaining.min(512 * 1024 * 1024),
            true,
        )
    }
    fn begin_bounded(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        host_remaining: usize,
        windowed: bool,
    ) -> Result<Self> {
        let limit = if windowed { 256 } else { 64 };
        let origin = session.target_origin()?;
        if !session.binding.matches(&binding.identity())
            || session.layer_count != 48
            || tokens.is_empty()
            || tokens.len() > limit
        {
            return Err(Error::InvalidDimension);
        }
        let end = session
            .next_position
            .checked_add(tokens.len() as u64)
            .ok_or(Error::Overflow)?;
        let context_bound = Dimension::new(u64::from(binding.input_constants().context_length()))?;
        if end >= u64::from(context_bound.get()) || end >= crate::qwen_forward::contract::serving_cells() {
            return Err(Error::InvalidPosition);
        }
        let vocab = Dimension::new(248320)?;
        for token in tokens.iter().copied().chain(known_next) {
            if token != TokenId::new(u64::from(token.get()), vocab)? {
                return Err(Error::InvalidToken);
            }
        }
        let charge = if windowed {
            host_charge_bounded(tokens.len(), end, 256)?
        } else {
            host_charge(tokens.len(), end)?
        };
        if charge > host_remaining {
            return Err(Error::InputAllocation);
        }
        let context = session.mtp_context()?;
        if context
            .allocated_bytes()
            .checked_add(128 * 1024 * 1024)
            .is_none_or(|n| n > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(tokens.len())
            .map_err(|_| Error::InputAllocation)?;
        let mut witnesses = Vec::new();
        witnesses
            .try_reserve_exact(tokens.len())
            .map_err(|_| Error::InputAllocation)?;
        let mut predecessors = session.predecessors;
        for (index, token) in tokens.iter().copied().enumerate() {
            let position = Position::new(session.next_position + index as u64, context_bound)?;
            rows.push(Row {
                token,
                position,
                predecessors,
                input: None,
                completed: 0,
            });
            predecessors = [
                predecessors[1],
                i32::try_from(token.get()).map_err(|_| Error::InvalidToken)?,
            ];
        }
        Ok(Self {
            verification: None,
            next_ple: session.ple_state.clone(),
            next_gdn: session.gdn_states.clone(),
            gdn_chunk: None,
            next_qsa: session.qsa_states.clone(),
            session,
            origin,
            chunk: Rc::new(()),
            rows,
            witnesses,
            next_layer: 0,
            next_row: 0,
            batch_layer: None,
            batch_rows: Vec::new(),
            batch_completed: 0,
            attention_layer: None,
            attention_next: 0,
            attention_sources: Vec::new(),
            attention_authorized: None,
            known_next,
            output: None,
            finished: false,
            aborted: false,
            end,
            windowed,
            micro_cursor: 0,
            active_micro: None,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_micro_width: 64,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_window_journal: Vec::new(),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_partial_words: 0,
        })
    }
    fn check(&self) -> Result<()> {
        self.origin.validate(self.session)?;
        if self.aborted {
            return Err(Error::Unsupported(Stage::Session));
        }
        Ok(())
    }
    /// Phase belongs to this live transaction's actual verification journal.
    /// Row count, window width and caller policy cannot mint this distinction.
    pub(in crate::qwen_forward) fn is_mtp_verification(&self) -> Result<bool> {
        self.check()?;
        Ok(self.verification.is_some())
    }
    fn phase_span(&self) -> Result<(usize, usize)> {
        self.check()?;
        if !self.windowed {
            return Ok((0, self.rows.len()));
        }
        let active = self.active_micro.as_ref().ok_or(Error::IdentityMismatch)?;
        if active.layer.get() != self.next_layer
            || active.first != self.micro_cursor
            || active.end <= active.first
            || active.end - active.first > 64
            || active.end > self.rows.len()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((active.first, active.end))
    }
    fn window_proof(&self) -> Option<Rc<()>> {
        self.active_micro.as_ref().map(|a| Rc::clone(&a.proof))
    }
    fn validate_window_proof(&self, proof: &Option<Rc<()>>) -> Result<()> {
        self.phase_span()?;
        match (self.active_micro.as_ref(), proof) {
            (None, None) if !self.windowed => Ok(()),
            (Some(active), Some(proof)) if Rc::ptr_eq(&active.proof, proof) => Ok(()),
            _ => Err(Error::IdentityMismatch),
        }
    }
    /// Closed adapters receive a local kernel column, then obtain its actual
    /// global row from the current transaction's active range.
    pub(in crate::qwen_forward) fn micro_row_index(&self, local: usize) -> Result<usize> {
        let (first, end) = self.phase_span()?;
        let index = first.checked_add(local).ok_or(Error::Overflow)?;
        if index >= end {
            return Err(Error::IdentityMismatch);
        }
        Ok(index)
    }
    pub(in crate::qwen_forward) fn micro_len(&self) -> Result<usize> {
        let (first, end) = self.phase_span()?;
        Ok(end - first)
    }
    pub(in crate::qwen_forward) fn warm_row_limit(&self) -> usize {
        if self.windowed { 256 } else { 64 }
    }
    pub(in crate::qwen_forward) fn open_micro_window(
        &mut self,
        layer: LayerId,
    ) -> Result<ChunkMicroWindow> {
        self.check()?;
        if self
            .gdn_chunk
            .as_ref()
            .is_some_and(|journal| journal.start.0.layer != layer)
        {
            return Err(Error::IdentityMismatch);
        }
        if !self.windowed
            || self.finished
            || self.active_micro.is_some()
            || self.next_layer != layer.get()
            || layer.get() >= 48
            || self.micro_cursor >= self.rows.len()
            || self.next_row != self.micro_cursor
            || self.attention_next != self.micro_cursor
            || self.batch_layer.is_some()
            || self.attention_layer.is_some()
            || !self.batch_rows.is_empty()
            || !self.attention_sources.is_empty()
            || self.attention_authorized.is_some()
            || self.rows.iter().any(|r| r.input.is_none())
        {
            return Err(Error::IdentityMismatch);
        }
        let first = self.micro_cursor;
        let width = 64;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let width = self.test_micro_width;
        if !(1..=64).contains(&width) {
            return Err(Error::IdentityMismatch);
        }
        let end = first
            .checked_add(width)
            .ok_or(Error::Overflow)?
            .min(self.rows.len());
        if self.rows[first..end]
            .iter()
            .any(|r| r.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let proof = Rc::new(());
        self.active_micro = Some(ActiveMicroWindow {
            proof: Rc::clone(&proof),
            layer,
            first,
            end,
        });
        Ok(ChunkMicroWindow {
            chunk: Rc::clone(&self.chunk),
            proof,
            layer,
            first,
            end,
        })
    }
    /// Consumes the exact minted capability; no next range can open early.
    pub(in crate::qwen_forward) fn close_micro_window(
        &mut self,
        window: ChunkMicroWindow,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        let active = self.active_micro.as_ref().ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &window.chunk)
            || !Rc::ptr_eq(&active.proof, &window.proof)
            || window.first != first
            || window.end != end
            || window.layer != active.layer
            || self.next_row != end
            || self.attention_next != end
            || self.batch_layer.is_some()
            || self.attention_layer.is_some()
            || !self.batch_rows.is_empty()
            || !self.attention_sources.is_empty()
            || self.attention_authorized.is_some()
            || self.rows[first..end]
                .iter()
                .any(|r| r.completed != self.next_layer + 1)
        {
            return Err(Error::IdentityMismatch);
        }
        if let Some(journal) = &self.gdn_chunk
            && (journal.start.0.layer != window.layer || journal.accepted != end)
        {
            self.aborted = true;
            return Err(Error::IdentityMismatch);
        }
        // Validate the all-outer barrier before changing any phase cursor.
        if end == self.rows.len() && self.rows.iter().any(|r| r.completed != self.next_layer + 1) {
            self.aborted = true;
            return Err(Error::IdentityMismatch);
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.test_window_journal
                .try_reserve(1)
                .map_err(|_| Error::InputAllocation)?;
            // The tuple is observed only after genuine finite completion and
            // all capability checks, before the infallible cursor transition.
            self.test_window_journal.push((self.next_layer, first, end));
        }
        self.active_micro = None;
        self.micro_cursor = end;
        if end == self.rows.len() {
            self.next_layer += 1;
            self.micro_cursor = 0;
            self.next_row = 0;
            self.attention_next = 0;
        }
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_use_micro2(&mut self) -> Result<()> {
        self.check()?;
        if !self.windowed
            || self.len() != 4
            || self.next_layer != 0
            || self.next_row != 0
            || self.active_micro.is_some()
            || self.rows.iter().any(|r| r.input.is_some())
        {
            return Err(Error::IdentityMismatch);
        }
        self.test_micro_width = 2;
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_window_journal(&self) -> &[(u32, usize, usize)] {
        &self.test_window_journal
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_observe_first_layer(
        &mut self,
        residuals: &[Option<InjectedResidual>],
    ) -> Result<()> {
        self.check()?;
        if !self.windowed
            || self.next_layer != 1
            || self.next_row != 0
            || self.finished
            || !self.witnesses.is_empty()
            || self.active_micro.is_some()
            || residuals.len() != self.len()
            || self.rows.iter().any(|r| r.completed != 1)
        {
            return Err(Error::IdentityMismatch);
        }
        let layer = LayerId::new(0, Dimension::new(48)?)?;
        let mut words = 0usize;
        for (index, residual) in residuals.iter().enumerate() {
            let residual = residual.as_ref().ok_or(Error::IdentityMismatch)?;
            residual.validate_origin(&self.session.binding, GrRole::Ffn(0))?;
            let (token, position) = self.row_ids(index)?;
            residual.identity().validate(token, position, layer)?;
            if residual.streams().len() != 10240
                || residual.streams().iter().any(|v| !v.is_finite())
            {
                return Err(Error::NonFinite);
            }
            words = words
                .checked_add(residual.streams().len())
                .ok_or(Error::Overflow)?;
        }
        let end = Position::new(self.end, crate::qwen_forward::contract::position_dimension())?;
        if self.session.gdn_layers[0] {
            self.next_gdn[0]
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .validate(&self.session.binding, &self.session.gdn_owner, layer, end)?;
        } else if self.session.qsa_layers[0] {
            self.next_qsa[0]
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .validate(&self.session.binding, &self.session.qsa_owner, layer, end)?;
        } else {
            return Err(Error::InvalidLayer);
        }
        self.test_partial_words = words;
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_partial_words(&self) -> usize {
        self.test_partial_words
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_publication_preflight_refused(&self) -> bool {
        matches!(
            self.validate_publish(),
            Err(Error::Unsupported(Stage::Executor))
        )
    }
    pub(in crate::qwen_forward) fn context(&self) -> Result<&Context<'driver>> {
        self.check()?;
        self.session.mtp_context()
    }
    /// The genuine rolling state at this prompt micro's first causal row.
    /// Store an actual initial empty owner once; later validation compares the
    /// same Rc state, not a reconstructed position or a batch's final state.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prompt_qsa_prior(&mut self, layer: LayerId) -> Result<QsaIndexPrior> {
        let (first, end) = self.phase_span()?;
        let slot = layer.get() as usize;
        if slot >= STATE_CAPACITY || !self.session.qsa_layers[slot]
            || self.next_layer != layer.get() || self.next_row != first
            || self.attention_layer != Some(layer) || self.attention_next != end
            || self.batch_layer.is_some() || self.attention_authorized.is_some()
        { return Err(Error::IdentityMismatch); }
        let position = self.rows.get(first).ok_or(Error::InvalidPosition)?.position;
        if self.next_qsa[slot].is_none() {
            if position.get() != 0 { return Err(Error::IdentityMismatch); }
            self.next_qsa[slot] = Some(QsaIndexPrior::empty(
                self.session.binding.clone(), &self.session.qsa_owner, layer,
            )?);
        }
        let prior = self.next_qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, position)?;
        Ok(prior.clone())
    }
    /// Bind the initial canonical INT8 state to the actual model-owned KV bank.
    /// Existing FP16 state cannot be relabeled after a mode switch.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prompt_native_qsa_prior(
        &mut self, layer: LayerId, kv: &leleka_cuda_driver::QsaPromptKv<'_>,
    ) -> Result<QsaIndexPrior> {
        let (first, end) = self.phase_span()?;
        let slot = layer.get() as usize;
        if slot >= STATE_CAPACITY || !self.session.qsa_layers[slot]
            || self.next_layer != layer.get() || self.next_row != first
            || self.attention_layer != Some(layer) || self.attention_next != end
            || self.batch_layer.is_some() || self.attention_authorized.is_some()
        { return Err(Error::IdentityMismatch); }
        kv.validate_context(self.session.mtp_context()?).map_err(super::super::qsa_index::driver_error)?;
        let position = self.rows.get(first).ok_or(Error::InvalidPosition)?.position;
        if self.next_qsa[slot].is_none() {
            if position.get() != 0 { return Err(Error::IdentityMismatch); }
            self.next_qsa[slot] = Some(QsaIndexPrior::empty_native(
                self.session.binding.clone(), &self.session.qsa_owner, layer, kv,
            )?);
        }
        let prior = self.next_qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, position)?;
        prior.native_snapshot(kv)?;
        Ok(prior.clone())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn validate_prompt_qsa_prior(
        &self, layer: LayerId, prior: &QsaIndexPrior,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        let slot = layer.get() as usize;
        if slot >= STATE_CAPACITY || !self.session.qsa_layers[slot]
            || self.next_layer != layer.get() || self.next_row != first
            || self.attention_layer != Some(layer) || self.attention_next != end
            || self.batch_layer.is_some() || self.attention_authorized.is_some()
            || self.next_qsa[slot].as_ref().is_none_or(|actual| !actual.same_state(prior))
        { return Err(Error::IdentityMismatch); }
        let position = self.rows.get(first).ok_or(Error::InvalidPosition)?.position;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, position)
    }
    pub(in crate::qwen_forward) fn original_session(&self) -> Result<&QwenSession<'driver>> {
        self.check()?;
        Ok(self.session)
    }
    pub(in crate::qwen_forward) fn rows(&self) -> &[ChunkRowResidual] {
        &self.witnesses
    }
    pub(in crate::qwen_forward) fn start_position(&self) -> u64 {
        self.session.next_position
    }
    pub(in crate::qwen_forward) fn end_position(&self) -> u64 {
        self.end
    }
    pub(in crate::qwen_forward) fn with_mtp_row(
        &mut self,
        witness: &ChunkRowResidual,
        execute: impl FnOnce(
            &mut QwenSession<'driver>,
            Position,
            TokenId,
            &[f32],
            TargetStepOrigin,
        ) -> Result<()>,
    ) -> Result<()> {
        let (_, position, next, streams) = self.validate_row(witness)?;
        let next = next.ok_or(Error::Unsupported(Stage::Executor))?;
        let origin = self.origin.clone();
        let result = execute(self.session, position, next, streams, origin);
        if let Err(error) = result {
            self.session.note_mtp_failure(&error);
            self.aborted = true;
            return Err(error);
        }
        self.validate_row(witness)?;
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate_row<'a>(
        &self,
        witness: &'a ChunkRowResidual,
    ) -> Result<(TokenId, Position, Option<TokenId>, &'a [f32])> {
        self.check()?;
        if self.gdn_chunk.is_some()
            || !self.finished
            || !witness.binding.matches(&self.session.binding)
            || !Rc::ptr_eq(&witness.chunk, &self.chunk)
            || !witness.origin.same_prefix(&self.origin)
        {
            return Err(Error::IdentityMismatch);
        }
        witness.origin.validate(self.session)?;
        let index = usize::try_from(
            witness
                .position
                .get()
                .checked_sub(self.session.next_position)
                .ok_or(Error::InvalidPosition)?,
        )
        .map_err(|_| Error::Overflow)?;
        let row = self.rows.get(index).ok_or(Error::InvalidPosition)?;
        let expected_next = self
            .rows
            .get(index + 1)
            .map(|r| r.token)
            .or(self.known_next);
        if row.token != witness.token
            || row.position != witness.position
            || row.completed != 48
            || witness.known_next != expected_next
            || witness.streams.len() != 10240
            || witness.streams.iter().any(|v| !v.is_finite())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((
            witness.token,
            witness.position,
            witness.known_next,
            witness.streams.as_ref(),
        ))
    }
    pub(in crate::qwen_forward) fn row_ids(&self, index: usize) -> Result<(TokenId, Position)> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::InvalidPosition)?;
        Ok((row.token, row.position))
    }
    pub(in crate::qwen_forward) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(in crate::qwen_forward) fn begin_gdn_chunk(
        &mut self,
        layer: LayerId,
    ) -> Result<GdnChunkStart> {
        self.check()?;
        let slot = layer.get() as usize;
        if !self.windowed
            || self.gdn_chunk.is_some()
            || self.active_micro.is_some()
            || self.next_layer != layer.get()
            || self.next_row != 0
            || self.micro_cursor != 0
            || slot >= 48
            || !self.session.gdn_layers[slot]
            || self.rows.iter().any(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let first = self.rows.first().ok_or(Error::InvalidPosition)?.position;
        let prior = match &self.next_gdn[slot] {
            Some(prior) => prior.clone(),
            None if first.get() == 0 => {
                GdnPrior::zero(self.session.binding.clone(), &self.session.gdn_owner, layer)?
            }
            None => return Err(Error::IdentityMismatch),
        };
        prior.validate(&self.session.binding, &self.session.gdn_owner, layer, first)?;
        let start = GdnChunkStart(Rc::new(GdnChunkAnchor {
            binding: self.session.binding.clone(),
            chunk: self.chunk.clone(),
            prior,
            layer,
            first,
            end: self.end,
            count: self.rows.len(),
        }));
        start.validate_binding(&self.session.binding)?;
        self.gdn_chunk = Some(GdnChunkJournal {
            start: start.clone(),
            accepted: 0,
        });
        Ok(start)
    }
    pub(in crate::qwen_forward) fn finish_gdn_chunk<'ctx>(
        &mut self,
        owner: super::super::gdn::chunk_device::GdnChunkDevice<'ctx>,
        binding: &ModelBinding,
        cache: &super::super::dense_weight_cache::DenseWeightCache<'ctx>,
    ) -> Result<()> {
        self.check()?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        let layer = journal.start.0.layer;
        if !Rc::ptr_eq(&self.chunk, &journal.start.0.chunk)
            || self.active_micro.is_some()
            || self.micro_cursor != 0
            || self.next_row != 0
            || self.next_layer != layer.get() + 1
            || journal.accepted != self.rows.len()
            || self.batch_layer.is_some()
            || self.attention_layer.is_some()
            || self.attention_authorized.is_some()
            || self.rows.iter().any(|row| row.completed != layer.get() + 1)
        {
            self.aborted = true;
            return Err(Error::IdentityMismatch);
        }
        let seal = GdnChunkSeal {
            start: journal.start.clone(),
        };
        if owner.is_verification() {
            let result=owner.finish_verification(seal,binding,cache);
            if let Err(error)=&result{self.session.note_mtp_failure(error);self.aborted=true;}
            result?;self.gdn_chunk=None;return Ok(());
        }
        let result = owner.finish(seal, binding, cache).and_then(|prior| {
            prior.validate(
                &self.session.binding,
                &self.session.gdn_owner,
                layer,
                Position::new(self.end, crate::qwen_forward::contract::position_dimension())?,
            )?;
            Ok(prior)
        });
        match result {
            Ok(prior) => {
                self.next_gdn[layer.get() as usize] = Some(prior);
                self.gdn_chunk = None;
                Ok(())
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    // Ephemeral, private stage view: shares real binding/Context/state owners,
    // never publishes or mints a TargetStepOrigin. Its unused layer states
    // may have different positions; only the current causal layer is consumed.
    fn stage_view(&self, index: usize) -> Result<QwenSession<'driver>> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::InvalidPosition)?;
        Ok(QwenSession {
            binding: self.session.binding.clone(),
            owner: Rc::clone(&self.session.owner),
            owner_thread: self.session.owner_thread,
            predecessors: row.predecessors,
            next_position: row.position.get(),
            cuda: self.session.cuda.clone(),
            checkpoint_generation: self.session.checkpoint_generation,
            cuda_failed: false,
            layer_count: self.session.layer_count,
            ple_required: self.session.ple_required,
            ple_owner: self.session.ple_owner.clone(),
            ple_state: self.next_ple.clone(),
            gdn_layers: self.session.gdn_layers,
            gdn_owner: self.session.gdn_owner.clone(),
            gdn_states: self.next_gdn.clone(),
            qsa_layers: self.session.qsa_layers,
            qsa_owner: self.session.qsa_owner.clone(),
            qsa_states: self.next_qsa.clone(),
            state_lag: None,
            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
            resident_qsa_states:self.session.resident_qsa_states.clone(),
        })
    }
    pub(in crate::qwen_forward) fn input(
        &mut self,
        index: usize,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<InputReady>,
    ) -> Result<()> {
        if self.next_layer != 0
            || self.next_row != 0
            || self.rows.get(index).is_none_or(|r| r.input.is_some())
        {
            return Err(Error::IdentityMismatch);
        }
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let mut step = view.begin(row.token, row.position)?;
        let result = execute(&mut step).and_then(|input| step.stage_input(input));
        match result {
            Ok(input) => {
                self.rows[index].input = Some(input);
                Ok(())
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    /// Read immutable PLE inputs from the actual current layer-one window.
    /// This grants no pending history and advances no causal cursor. The
    /// batch producer still has to complete; chronological consumption below
    /// validates each pending history against the genuine rolling prior.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_ple_micro_inputs<T>(
        &mut self,
        layer: LayerId,
        mut prepare: impl FnMut(usize, &QwenStepTxn<'_, 'driver>) -> Result<T>,
    ) -> Result<(PlePrior, Vec<T>)> {
        let (first, end) = self.phase_span()?;
        if layer.get() != 1 || self.next_layer != 1
            || self.next_row != first || self.attention_next != first
            || self.batch_layer.is_some() || self.attention_layer.is_some()
            || self.device_gdn_lease()?.is_some()
            || !(1..=64).contains(&(end - first))
            || self.rows[first..end].iter().any(|row| row.completed != 1)
        {
            return Err(Error::IdentityMismatch);
        }
        let result = (|| {
            let prior = self.next_ple.clone().ok_or(Error::Unsupported(Stage::Input))?;
            if prior.next_position() != self.rows[first].position.get() {
                return Err(Error::IdentityMismatch);
            }
            let mut inputs = Vec::new();
            inputs.try_reserve_exact(end-first).map_err(|_| Error::InputAllocation)?;
            for index in first..end {
                let mut view = self.stage_view(index)?;
                let row = &self.rows[index];
                let mut step = view.begin(row.token, row.position)?;
                step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
                step.completed_layers = row.completed;
                if index == first { step.validate_ple_prior(&prior)?; }
                inputs.push(prepare(index, &step)?);
            }
            Ok((prior, inputs))
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    /// Prepare one genuine micro-window chronologically, then complete its GR
    /// reads as one device batch. PLE remains causal: each real pending history
    /// is admitted before preparing the following position. None of the GR row
    /// capabilities is published until the entire actual batch has completed.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn read_attention_micro(
        &mut self,
        layer: LayerId,
        mut prepare: impl FnMut(
            usize,
            &mut QwenStepTxn<'_, 'driver>,
        ) -> Result<super::super::gr::GrMicroInput>,
        execute: impl FnOnce(
            Vec<super::super::gr::GrMicroInput>,
        ) -> Result<Vec<super::super::gr::DetachedGrRead>>,
    ) -> Result<Vec<ChunkAttentionRow>> {
        let (first, end) = self.phase_span()?;
        if layer.get() != self.next_layer
            || layer.get() >= 48
            || self.next_row != first
            || self.attention_next != first
            || self.batch_layer.is_some()
            || self.attention_layer.is_some_and(|old| old != layer)
            || !(1..=64).contains(&(end - first))
            || self.rows[first..end]
                .iter()
                .any(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let result = (|| {
            if self.attention_layer.is_none() {
                self.attention_sources
                    .try_reserve_exact(self.rows.len())
                    .map_err(|_| Error::InputAllocation)?;
                self.attention_sources.resize_with(self.rows.len(), || None);
                self.attention_layer = Some(layer);
            }
            if self.attention_sources.len() != self.rows.len()
                || self.attention_sources[first..end].iter().any(Option::is_some)
            {
                return Err(Error::IdentityMismatch);
            }
            let mut inputs = Vec::new();
            inputs
                .try_reserve_exact(end - first)
                .map_err(|_| Error::InputAllocation)?;
            for index in first..end {
                if self.attention_next != index {
                    return Err(Error::IdentityMismatch);
                }
                let mut view = self.stage_view(index)?;
                let row = &self.rows[index];
                let token = row.token;
                let position = row.position;
                let mut step = view.begin(token, position)?;
                step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
                step.completed_layers = row.completed;
                let input = prepare(index, &mut step)?;
                input.validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
                input.identity().validate(token, position, layer)?;
                if layer.get() == 1 && self.session.ple_required {
                    let next = step
                        .ple_pending
                        .take()
                        .ok_or(Error::Unsupported(Stage::Input))?
                        .into_prior();
                    if next.next_position() != position.get() + 1 {
                        return Err(Error::IdentityMismatch);
                    }
                    self.next_ple = Some(next);
                    self.record_verification_ple(index, position)?;
                } else if step.ple_pending.is_some() {
                    return Err(Error::IdentityMismatch);
                }
                if step.gdn_pending.iter().any(Option::is_some)
                    || step.qsa_pending.iter().any(Option::is_some)
                {
                    return Err(Error::IdentityMismatch);
                }
                inputs.push(input);
                self.attention_next += 1;
            }
            let reads = execute(inputs)?;
            if reads.len() != end - first || self.attention_next != end {
                return Err(Error::IdentityMismatch);
            }
            // Validate every completed producer before publishing even the
            // first row. Token/position/role come from this actual transaction.
            for (row, read) in self.rows[first..end].iter().zip(&reads) {
                read.ready()
                    .validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
                read.ready().identity().validate(row.token, row.position, layer)?;
            }
            let mut completed = Vec::new();
            completed
                .try_reserve_exact(reads.len())
                .map_err(|_| Error::InputAllocation)?;
            for (index, read) in (first..end).zip(reads) {
                let proof = Rc::new(());
                let read = Rc::new(read);
                self.attention_sources[index] = Some(AttentionSource {
                    proof: Rc::clone(&proof),
                    read: Rc::clone(&read),
                });
                completed.push(ChunkAttentionRow {
                    chunk: Rc::clone(&self.chunk),
                    proof,
                    index,
                    layer,
                    read,
                    window: self.window_proof(),
                });
            }
            Ok(completed)
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    pub(in crate::qwen_forward) fn read_attention_column(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<super::super::gr::DetachedGrRead>,
    ) -> Result<ChunkAttentionRow> {
        let (first, end) = self.phase_span()?;
        if layer.get() != self.next_layer
            || layer.get() >= 48
            || self.next_row != first
            || index < first
            || index >= end
            || self.batch_layer.is_some()
            || index != self.attention_next
            || self.attention_layer.is_some_and(|old| old != layer)
            || self
                .rows
                .get(index)
                .is_none_or(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        if self.attention_layer.is_none() {
            self.attention_sources
                .try_reserve_exact(self.rows.len())
                .map_err(|_| Error::InputAllocation)?;
            self.attention_sources.resize_with(self.rows.len(), || None);
            self.attention_layer = Some(layer);
        }
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let position = row.position;
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        let result = execute(&mut step).and_then(|read| {
            read.ready()
                .validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
            read.ready()
                .identity()
                .validate(step.token(), position, layer)?;
            if layer.get() == 1 && self.session.ple_required {
                let next = step
                    .ple_pending
                    .take()
                    .ok_or(Error::Unsupported(Stage::Input))?
                    .into_prior();
                if next.next_position() != position.get() + 1 {
                    return Err(Error::IdentityMismatch);
                }
                self.next_ple = Some(next);
                self.record_verification_ple(index, position)?;
            } else if step.ple_pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
            if step.gdn_pending.iter().any(Option::is_some)
                || step.qsa_pending.iter().any(Option::is_some)
            {
                return Err(Error::IdentityMismatch);
            }
            Ok(read)
        });
        match result {
            Ok(read) => {
                let proof = Rc::new(());
                let read = Rc::new(read);
                self.attention_sources[index] = Some(AttentionSource {
                    proof: Rc::clone(&proof),
                    read: Rc::clone(&read),
                });
                self.attention_next += 1;
                Ok(ChunkAttentionRow {
                    chunk: Rc::clone(&self.chunk),
                    proof,
                    index,
                    layer,
                    read,
                    window: self.window_proof(),
                })
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    pub(in crate::qwen_forward) fn validate_attention_input(
        &self,
        index: usize,
        layer: LayerId,
        ready: &super::super::gr::ResidualReady,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        if index < first
            || index >= end
            || self.attention_layer != Some(layer)
            || self.attention_next != end
        {
            return Err(Error::IdentityMismatch);
        }
        let source = self
            .attention_sources
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if !std::ptr::eq(source.read.ready(), ready) {
            return Err(Error::IdentityMismatch);
        }
        ready.validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
        let (token, position) = self.row_ids(index)?;
        ready.identity().validate(token, position, layer)
    }
    pub(in crate::qwen_forward) fn validate_attention_column(
        &self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
    ) -> Result<()> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention_sources[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &read.chunk)
            || !Rc::ptr_eq(&source.proof, &read.proof)
            || !Rc::ptr_eq(&source.read, &read.read)
            || read.index != index
            || read.layer != layer
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn prepare_attention_layer_batch<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::gr::DetachedGrRead,
        ) -> Result<T>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention_sources[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &read.chunk)
            || !Rc::ptr_eq(&source.proof, &read.proof)
            || !Rc::ptr_eq(&source.read, &read.read)
            || read.index != index
            || read.layer != layer
            || self.attention_authorized.is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        self.attention_authorized = Some(index);
        let result = self.prepare_layer_batch(index, layer, |step| execute(step, &read.read));
        self.attention_authorized = None;
        if result.is_ok() {
            self.attention_sources[index] = None;
        }
        result
    }
    pub(in crate::qwen_forward) fn prepare_attention_ffn(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::gr::DetachedGrRead,
        ) -> Result<super::super::moe_expert::PreparedMoeRow>,
    ) -> Result<ChunkFfnRow> {
        let (row, proof) = self.prepare_attention_layer_batch(index, layer, read, execute)?;
        row.validate(
            &self.session.binding,
            self.rows[index].token,
            self.rows[index].position,
            layer,
        )?;
        Ok(ChunkFfnRow { proof, row })
    }
    pub(in crate::qwen_forward) fn prepare_attention_ffn_device_gdn(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::gr::DetachedGrRead,
            GdnChunkRow,
        ) -> Result<(
            super::super::moe_expert::PreparedMoeRow,
            super::super::gdn::chunk_device::ChunkEdge,
        )>,
    ) -> Result<ChunkFfnRow> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention_sources[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &read.chunk)
            || !Rc::ptr_eq(&source.proof, &read.proof)
            || !Rc::ptr_eq(&source.read, &read.read)
            || read.index != index
            || read.layer != layer
            || self.attention_authorized.is_some()
            || journal.accepted != index
        {
            return Err(Error::IdentityMismatch);
        }
        let actual = &self.rows[index];
        let row = GdnChunkRow {
            start: journal.start.clone(),
            index,
            identity: TokenLayer::new(actual.token, actual.position, layer),
            proof: source.proof.clone(),
            window: read.window.clone(),
            key: Rc::new(()),
        };
        row.validate(&journal.start, index, &self.session.binding)?;
        self.attention_authorized = Some(index);
        let result = self.prepare_layer_batch_internal(index, layer, |step| {
            execute(step, &read.read, row).map(|(v, e)| (v, Some(e)))
        });
        self.attention_authorized = None;
        let (row, proof) = result?;
        self.attention_sources[index] = None;
        row.validate(
            &self.session.binding,
            self.rows[index].token,
            self.rows[index].position,
            layer,
        )?;
        Ok(ChunkFfnRow { proof, row })
    }
    /// The device attention edge is genuine, but independent FFN GR reads may
    /// be completed after collecting all causal attention rows of this window.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_attention_device_gdn<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::gr::DetachedGrRead,
            GdnChunkRow,
        ) -> Result<(T, super::super::gdn::chunk_device::ChunkEdge)>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention_sources[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &read.chunk)
            || !Rc::ptr_eq(&source.proof, &read.proof)
            || !Rc::ptr_eq(&source.read, &read.read)
            || read.index != index
            || read.layer != layer
            || self.attention_authorized.is_some()
            || journal.accepted != index
        {
            return Err(Error::IdentityMismatch);
        }
        let actual = &self.rows[index];
        let row = GdnChunkRow {
            start: journal.start.clone(),
            index,
            identity: TokenLayer::new(actual.token, actual.position, layer),
            proof: source.proof.clone(),
            window: read.window.clone(),
            key: Rc::new(()),
        };
        row.validate(&journal.start, index, &self.session.binding)?;
        self.attention_authorized = Some(index);
        let result = self.prepare_layer_batch_internal(index, layer, |step| {
            execute(step, &read.read, row).map(|(value, edge)| (value, Some(edge)))
        });
        self.attention_authorized = None;
        if result.is_ok() {
            self.attention_sources[index] = None;
        }
        result
    }

    /// Complete the actual whole prompt GDN window before advancing any row
    /// edge. Only genuine per-row products/edges of that completed batch may
    /// then enter the ordinary current-transaction journal and GR producer.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_attention_micro_gdn<T, R>(
        &mut self,
        layer: LayerId,
        attention: &[ChunkAttentionRow],
        execute: impl FnOnce(&GdnChunkMicro, &Context<'driver>) -> Result<Vec<R>>,
        mut consume: impl FnMut(
            usize, &mut QwenStepTxn<'_, 'driver>,
            &super::super::gr::DetachedGrRead, R,
        ) -> Result<(T, super::super::gdn::chunk_device::ChunkEdge)>,
    ) -> Result<Vec<(T, PreparedLayerRow)>> {
        let (first, end) = self.phase_span()?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        if self.device_gdn_lease()?.is_some()
            || self.next_layer != layer.get()
            || self.next_row != first
            || self.attention_next != end
            || self.batch_layer.is_some()
            || self.attention_layer != Some(layer)
            || self.attention_authorized.is_some()
            || journal.accepted != first
            || attention.len() != end - first
            || !(1..=64).contains(&attention.len())
        {
            return Err(Error::IdentityMismatch);
        }
        let mut micro = GdnChunkMicro {
            start: journal.start.clone(), first, rows: Vec::new(), reads: Vec::new(),
        };
        micro.rows.try_reserve_exact(attention.len()).map_err(|_| Error::InputAllocation)?;
        micro.reads.try_reserve_exact(attention.len()).map_err(|_| Error::InputAllocation)?;
        for (local, read) in attention.iter().enumerate() {
            let index = first + local;
            self.validate_attention_column(index, layer, read)?;
            let actual = &self.rows[index];
            micro.rows.push(GdnChunkRow {
                start: micro.start.clone(), index,
                identity: TokenLayer::new(actual.token, actual.position, layer),
                proof: Rc::clone(&read.proof), window: read.window.clone(), key: Rc::new(()),
            });
            micro.reads.push(Rc::clone(&read.read));
        }
        micro.validate(&micro.start, first, &self.session.binding)?;
        let result = (|| {
            let products = execute(&micro, self.session.mtp_context()?)?;
            if products.len() != attention.len() {
                return Err(Error::IdentityMismatch);
            }
            let mut completed = Vec::new();
            completed.try_reserve_exact(products.len()).map_err(|_| Error::InputAllocation)?;
            for (local, (read, product)) in attention.iter().zip(products).enumerate() {
                let index = first + local;
                self.validate_attention_column(index, layer, read)?;
                if self.gdn_chunk.as_ref().is_none_or(|journal| journal.accepted != index) {
                    return Err(Error::IdentityMismatch);
                }
                self.attention_authorized = Some(index);
                let prepared = self.prepare_layer_batch_internal(index, layer, |step| {
                    consume(local, step, &read.read, product)
                        .map(|(value, edge)| (value, Some(edge)))
                });
                self.attention_authorized = None;
                completed.push(prepared?);
                self.attention_sources[index] = None;
            }
            Ok(completed)
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }

    /// Validate a completed causal row against the actual read it registered.
    /// The source has already left attention_sources, so the unique live
    /// prepared-row proof carries its original Rc into the later Out batch.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn validate_prepared_attention_input(
        &self, proof: &PreparedLayerRow,
        input: &super::super::gr::ResidualReady,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        if proof.index < first || proof.index >= end
            || self.batch_layer != Some(proof.layer)
            || self.next_layer != proof.layer.get() || self.next_row != end
            || self.batch_completed != first
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || self.batch_rows.get(proof.index).and_then(Option::as_ref)
                .is_none_or(|stored| !Rc::ptr_eq(stored, &proof.proof))
        { return Err(Error::IdentityMismatch); }
        let source = proof.attention_source.as_ref().ok_or(Error::IdentityMismatch)?;
        if !std::ptr::eq(source.ready(), input) {
            return Err(Error::IdentityMismatch);
        }
        let actual = self.rows.get(proof.index).ok_or(Error::IdentityMismatch)?;
        if actual.completed != proof.layer.get() { return Err(Error::IdentityMismatch); }
        input.validate_origin(&self.session.binding, GrRole::Attention(proof.layer.get()))?;
        input.identity().validate(actual.token, actual.position, proof.layer)
    }

    /// Enlist a fully completed Out row into GR using its real causal proof
    /// and current transaction, without advancing attention a second time.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_attention_output_after_causal<T>(
        &mut self, proof: &PreparedLayerRow, source: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>, &super::super::gr::DetachedGrRead,
        ) -> Result<T>,
    ) -> Result<T> {
        self.validate_prepared_attention_input(proof, source.ready())?;
        self.validate_window_proof(&source.window)?;
        if source.index != proof.index || source.layer != proof.layer
            || !Rc::ptr_eq(&self.chunk, &source.chunk)
            || proof.attention_source.as_ref()
                .is_none_or(|actual| !Rc::ptr_eq(actual, &source.read))
        { return Err(Error::IdentityMismatch); }
        let actual = &self.rows[proof.index];
        let token = actual.token;
        let position = actual.position;
        let result = (|| {
            let mut view = self.stage_view(proof.index)?;
            let mut step = view.begin(token, position)?;
            step.input = Some(actual.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
            step.completed_layers = actual.completed;
            let output = execute(&mut step, &source.read)?;
            if step.ple_pending.is_some()
                || step.gdn_pending.iter().any(Option::is_some)
                || step.qsa_pending.iter().any(Option::is_some)
            { return Err(Error::IdentityMismatch); }
            Ok(output)
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error); self.aborted = true;
        }
        result
    }

    /// Consume the actual prepared attention proof and completed FFN read;
    /// reopening a row for routing cannot advance its causal attention twice.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn validate_prepared_ffn_read(
        &self, proof: &PreparedLayerRow, read: &super::super::gr::DetachedGrRead,
    ) -> Result<super::super::contract::TokenLayer> {
        let (first, end) = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        if proof.index < first || proof.index >= end
            || self.batch_layer != Some(proof.layer)
            || self.next_layer != proof.layer.get() || self.next_row != end
            || self.batch_completed != first || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || self.batch_rows.get(proof.index).and_then(Option::as_ref)
                .is_none_or(|stored| !Rc::ptr_eq(stored, &proof.proof))
        { return Err(Error::IdentityMismatch); }
        let actual = &self.rows[proof.index];
        if actual.completed != proof.layer.get() { return Err(Error::IdentityMismatch); }
        read.ready().validate_origin(&self.session.binding, GrRole::Ffn(proof.layer.get()))?;
        let identity = read.ready().identity();
        identity.validate(actual.token, actual.position, proof.layer)?;
        Ok(identity)
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_ffn_after_attention(
        &mut self,
        proof: PreparedLayerRow,
        read: super::super::gr::DetachedGrRead,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            super::super::gr::DetachedGrRead,
        ) -> Result<super::super::moe_expert::PreparedMoeRow>,
    ) -> Result<ChunkFfnRow> {
        let (first, end) = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        if proof.index < first
            || proof.index >= end
            || self.batch_layer != Some(proof.layer)
            || self.next_layer != proof.layer.get()
            || self.next_row != end
            || self.batch_completed != first
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || self.batch_rows.get(proof.index).and_then(Option::as_ref)
                .is_none_or(|stored| !Rc::ptr_eq(stored, &proof.proof))
        {
            return Err(Error::IdentityMismatch);
        }
        let actual = &self.rows[proof.index];
        let token = actual.token;
        let position = actual.position;
        if actual.completed != proof.layer.get() {
            return Err(Error::IdentityMismatch);
        }
        read.ready().validate_origin(&self.session.binding, GrRole::Ffn(proof.layer.get()))?;
        read.ready().identity().validate(token, position, proof.layer)?;
        let result = (|| {
            let mut view = self.stage_view(proof.index)?;
            let mut step = view.begin(token, position)?;
            step.input = Some(actual.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
            step.completed_layers = actual.completed;
            let row = execute(&mut step, read)?;
            if step.ple_pending.is_some()
                || step.gdn_pending.iter().any(Option::is_some)
                || step.qsa_pending.iter().any(Option::is_some)
            {
                return Err(Error::IdentityMismatch);
            }
            row.validate(&self.session.binding, token, position, proof.layer)?;
            Ok(ChunkFfnRow { proof, row })
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    fn roll_device_gdn(
        &mut self,
        step: &QwenStepTxn<'_, 'driver>,
        index: usize,
        layer: LayerId,
        edge: super::super::gdn::chunk_device::ChunkEdge,
    ) -> Result<()> {
        if step.ple_pending.is_some()
            || step.gdn_pending.iter().any(Option::is_some)
            || step.qsa_pending.iter().any(Option::is_some)
            || self.attention_authorized != Some(index)
        {
            return Err(Error::IdentityMismatch);
        }
        let (row,verified) = edge.into_parts();
        self.validate_window_proof(&row.window)?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        row.validate(&journal.start, journal.accepted, &self.session.binding)?;
        let actual = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let source = self
            .attention_sources
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if row.index != index
            || row.identity != TokenLayer::new(actual.token, actual.position, layer)
            || !Rc::ptr_eq(&source.proof, &row.proof)
            || !Rc::ptr_eq(&self.chunk, &row.start.0.chunk)
        {
            return Err(Error::IdentityMismatch);
        }
        if let Some(proof)=verified {self.record_device_gdn(index,layer,proof)?;}
        else if self.device_gdn_lease()?.is_some(){return Err(Error::IdentityMismatch);}
        self.gdn_chunk
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .accepted += 1;
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate_ffn_row(
        &self,
        index: usize,
        layer: LayerId,
        row: &ChunkFfnRow,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        let proof = &row.proof;
        self.validate_window_proof(&proof.window)?;
        let stored = self
            .batch_rows
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if self.batch_layer != Some(layer)
            || index < first
            || index >= end
            || self.next_row != end
            || self.batch_completed != first
            || proof.index != index
            || proof.layer != layer
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || !Rc::ptr_eq(stored, &proof.proof)
        {
            return Err(Error::IdentityMismatch);
        }
        let (token, position) = self.row_ids(index)?;
        row.row
            .validate(&self.session.binding, token, position, layer)
    }
    pub(in crate::qwen_forward) fn prepare_ffn_injection(
        &mut self,
        index: usize,
        layer: LayerId,
        row: ChunkFfnRow,
        binding: &ModelBinding,
        expert: super::super::moe_expert::ExpertReady,
    ) -> Result<(super::super::gr::GrBatchRow, PreparedLayerRow)> {
        self.validate_ffn_row(index, layer, &row)?;
        expert.validate_origin(&self.session.binding)?;
        let (token, position) = self.row_ids(index)?;
        expert.identity().validate(token, position, layer)?;
        let mut view = self.stage_view(index)?;
        let mut step = view.begin(token, position)?;
        step.input = Some(
            self.rows[index]
                .input
                .clone()
                .ok_or(Error::Unsupported(Stage::Input))?,
        );
        step.completed_layers = self.rows[index].completed;
        let result = super::super::gr::GrStage::prepare_detached_batch_injection(
            binding,
            row.row.into_read(),
            expert.output(),
            expert.identity(),
            &mut step,
        );
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        Ok((result?, row.proof))
    }
    fn roll_actual_pending(
        &mut self,
        step: &mut QwenStepTxn<'_, 'driver>,
        layer: LayerId,
        position: Position,
    ) -> Result<()> {
        // Validate pending producers now, then release each previous rolling
        // state before another row executes this causal layer.
        let slot = layer.get() as usize;
        let next_position = position.get().checked_add(1).ok_or(Error::Overflow)?;
        if self.attention_layer == Some(layer) {
            let index = self.attention_authorized.ok_or(Error::IdentityMismatch)?;
            if self
                .attention_sources
                .get(index)
                .and_then(Option::as_ref)
                .is_none()
                || step.ple_pending.is_some()
            {
                return Err(Error::IdentityMismatch);
            }
        } else {
            if layer.get() == 1 && self.session.ple_required {
                let next = step
                    .ple_pending
                    .take()
                    .ok_or(Error::Unsupported(Stage::Input))?
                    .into_prior();
                if next.next_position() != next_position {
                    return Err(Error::IdentityMismatch);
                }
                self.next_ple = Some(next);
                self.record_verification_ple(self.next_row, position)?;
            } else if step.ple_pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        if self.session.gdn_layers[slot] {
            let next = step.gdn_pending[slot]
                .take()
                .ok_or(Error::Unsupported(Stage::Gdn))?
                .into_prior();
            if next.layer() != layer || next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            self.next_gdn[slot] = Some(next);
        } else if self.session.qsa_layers[slot] {
            let next = step.qsa_pending[slot]
                .take()
                .ok_or(Error::Unsupported(Stage::QsaIndex))?
                .into_prior();
            if next.layer() != layer || next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            self.next_qsa[slot] = Some(next);
        } else {
            return Err(Error::InvalidLayer);
        }
        self.record_verification_prior(self.next_row, layer, position)?;
        // No hidden noncurrent-layer candidate is admitted.
        if step.gdn_pending.iter().any(Option::is_some)
            || step.qsa_pending.iter().any(Option::is_some)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn layer(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<InjectedResidual>,
    ) -> Result<InjectedResidual> {
        self.check()?;
        if self.windowed || self.batch_layer.is_some() || self.attention_layer.is_some() {
            return Err(Error::IdentityMismatch);
        }
        if layer.get() != self.next_layer
            || index != self.next_row
            || layer.get() >= 48
            || self
                .rows
                .get(index)
                .is_none_or(|r| r.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        let result = execute(&mut step).and_then(|residual| {
            step.mark_layer_complete(&residual)?;
            let position = step.position();
            self.roll_actual_pending(&mut step, layer, position)?;
            Ok(residual)
        });
        match result {
            Ok(residual) => {
                self.rows[index].completed += 1;
                self.next_row += 1;
                if self.next_row == self.rows.len() {
                    self.next_row = 0;
                    self.next_layer += 1;
                }
                Ok(residual)
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    pub(in crate::qwen_forward) fn prepare_layer_batch<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<T>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.prepare_layer_batch_internal(index, layer, |step| {
            execute(step).map(|prepared| (prepared, None))
        })
    }
    fn prepare_layer_batch_internal<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
        ) -> Result<(T, Option<super::super::gdn::chunk_device::ChunkEdge>)>,
    ) -> Result<(T, PreparedLayerRow)> {
        let (first, end) = self.phase_span()?;
        if index < first || index >= end {
            return Err(Error::IdentityMismatch);
        }
        if (self.windowed && self.attention_layer.is_none())
            || (self.attention_layer.is_some() && self.attention_authorized != Some(index))
        {
            return Err(Error::IdentityMismatch);
        }
        if layer.get() != self.next_layer
            || index != self.next_row
            || layer.get() >= 48
            || self
                .rows
                .get(index)
                .is_none_or(|r| r.completed != layer.get())
            || self.batch_layer.is_some_and(|current| current != layer)
        {
            return Err(Error::IdentityMismatch);
        }
        if self.batch_layer.is_none() {
            if index != first {
                return Err(Error::IdentityMismatch);
            }
            self.batch_rows
                .try_reserve_exact(self.rows.len())
                .map_err(|_| Error::InputAllocation)?;
            self.batch_rows.resize_with(self.rows.len(), || None);
            self.batch_layer = Some(layer);
            self.batch_completed = first;
        }
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let position = row.position;
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        let result = execute(&mut step).and_then(|(prepared, edge)| {
            if let Some(edge) = edge {
                self.roll_device_gdn(&step, index, layer, edge)?;
            } else {
                if self.gdn_chunk.is_some() {
                    return Err(Error::IdentityMismatch);
                }
                self.roll_actual_pending(&mut step, layer, position)?;
            }
            Ok(prepared)
        });
        match result {
            Ok(prepared) => {
                let proof = Rc::new(());
                self.batch_rows[index] = Some(Rc::clone(&proof));
                self.next_row += 1;
                Ok((
                    prepared,
                    PreparedLayerRow {
                        chunk: Rc::clone(&self.chunk),
                        proof,
                        index,
                        layer,
                        window: self.window_proof(),
                        attention_source: self.attention_sources.get(index)
                            .and_then(Option::as_ref).map(|source| Rc::clone(&source.read)),
                    },
                ))
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    pub(in crate::qwen_forward) fn batch_outputs<T>(
        &mut self,
        execute: impl FnOnce(&Context<'driver>) -> Result<T>,
    ) -> Result<T> {
        let (first, end) = self.phase_span()?;
        if self.batch_layer.is_none()
            || self.next_row != end
            || self
                .batch_rows
                .get(first..end)
                .is_none_or(|rows| rows.iter().any(Option::is_none))
        {
            return Err(Error::IdentityMismatch);
        }
        let result = execute(self.session.mtp_context()?);
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    /// Closed experimental FFN execution retains an immutable borrow of the
    /// actual transaction, so every D2D copy can revalidate its real row seal.
    pub(in crate::qwen_forward) fn batch_outputs_ffn<T>(
        &mut self,
        layer: LayerId,
        rows: &[ChunkFfnRow],
        execute: impl FnOnce(&Self, &Context<'driver>) -> Result<T>,
    ) -> Result<T> {
        if rows.len() != self.micro_len()? || !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        for (index, row) in rows.iter().enumerate() {
            self.validate_ffn_row(self.micro_row_index(index)?, layer, row)?;
        }
        let result = execute(self, self.session.mtp_context()?).and_then(|value| {
            for (index, row) in rows.iter().enumerate() {
                self.validate_ffn_row(self.micro_row_index(index)?, layer, row)?;
            }
            Ok(value)
        });
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    pub(in crate::qwen_forward) fn complete_layer_batch(
        &mut self,
        proof: PreparedLayerRow,
        residual: InjectedResidual,
    ) -> Result<InjectedResidual> {
        let (first, end) = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        if proof.index < first
            || proof.index >= end
            || self.batch_layer != Some(proof.layer)
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || proof.index != self.batch_completed
            || self.next_row != end
            || self
                .batch_rows
                .get(proof.index)
                .and_then(Option::as_ref)
                .is_none_or(|p| !Rc::ptr_eq(p, &proof.proof))
        {
            return Err(Error::IdentityMismatch);
        }
        let mut view = self.stage_view(proof.index)?;
        let row = &self.rows[proof.index];
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        // Only actual GR producer-owned finite FFN residual completes the row.
        if let Err(error) = step.mark_layer_complete(&residual) {
            self.session.note_mtp_failure(&error);
            self.aborted = true;
            return Err(error);
        }
        self.rows[proof.index].completed += 1;
        self.batch_rows[proof.index] = None;
        self.batch_completed += 1;
        if self.batch_completed == end {
            if self.windowed {
                self.next_row = end;
            } else {
                self.next_row = 0;
                self.next_layer += 1;
            }
            self.batch_layer = None;
            self.batch_rows.clear();
            self.batch_completed = 0;
            self.attention_layer = None;
            self.attention_next = if self.windowed { end } else { 0 };
            self.attention_sources.clear();
            self.attention_authorized = None;
        }
        Ok(residual)
    }

    pub(in crate::qwen_forward) fn finish(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        let result = self.finish_inner(residuals, execute_head);
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    fn finish_inner(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        self.check()?;
        if self.finished
            || self.next_layer != 48
            || self.next_row != 0
            || self.active_micro.is_some()
            || self.micro_cursor != 0
            || residuals.len() != self.rows.len()
        {
            return Err(Error::IdentityMismatch);
        }
        for (index, residual) in residuals.iter().enumerate() {
            let row = &self.rows[index];
            let residual = residual
                .as_ref()
                .ok_or(Error::Unsupported(Stage::Executor))?;
            residual.validate_origin(&self.session.binding, GrRole::Ffn(47))?;
            residual.identity().validate(
                row.token,
                row.position,
                LayerId::new(47, Dimension::new(48)?)?,
            )?;
            if row.completed != 48
                || residual.streams().len() != 10240
                || residual.streams().iter().any(|v| !v.is_finite())
            {
                return Err(Error::NonFinite);
            }
            let mut streams = Vec::new();
            streams
                .try_reserve_exact(10240)
                .map_err(|_| Error::InputAllocation)?;
            streams.extend_from_slice(residual.streams());
            self.witnesses.push(ChunkRowResidual {
                binding: self.session.binding.clone(),
                chunk: Rc::clone(&self.chunk),
                origin: self.origin.clone(),
                token: row.token,
                position: row.position,
                known_next: self
                    .rows
                    .get(index + 1)
                    .map(|r| r.token)
                    .or(self.known_next),
                streams: Rc::new(streams.into_boxed_slice()),
            });
        }
        if self.known_next.is_none() {
            let index = self.rows.len() - 1;
            let mut view = self.stage_view(index)?;
            let row = &self.rows[index];
            let mut step = view.begin(row.token, row.position)?;
            step.input = row.input.clone();
            step.completed_layers = 48;
            match execute_head(
                &mut step,
                residuals[index].as_ref().ok_or(Error::IdentityMismatch)?,
            ) {
                Ok(output) if step.forward_output == Some(output) && !step.prefill_finished => {
                    self.output = Some(output)
                }
                Ok(_) => return Err(Error::IdentityMismatch),
                Err(error) => {
                    self.session.note_mtp_failure(&error);
                    return Err(error);
                }
            }
        }
        self.finished = true;
        Ok(())
    }
    fn validate_publish(&self) -> Result<()> {
        self.check()?;
        if !self.finished
            || self.active_micro.is_some()
            || self.micro_cursor != 0
            || self.next_layer != 48
            || self.next_row != 0
            || self.witnesses.len() != self.rows.len()
            || (self.known_next.is_none() != self.output.is_some())
        {
            return Err(Error::Unsupported(Stage::Executor));
        }
        for witness in &self.witnesses {
            self.validate_row(witness)?;
        }
        let end_position = Position::new(self.end, crate::qwen_forward::contract::position_dimension())?;
        if self.session.ple_required {
            self.next_ple
                .as_ref()
                .ok_or(Error::Unsupported(Stage::Input))?
                .validate(&self.session.binding, &self.session.ple_owner, end_position)?;
        }
        for slot in 0..STATE_CAPACITY {
            let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
            if self.session.gdn_layers[slot] {
                if self.device_gdn_lease()?.is_some() {
                    self.validate_verification_state(self.rows.len()-1)?;
                } else {
                self.next_gdn[slot]
                    .as_ref()
                    .ok_or(Error::Unsupported(Stage::Gdn))?
                    .validate(
                        &self.session.binding,
                        &self.session.gdn_owner,
                        layer,
                        end_position,
                    )?;
                }
            } else if self.next_gdn[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            if self.session.qsa_layers[slot] {
                self.next_qsa[slot]
                    .as_ref()
                    .ok_or(Error::Unsupported(Stage::QsaIndex))?
                    .validate(
                        &self.session.binding,
                        &self.session.qsa_owner,
                        layer,
                        end_position,
                    )?;
            } else if self.next_qsa[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn publish_joint(
        self,
        draft: impl ChunkDraftPublication,
    ) -> Result<ChunkCommit> {
        if self.verification.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.validate_publish()?;
        draft.validate(&self)?;
        self.session.complete_cuda()?;
        let last = self.rows.last().ok_or(Error::InvalidPosition)?;
        let predecessors = [
            last.predecessors[1],
            i32::try_from(last.token.get()).map_err(|_| Error::InvalidToken)?,
        ];
        let source = self.witnesses.last().ok_or(Error::IdentityMismatch)?;
        let token = source.token;
        let position = source.position;
        let binding = source.binding.clone();
        let mut streams = Vec::new();
        streams
            .try_reserve_exact(10240)
            .map_err(|_| Error::InputAllocation)?;
        streams.extend_from_slice(source.streams.as_ref());
        let streams = streams.into_boxed_slice();
        // Every fallible operation above. Neither target nor draft is exposed
        // between these infallible assignments in this single-thread owner.
        self.session.ple_state = self.next_ple;
        self.session.gdn_states = self.next_gdn;
        self.session.qsa_states = self.next_qsa;
        self.session.predecessors = predecessors;
        self.session.next_position = self.end;
        draft.publish();
        let origin = super::checkpoint::committed_origin(self.session);
        Ok(ChunkCommit {
            binding,
            token,
            position,
            output: self.output,
            streams,
            origin,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunk_incremental_retention_is_bounded_and_refuses_invalid_counts() {
        assert_eq!(host_charge(0, 0), Err(Error::InvalidDimension));
        assert_eq!(host_charge(65, 1), Err(Error::InvalidDimension));
        assert_eq!(host_charge(4, 262145), Err(Error::InvalidDimension));
        assert!(host_charge(64, 190000).unwrap() < 512 * 1024 * 1024);
        assert!(host_charge(64, 190000).unwrap() > host_charge(4, 190000).unwrap());
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::*;
    fn token(n: u64) -> TokenId {
        TokenId::new(n, Dimension::new(248320).unwrap()).unwrap()
    }
    fn fixture<'a>(session: &'a mut QwenSession<'static>) -> QwenChunkTxn<'a, 'static> {
        session.layer_count = 48;
        let origin = session.target_origin().unwrap();
        let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
        QwenChunkTxn {
            verification: None,
            next_ple: None,
            next_gdn: std::array::from_fn(|_| None),
            gdn_chunk: None,
            next_qsa: std::array::from_fn(|_| None),
            session,
            origin,
            chunk: Rc::new(()),
            rows: vec![Row {
                token: token(3),
                position,
                predecessors: [-1, -1],
                input: None,
                completed: 0,
            }],
            witnesses: Vec::new(),
            next_layer: 0,
            next_row: 0,
            batch_layer: None,
            batch_rows: Vec::new(),
            batch_completed: 0,
            attention_layer: None,
            attention_next: 0,
            attention_sources: Vec::new(),
            attention_authorized: None,
            known_next: Some(token(4)),
            output: None,
            finished: false,
            aborted: false,
            end: 1,
            windowed: false,
            micro_cursor: 0,
            active_micro: None,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_micro_width: 64,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_window_journal: Vec::new(),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_partial_words: 0,
        }
    }
    #[test]
    fn chunk_phase_reader_refuses_aborted_and_reset_session_authority() {
        // Existing session-only refusal fixture; no verification journal,
        // model binding or completed numerical producer is fabricated.
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = fixture(&mut session);
        assert_eq!(txn.is_mtp_verification(), Ok(false));
        txn.aborted = true;
        assert_eq!(txn.is_mtp_verification(), Err(Error::Unsupported(Stage::Session)));
        txn.aborted = false;
        txn.session.reset().unwrap();
        assert_eq!(txn.is_mtp_verification(), Err(Error::IdentityMismatch));
    }
    #[test]
    fn chunk_unsealed_attention_phase_refuses_execution_before_cuda() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = fixture(&mut session);
        let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
        assert!(matches!(
            txn.read_attention_column(1, layer, |_| panic!("wrong row must not execute")),
            Err(Error::IdentityMismatch)
        ));
        txn.attention_layer = Some(layer);
        assert!(matches!(
            txn.prepare_layer_batch::<()>(0, layer, |_| panic!("unsealed phase must not execute")),
            Err(Error::IdentityMismatch)
        ));
        assert!(matches!(
            txn.layer(0, layer, |_| panic!("scalar bypass must not execute")),
            Err(Error::IdentityMismatch)
        ));
        drop(txn);
        assert_eq!(session.next_position, 0);
    }
    #[test]
    fn chunk_missing_actual_residual_refuses_completion_and_publication() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = fixture(&mut session);
        // Synthetic counters are only a refusal challenge: no genuine final
        // producer or numerical warm witness is fabricated by this fixture.
        txn.rows[0].completed = 48;
        txn.next_layer = 48;
        assert_eq!(
            txn.finish(&[None], |_, _| panic!("head must not run")),
            Err(Error::Unsupported(Stage::Executor))
        );
        assert!(txn.rows().is_empty());
        assert_eq!(txn.check(), Err(Error::Unsupported(Stage::Session)));
        struct UnreachableDraft;
        impl ChunkDraftPublication for UnreachableDraft {
            fn validate(&self, _: &QwenChunkTxn<'_, '_>) -> Result<()> {
                panic!("draft must not validate")
            }
            fn publish(self) {
                panic!("draft must not publish")
            }
        }
        assert!(matches!(
            txn.publish_joint(UnreachableDraft),
            Err(Error::Unsupported(Stage::Session))
        ));
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    }
    #[test]
    fn chunk_row_order_and_cuda_failure_leave_original_prefix_unchanged() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        {
            let mut txn = fixture(&mut session);
            let wrong = LayerId::new(1, Dimension::new(48).unwrap()).unwrap();
            assert!(matches!(
                txn.layer(0, wrong, |_| panic!("wrong layer executed")),
                Err(Error::IdentityMismatch)
            ));
            assert_eq!(
                txn.input(0, |_| Err(Error::CudaExecution)),
                Err(Error::CudaExecution)
            );
            assert_eq!(txn.check(), Err(Error::CudaExecution));
        }
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert!(session.cuda_failed);
        assert!(matches!(session.target_origin(), Err(Error::CudaExecution)));
    }
    #[test]
    fn chunk_batch_missing_proof_or_wrong_order_refuses_before_cuda() {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        {
            let mut txn = fixture(&mut session);
            let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
            assert!(matches!(
                txn.prepare_layer_batch(1, layer, |_| -> Result<()> {
                    panic!("wrong row executes")
                }),
                Err(Error::IdentityMismatch)
            ));
            assert!(matches!(
                txn.batch_outputs(|_| -> Result<()> { panic!("unprepared batch executes") }),
                Err(Error::IdentityMismatch)
            ));
            // A synthetic phase flag is a negative challenge only, never a
            // fabricated actual pending producer or completed residual.
            txn.batch_layer = Some(layer);
            assert!(matches!(
                txn.layer(0, layer, |_| panic!("mixed scalar completes")),
                Err(Error::IdentityMismatch)
            ));
            txn.next_row = 1;
            txn.batch_rows = vec![None];
            assert!(matches!(
                txn.batch_outputs(|_| -> Result<()> { panic!("missing proof executes") }),
                Err(Error::IdentityMismatch)
            ));
            assert_eq!(txn.rows[0].completed, 0);
        }
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert!(!session.cuda_failed);
    }
}

// Component-only tagged capabilities. These cannot attest a real completed
// QwenChunkTxn, actual attention provider, micro-window closure or all48 FFN.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) struct TestGdnComponentRows {
    start: GdnChunkStart,
    windows: [Rc<()>; 2],
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl TestGdnComponentRows {
    pub(in crate::qwen_forward) fn new(prior: GdnPrior, binding: BindingIdentity) -> Result<Self> {
        let first = Position::new(prior.next_position(), crate::qwen_forward::contract::position_dimension())?;
        let end = first.get().checked_add(65).ok_or(Error::Overflow)?;
        let start = GdnChunkStart(Rc::new(GdnChunkAnchor {
            binding,
            chunk: Rc::new(()),
            layer: prior.layer(),
            prior,
            first,
            end,
            count: 65,
        }));
        start.validate_binding(&start.binding())?;
        Ok(Self {
            start,
            windows: [Rc::new(()), Rc::new(())],
        })
    }
    pub(in crate::qwen_forward) fn start(&self) -> GdnChunkStart {
        self.start.clone()
    }
    pub(in crate::qwen_forward) fn row(&self, index: usize) -> Result<GdnChunkRow> {
        if index >= 65 {
            return Err(Error::IdentityMismatch);
        }
        Ok(GdnChunkRow {
            start: self.start.clone(),
            index,
            identity: TokenLayer::new(
                TokenId::new(index as u64, Dimension::new(248320)?)?,
                Position::new(
                    self.start
                        .0
                        .first
                        .get()
                        .checked_add(index as u64)
                        .ok_or(Error::Overflow)?,
                    crate::qwen_forward::contract::position_dimension(),
                )?,
                self.start.0.layer,
            ),
            proof: Rc::new(()),
            window: Some(self.windows[index / 64].clone()),
            key: Rc::new(()),
        })
    }
    pub(in crate::qwen_forward) fn seal(&self, cursor: usize) -> Result<GdnChunkSeal> {
        if cursor != 65 {
            return Err(Error::IdentityMismatch);
        }
        let seal = GdnChunkSeal {
            start: self.start.clone(),
        };
        seal.validate(&self.start, cursor)?;
        Ok(seal)
    }
}
