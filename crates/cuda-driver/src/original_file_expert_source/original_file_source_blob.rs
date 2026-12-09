//! Resident-source options (defaults, STRATA_PARTIAL_PIN settings), accessors of a file source blob (bytes, parts,
//! role sizes, pinned state, device alias), and the Context constructor that assembles a file expert source.

use super::{
    Cell, Context, EXPERTS, Error, ExpertFileMap, FileExpertSourceLease, GIB, HashMap, LAYERS, LayerRole, N,
    OriginalFileExpertSource, OriginalFileSourceBlob, OriginalFileSourceCounters, OriginalResidentOptions, Rc, Result,
    abi, combine,
};

impl Default for OriginalResidentOptions {
    fn default() -> Self {
        Self {
            pin: true,
            headroom_bytes: 8 * GIB,
            budget_bytes: 0,
            lend_from_slot: None,
            partial_pin: false,
            partial_pin_cap: 24 * GIB,
        }
    }
}
impl OriginalResidentOptions {
    /// Original opt-in environment controls; all other resident options come from
    /// the genuine operator policy/profile, not inferred from arbitrary bytes.
    pub fn from_environment() -> Self {
        let mut s = Self::default();
        s.partial_pin = crate::settings::var("STRATA_PARTIAL_PIN").ok().is_some_and(|v| atoi(&v) != 0);
        s.partial_pin_cap = abi::partial_pin_cap(crate::settings::var("STRATA_PARTIAL_PIN_GIB").ok().as_deref());
        s
    }
}
pub(super) fn atoi(v: &str) -> i32 {
    let b = v.trim_start();
    let (sign, b) = if let Some(b) = b.strip_prefix('-') { (-1, b) } else { (1, b.strip_prefix('+').unwrap_or(b)) };
    let mut n = 0i32;
    for c in b.bytes() {
        if !c.is_ascii_digit() {
            break;
        }
        n = n.saturating_mul(10).saturating_add(i32::from(c - b'0'));
    }
    n.saturating_mul(sign)
}
impl OriginalFileExpertSource<'_> {
    /// The flat table key of an expert of this source's model.
    pub(super) fn key(&self, l: usize, e: usize) -> Result<usize> {
        if l >= self.layers || e >= self.experts {
            return Err(Error::InvalidSize);
        }
        Ok(l * EXPERTS + e)
    }
}
pub(super) fn vec_filled<T: Clone>(n: usize, x: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    v.resize(n, x);
    Ok(v)
}
impl OriginalFileSourceBlob<'_, '_> {
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }
    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn expert(&self) -> usize {
        self.expert
    }
    pub fn source_digest(&self) -> [u8; 32] {
        self.source.lease.digest()
    }
    pub fn role_bytes(&self) -> Result<[usize; 3]> {
        let mut out = [0; 3];
        for (i, r) in
            [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts].into_iter().enumerate()
        {
            out[i] = self.source.lease.member(self.layer as u8, r).map_err(|_| Error::InvalidSize)?.expert_bytes();
        }
        Ok(out)
    }
    pub fn role_kinds(&self) -> Result<[u32; 3]> {
        let mut out = [0; 3];
        for (i, r) in
            [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts].into_iter().enumerate()
        {
            out[i] = self.source.lease.member(self.layer as u8, r).map_err(|_| Error::InvalidSize)?.raw_kind();
        }
        Ok(out)
    }
    pub fn parts(&self) -> Result<[&[u8]; 3]> {
        let n = self.role_bytes()?;
        let second = n[0].checked_add(n[1]).ok_or(Error::InvalidSize)?;
        if second.checked_add(n[2]) != Some(self.bytes.len()) {
            return Err(Error::InvalidSize);
        }
        Ok([&self.bytes[..n[0]], &self.bytes[n[0]..second], &self.bytes[second..]])
    }
    pub fn pinned(&self) -> bool {
        self.alias.is_some()
    }
    pub(crate) fn device_alias(&self, context: &Context<'_>) -> Result<Option<u64>> {
        self.source.validate_context(context)?;
        Ok(self.alias)
    }
    pub(crate) fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        self.source.validate_context(context)?;
        if self.bytes.len() != self.source.layer_bytes[self.layer] {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
}
impl<'ctx> Context<'ctx> {
    pub fn original_file_expert_source(
        &'ctx self,
        lease: FileExpertSourceLease,
    ) -> Result<OriginalFileExpertSource<'ctx>> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        lease.validate_current().map_err(|_| Error::InvalidSize)?;
        let map = ExpertFileMap::open(&lease)?;
        let (layer_bytes, maximum) = layer_extents(&lease)?;
        let experts = lease_experts(&lease)?;
        let api = self.load_file_api()?;
        let layers = lease.layers();
        let parts = FileSourceParts { lease, map, api, layer_bytes, layers, experts, maximum };
        let source = OriginalFileExpertSource::assemble(self, parts)?;
        source.metadata_bytes()?;
        Ok(source)
    }
    fn load_file_api(&self) -> Result<std::sync::Arc<abi::Api>> {
        let guard = self.enter().inspect_err(|_| {
            self.poison();
            self.retain_driver();
        })?;
        let operation = abi::Api::load();
        let pop = guard.finish();
        if pop.is_err() {
            self.poison();
            self.retain_driver();
        }
        combine(operation, pop)
    }
}
/// Routed experts per layer: every bank of the lease holds the same number, and the tables can index them.
fn lease_experts(lease: &FileExpertSourceLease) -> Result<usize> {
    experts_of(lease.layers(), |layer, role| {
        lease.member(layer as u8, role).map(|member| member.experts()).map_err(|_| Error::InvalidSize)
    })
}
/// Bytes of one expert per layer and the largest of them.
fn layer_extents(lease: &FileExpertSourceLease) -> Result<([usize; LAYERS], usize)> {
    expert_bytes_of(lease.layers(), |layer, role| {
        lease.member(layer as u8, role).map(|member| member.expert_bytes()).map_err(|_| Error::InvalidSize)
    })
}
const EXPERT_ROLES: [LayerRole; 3] = [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts];
/// The one experts-per-layer count of all `layers x 3` banks (`experts_in(layer, role)`), within the table capacity.
pub(super) fn experts_of(layers: usize, experts_in: impl Fn(usize, LayerRole) -> Result<usize>) -> Result<usize> {
    let experts = experts_in(0, LayerRole::FfnGateExperts)?;
    for layer in 0..layers {
        for role in EXPERT_ROLES {
            if experts_in(layer, role)? != experts {
                return Err(Error::InvalidSize);
            }
        }
    }
    if experts == 0 || experts > EXPERTS {
        return Err(Error::InvalidSize);
    }
    Ok(experts)
}
/// Bytes of one expert per layer (`bytes_in(layer, role)` summed over gate, up and down) and the largest of them.
pub(super) fn expert_bytes_of(
    layers: usize,
    bytes_in: impl Fn(usize, LayerRole) -> Result<usize>,
) -> Result<([usize; LAYERS], usize)> {
    if layers == 0 || layers > LAYERS {
        return Err(Error::InvalidSize);
    }
    let mut layer_bytes = [0usize; LAYERS];
    let mut maximum = 0usize;
    for (layer, total) in layer_bytes.iter_mut().enumerate().take(layers) {
        for role in EXPERT_ROLES {
            *total = total.checked_add(bytes_in(layer, role)?).ok_or(Error::InvalidSize)?;
        }
        maximum = maximum.max(*total);
    }
    Ok((layer_bytes, maximum))
}

#[cfg(test)]
mod tests;
impl<'ctx> OriginalFileExpertSource<'ctx> {
    fn assemble(context: &'ctx Context<'ctx>, parts: FileSourceParts) -> Result<Self> {
        Ok(Self {
            context,
            lease: Rc::new(parts.lease),
            map: Some(parts.map),
            api: Some(parts.api),
            layer_bytes: parts.layer_bytes,
            layers: parts.layers,
            experts: parts.experts,
            maximum: parts.maximum,
            arena: None,
            offsets: Vec::new(),
            ready: false,
            lent_slots: 0,
            stage: Vec::new(),
            stage_of: HashMap::new(),
            seq: 0,
            epoch: 0,
            last_layer: None,
            warm_stamp: vec_filled(N, 0)?,
            fetch_threads: 8,
            exchange: None,
            exchange_capacity: 0,
            staged: Vec::new(),
            overrides: Vec::new(),
            counts: Cell::new(OriginalFileSourceCounters::default()),
            closed: false,
            failed: false,
        })
    }
}
/// What a file expert source is built from once the lease, the mapping and the driver table exist.
struct FileSourceParts {
    lease: FileExpertSourceLease,
    map: ExpertFileMap,
    api: std::sync::Arc<abi::Api>,
    layer_bytes: [usize; LAYERS],
    layers: usize,
    experts: usize,
    maximum: usize,
}
