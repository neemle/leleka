//! The immutable QSA state handles: `QsaOwner` (identity of one session's QSA state family) and `QsaPrior` (one
//! layer's KV pages, pooled index keys and tail at a position), with their equality, extent and gather checks.
//! Also the serving context size and the device headroom a QSA step requires.

#[cfg(all(test, target_arch = "x86_64"))]
use super::OracleQsaParts;
#[cfg(test)]
use super::PAGE;
use super::{
    BindingIdentity, Directory, Error, KV, LayerId, PackedKv, Position, QsaOwner, QsaPrior, Rc, Result, Stage, State,
    reserve, validate_half, validate_ids, validate_values,
};

/// The genuine immutable index image: the pooled keys, then the two fixed 384 and 128 word rows.
type IndexImage = (Box<[f32]>, [f32; 384], [f32; 128]);

/// Device headroom every QSA step requires on top of what is allocated, for a serving context of `serving_cells`:
/// 128 MiB at the trained 262144 cells. The only context-proportional device buffers of a step are the pooled index
/// keys (`128 f32` per 4-cell block, uploaded for scoring) and one score word per block, so beyond the trained
/// context the headroom grows by exactly those extra rows.
pub(super) fn device_peak(serving_cells: usize) -> usize {
    use leleka_context::geometry::QsaGeometry;
    const TRAINED_PEAK: usize = 128 * 1024 * 1024;
    let trained = QsaGeometry::TRAINED.pooled_rows();
    let serving = QsaGeometry::new(serving_cells).map_or(trained, QsaGeometry::pooled_rows);
    TRAINED_PEAK.saturating_add(serving.saturating_sub(trained).saturating_mul(128 * 4 + 4))
}
impl QsaOwner {
    pub(in super::super) fn new() -> Self {
        Self(Rc::new(()))
    }
    pub(in super::super) fn matches(&self, o: &Self) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
}
impl QsaPrior {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn oracle_capture_parts(&self) -> Result<OracleQsaParts> {
        self.validate_extent()?;
        if !(1..=2).contains(&self.next_position()) {
            return Err(Error::InvalidPosition);
        }
        let ids: Vec<i32> = (0..self.next_position()).map(|x| x as i32).collect();
        let (k, v) = self.gather(&ids)?;
        Ok((k, v, self.score_keys()?, self.0.tail, self.0.dead))
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn test_reset_replay_numeric_eq(&self, other: &Self) -> bool {
        self.layer() == other.layer()
            && self.next_position() == other.next_position()
            && self.same_native_kv(other)
            && self.same_pages(other)
            && self.same_pooled(other)
            && self.0.tail.iter().zip(other.0.tail.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
            && self.0.dead.iter().zip(other.0.dead.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn same_native_kv(&self, other: &Self) -> bool {
        match (&self.0.native_kv, &other.0.native_kv) {
            (Some(a), Some(b)) => a.logical_payload_eq(b),
            (None, None) => true,
            _ => false,
        }
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn same_pages(&self, other: &Self) -> bool {
        self.0.pages.len() == other.0.pages.len()
            && self
                .0
                .pages
                .iter()
                .zip(other.0.pages.iter())
                .all(|(a, b)| a.k.as_ref() == b.k.as_ref() && a.v.as_ref() == b.v.as_ref())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn same_pooled(&self, other: &Self) -> bool {
        self.0.pooled.len() == other.0.pooled.len()
            && self
                .0
                .pooled
                .iter()
                .zip(other.0.pooled.iter())
                .all(|(a, b)| a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()))
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn test_reset_replay_payload_bytes(&self) -> Option<usize> {
        let kv = match self.0.native_kv.as_ref() {
            Some(snapshot) => snapshot.encoded_bytes(),
            None => self.0.pages.len().checked_mul(2 * PAGE * 2)?,
        };
        let index = self.0.pooled.len().checked_mul(128)?.checked_add(384 + 128)?.checked_mul(4)?;
        kv.checked_add(index)
    }

    pub(in super::super) fn empty(binding: BindingIdentity, owner: &QsaOwner, layer: LayerId) -> Result<Self> {
        if layer.get() >= 48 || layer.get() % 4 != 3 {
            return Err(Error::InvalidLayer);
        }
        Ok(Self(Rc::new(State {
            parent: std::rc::Weak::new(),
            binding,
            owner: owner.clone(),
            layer,
            next_position: 0,
            pages: Directory::new(),
            pooled: Directory::new(),
            tail: [0.0; 384],
            dead: [0.0; 128],
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_kv: None,
        })))
    }
    pub(in super::super) fn validate(
        &self,
        binding: &BindingIdentity,
        owner: &QsaOwner,
        layer: LayerId,
        position: Position,
    ) -> Result<()> {
        if !self.0.binding.matches(binding)
            || !self.0.owner.matches(owner)
            || self.0.layer != layer
            || self.0.next_position != position.get()
        {
            return Err(Error::IdentityMismatch);
        }
        self.validate_extent()
    }
    pub(super) fn validate_extent(&self) -> Result<()> {
        let n = usize::try_from(self.0.next_position).map_err(|_| Error::Overflow)?;
        let bound = self.0.binding.bound_cells();
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(snapshot) = &self.0.native_kv {
            if n as u64 > bound
                || snapshot.next_position() != n
                || !self.0.pages.is_empty()
                || self.0.pooled.len() != n / 4
            {
                return Err(Error::InvalidDimension);
            }
            return Ok(());
        }
        if n as u64 > bound || self.0.pages.len() != n.div_ceil(4) || self.0.pooled.len() != n / 4 {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    pub(in super::super) fn same_state(&self, o: &Self) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
    pub(in super::super) fn layer(&self) -> LayerId {
        self.0.layer
    }
    pub(in super::super) fn next_position(&self) -> u64 {
        self.0.next_position
    }
    // Genuine immutable index image only; no current-row or native INT8 certificate.
    pub(in super::super) fn native_index_image(&self) -> Result<IndexImage> {
        self.validate_extent()?;
        let mut values = reserve(self.0.pooled.len() * 128)?;
        for key in &self.0.pooled {
            values.extend_from_slice(key.as_ref());
        }
        validate_values(&values, self.0.pooled.len() * 128)?;
        validate_values(&self.0.tail, 384)?;
        validate_values(&self.0.dead, 128)?;
        Ok((values.into_boxed_slice(), self.0.tail, self.0.dead))
    }
    pub(super) fn raw_prior(&self) -> Result<Box<[f32]>> {
        let mut v = reserve(512)?;
        v.extend_from_slice(&self.0.tail);
        v.extend_from_slice(&self.0.dead);
        Ok(v.into_boxed_slice())
    }
    pub(super) fn score_keys(&self) -> Result<Box<[f32]>> {
        self.validate_extent()?;
        let count = self.0.pooled.len().checked_add(1).and_then(|n| n.checked_mul(128)).ok_or(Error::Overflow)?;
        let mut v = reserve(count)?;
        for key in &self.0.pooled {
            v.extend_from_slice(key.as_ref());
        }
        v.extend_from_slice(&self.0.dead);
        validate_values(&v, count)?;
        Ok(v.into_boxed_slice())
    }
    pub(super) fn gather(&self, ids: &[i32]) -> Result<PackedKv> {
        self.validate_extent()?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self.0.native_kv.is_some() {
            return Err(Error::Unsupported(Stage::QsaIndex));
        }
        validate_ids(ids, self.0.next_position, self.0.binding.bound_cells())?;
        let bytes = ids.len().checked_mul(KV * 2).ok_or(Error::Overflow)?;
        let mut k: Vec<u8> = reserve(bytes)?;
        let mut v: Vec<u8> = reserve(bytes)?;
        for &id in ids {
            self.gather_cell(id, (&mut k, &mut v))?;
        }
        Ok((k.into_boxed_slice(), v.into_boxed_slice()))
    }
    /// The halfwords of the two heads of cell `id`, checked finite, appended to `k` and `v`.
    fn gather_cell(&self, id: i32, (k, v): (&mut Vec<u8>, &mut Vec<u8>)) -> Result<()> {
        let cell = usize::try_from(id).map_err(|_| Error::InvalidPosition)?;
        let page = self.0.pages.get(cell / 4).ok_or(Error::InvalidPosition)?;
        for h in 0..2 {
            let start = (h * 4 + cell % 4) * 256;
            for i in start..start + 256 {
                let kh = page.k[i];
                let vh = page.v[i];
                validate_half(kh)?;
                validate_half(vh)?;
                k.extend_from_slice(&kh.to_le_bytes());
                v.extend_from_slice(&vh.to_le_bytes());
            }
        }
        Ok(())
    }
}
