//! The one fill path of the main weight cache: lookup, miss admission, weight construction and publication. The three
//! public entries differ only in how room is made and how a dual weight is built from the bytes.

use super::{
    CachedMoeMatrix, DeviceRef, EncodedWeight, Entry, Error, MmqFormat, MmqWeights, MoeWeightCache,
    MoeWeightDescriptor, PreparedUpdates, Result, driver_error,
};

/// How a miss makes room: plain eviction, or eviction that never takes a descriptor the caller still lends.
#[derive(Clone, Copy)]
pub(in super::super) enum Room<'a> {
    Unprotected,
    Protected(&'a [MoeWeightDescriptor]),
}

type Layout = Option<(MmqFormat, usize)>;

/// The Gate/Up kernel shape of a routed IQ3_XXS/IQ2_S block whose storage transfers into the dual weight.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn gate_up_shape(key: MoeWeightDescriptor) -> Result<leleka_cuda_driver::ProjectionSpec> {
    let kind = match key.raw_kind {
        18 => leleka_cuda_driver::RoutedFormat::IQ3_XXS,
        22 => leleka_cuda_driver::RoutedFormat::IQ2_S,
        _ => return Err(Error::InvalidDimension),
    };
    Ok(leleka_cuda_driver::ProjectionSpec {
        kind: leleka_cuda_driver::ProjectionKind::Routed(kind),
        rows: key.rows,
        columns: key.columns,
    })
}

impl<'ctx> MoeWeightCache<'ctx> {
    pub(in super::super) fn fill_main_entry(
        &mut self,
        key: MoeWeightDescriptor,
        room: Room<'_>,
        build: impl FnOnce(&mut Self, MoeWeightDescriptor, Layout, Box<[u8]>, usize) -> Result<EncodedWeight<'ctx>>,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        let hit = self.begin_main_lookup(key)?;
        if hit {
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            self.commit_lru_updates(update, 1)?;
            self.counters.hits = self.counters.hits.saturating_add(1);
        } else {
            self.fill_main_miss(key, room, build, read)?;
        }
        self.note_permanent_lookup(key, hit);
        let entry = self.main.get_mut(&key).ok_or(Error::IdentityMismatch)?;
        entry.age = self.age;
        Ok(match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        })
    }
    /// A failed cache serves nothing; a pinned descriptor may only hit. Counts the request and advances the age.
    fn begin_main_lookup(&mut self, key: MoeWeightDescriptor) -> Result<bool> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let hit = self.main.contains_key(&key);
        if self.is_pinned(key) && !hit {
            return Err(Error::IdentityMismatch);
        }
        self.note_profile_request(key, hit);
        self.age = self.age.checked_add(1).ok_or(Error::Overflow)?;
        Ok(hit)
    }
    fn fill_main_miss(
        &mut self,
        key: MoeWeightDescriptor,
        room: Room<'_>,
        build: impl FnOnce(&mut Self, MoeWeightDescriptor, Layout, Box<[u8]>, usize) -> Result<EncodedWeight<'ctx>>,
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<()> {
        self.counters.misses = self.counters.misses.saturating_add(1);
        let dual = self.weight_layout(key)?;
        let charged_bytes = dual.map_or(key.bytes, |(_, bytes)| bytes);
        match room {
            Room::Unprotected => self.room(charged_bytes)?,
            Room::Protected(protected) => self.room_protected(charged_bytes, protected)?,
        }
        self.reserve_main(1)?;
        let update = self.prepare_lru_updates(&[(key, self.age)])?;
        let bytes = read()?;
        if bytes.len() != key.bytes {
            return Err(Error::InvalidDimension);
        }
        let weight = build(self, key, dual, bytes, charged_bytes)?;
        self.publish_main_entry(key, weight, charged_bytes, update)
    }
    /// The commit of the LRU update decides: on its failure the freshly built weight is closed, never published.
    fn publish_main_entry(
        &mut self,
        key: MoeWeightDescriptor,
        weight: EncodedWeight<'ctx>,
        charged_bytes: usize,
        update: Option<PreparedUpdates>,
    ) -> Result<()> {
        let main_bytes = self.main_bytes.checked_add(charged_bytes).ok_or(Error::Overflow)?;
        if let Err(primary) = self.commit_lru_updates(update, 1) {
            if weight.close().is_err() {
                self.failed.set(true);
            }
            return Err(primary);
        }
        self.main_bytes = main_bytes;
        self.main.insert(key, Entry { weight, charged_bytes, age: self.age });
        Ok(())
    }
    /// A built dual weight is admitted only at exactly its predicted size; the read/upload counters follow.
    fn admit_dual_weight(
        &mut self,
        built: std::result::Result<MmqWeights<'ctx>, leleka_cuda_driver::Error>,
        (format, expected): (MmqFormat, usize),
        (raw_bytes, charged_bytes): (usize, usize),
    ) -> Result<EncodedWeight<'ctx>> {
        let owner = match built {
            Ok(owner) => owner,
            Err(error) => {
                if self.context.is_poisoned() {
                    self.failed.set(true);
                }
                return Err(driver_error(error));
            }
        };
        if owner.allocated_bytes() != expected {
            let cleanup = owner.close();
            if cleanup.is_err() {
                self.failed.set(true);
            }
            return Err(Error::IdentityMismatch);
        }
        self.counters.read_bytes = self.counters.read_bytes.saturating_add(raw_bytes as u64);
        self.counters.upload_bytes = self.counters.upload_bytes.saturating_add(charged_bytes as u64);
        Ok(EncodedWeight::Dual(format, owner))
    }
    pub(in super::super) fn build_weight_plain(
        &mut self,
        _key: MoeWeightDescriptor,
        dual: Layout,
        bytes: Box<[u8]>,
        charged_bytes: usize,
    ) -> Result<EncodedWeight<'ctx>> {
        let Some((format, expected)) = dual else {
            return Ok(EncodedWeight::Raw(DeviceRef::from_buffer(self.upload(&bytes)?)));
        };
        let built = self.context.mmq_weights(format, &bytes);
        self.admit_dual_weight(built, (format, expected), (bytes.len(), charged_bytes))
    }
    /// Selected scoped cold GU: the genuine final source block transfers its storage at the original role point.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn build_weight_owned_gate_up(
        &mut self,
        key: MoeWeightDescriptor,
        dual: Layout,
        bytes: Box<[u8]>,
        charged_bytes: usize,
    ) -> Result<EncodedWeight<'ctx>> {
        let Some((format, expected)) = dual else {
            return Ok(EncodedWeight::Raw(DeviceRef::from_buffer(self.upload(&bytes)?)));
        };
        let raw_bytes = bytes.len();
        let shape = gate_up_shape(key)?;
        let built = self.context.mmq_weights_owned_gate_up(shape, format, bytes.into_vec());
        self.admit_dual_weight(built, (format, expected), (raw_bytes, charged_bytes))
    }
}
