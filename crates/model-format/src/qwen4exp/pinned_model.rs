//! What one bound model is held to: the compiled shape of its kernel set and the pinned facts of its files, both taken
//! from the shipped profiles.

use leleka_model_profile::{Catalog, FLASH_NEXT, Geometry, KernelSet, ModelFiles, ModelProfile};

pub(super) struct PinnedModel {
    pub(super) geometry: &'static Geometry,
    pub(super) files: ModelFiles,
}

impl PinnedModel {
    /// The shipped model whose files hold `total` tensors; Flash-Next otherwise, so that a foreign count is refused
    /// against it.
    pub(super) fn by_tensor_total(total: Option<u64>) -> Self {
        Self::find(|_, files| total == Some(tensor_total(files))).unwrap_or_else(|| Self::of_set(&FLASH_NEXT))
    }

    /// The shipped model of a kernel set.
    pub(super) fn of_set(set: &KernelSet) -> Self {
        Self::find(|profile, _| profile.kernel_set == set.id).expect("every kernel set ships a pinned profile")
    }

    fn find(wanted: impl Fn(&ModelProfile, &ModelFiles) -> bool) -> Option<Self> {
        Catalog::shipped().profiles().iter().find_map(|profile| {
            let files = profile.model.as_ref().filter(|files| wanted(profile, files))?;
            let geometry = &profile.compiled_kernel_set().ok()?.geometry;
            Some(Self { geometry, files: files.clone() })
        })
    }

    pub(super) fn tensor_total(&self) -> u64 {
        tensor_total(&self.files)
    }

    pub(super) fn shard_tensors(&self, shard: usize) -> Option<usize> {
        self.files.shards.get(shard).map(|file| file.tensors as usize)
    }

    /// Size and SHA-256 of shard `shard` are the pinned ones.
    pub(super) fn is_pinned_shard(&self, shard: usize, bytes: u64, digest: [u8; 32]) -> bool {
        let hex = digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        self.files.shards.get(shard).is_some_and(|file| file.bytes == bytes && file.sha256 == hex)
    }
}

fn tensor_total(files: &ModelFiles) -> u64 {
    files.shards.iter().map(|shard| u64::from(shard.tensors)).sum()
}
