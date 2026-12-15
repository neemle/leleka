//! The pinned identity of every model this engine serves: the SHA-256 of its two GGUF shards and of the pair.
//!
//! A load serves the model whose kernel set its shard 0 declares (`serving_of_model`), so the shards are verified
//! against the pins of that model, and a load request names that model's descriptor, not another one's. The digests
//! are the ones the shipped model profiles pin (an operator's profile file never weakens a verification).
use super::ModelDescriptor;
use leleka_cuda_driver::{Catalog, FLASH_NEXT, QWEN4_35B};
use leleka_model_format::gguf::header_kernel_set;
use sha2::{Digest, Sha256};
use std::path::Path;

/// What a model is pinned by, each as `sha256:<64 hex digits>`: its two shards and the pair (SHA-256 of the two raw
/// 32-byte shard digests, one after the other).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ModelPins {
    pub(super) shard0: String,
    pub(super) shard1: String,
    pub(super) model_digest: String,
}

impl ModelPins {
    /// The pins of the model a kernel set serves: the shard digests of the first shipped profile of the kernel set
    /// `id`.
    pub(super) fn of_kernel_set(id: &str) -> Self {
        let catalog = Catalog::shipped();
        let files = catalog
            .profiles()
            .iter()
            .filter(|profile| profile.kernel_set == id)
            .find_map(|profile| profile.model.as_ref())
            .expect("every shipped profile pins its two shards (tested)");
        let [shard0, shard1] = [0, 1].map(|at| files.shards[at].sha256.as_str());
        let mut pair = Sha256::new();
        for shard in [shard0, shard1] {
            pair.update(raw_digest(shard));
        }
        Self {
            shard0: format!("sha256:{shard0}"),
            shard1: format!("sha256:{shard1}"),
            model_digest: format!(
                "sha256:{}",
                pair.finalize().iter().map(|byte| format!("{byte:02x}")).collect::<String>()
            ),
        }
    }

    /// The pins of the model whose shard 0 is at `shard0`; a header that cannot be read keeps the Flash-Next pin, and
    /// the digest verification refuses that file on its own.
    pub(super) fn of_shard0(shard0: &Path) -> Self {
        Self::of_kernel_set(header_kernel_set(shard0).map_or(FLASH_NEXT.id, |set| set.id))
    }

    pub(super) fn descriptor(&self) -> ModelDescriptor {
        ModelDescriptor {
            family: "qwen4exp".into(),
            architecture: "qwen4exp".into(),
            artifact_digest: self.model_digest.clone(),
            weight_format: "gguf:iq3_s".into(),
        }
    }
}

fn raw_digest(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).expect("a shipped digest is hex"))
        .collect()
}

/// The descriptors of every pinned model, the Flash-Next one first.
pub fn pinned_model_descriptors() -> [ModelDescriptor; 2] {
    [FLASH_NEXT.id, QWEN4_35B.id].map(|id| ModelPins::of_kernel_set(id).descriptor())
}

/// The descriptor of the pinned model with this pair digest.
pub fn pinned_model_descriptor_of(artifact_digest: &str) -> Option<ModelDescriptor> {
    pinned_model_descriptors().into_iter().find(|descriptor| descriptor.artifact_digest == artifact_digest)
}

#[cfg(test)]
mod tests {
    use super::super::{MODEL_DIGEST, SHARD0, SHARD1, pinned_model_descriptor};
    use super::*;

    #[test]
    fn the_flash_next_pins_of_the_profile_are_the_constants_of_the_engine() {
        let pins = ModelPins::of_kernel_set(FLASH_NEXT.id);
        assert_eq!(
            (pins.shard0.as_str(), pins.shard1.as_str(), pins.model_digest.as_str()),
            (SHARD0, SHARD1, MODEL_DIGEST)
        );
    }

    #[test]
    fn the_qwen4_pair_digest_is_the_hash_of_its_two_published_shard_digests() {
        let pins = ModelPins::of_kernel_set(QWEN4_35B.id);
        assert_eq!(pins.shard0, "sha256:4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6");
        assert_eq!(pins.shard1, "sha256:419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4");
        assert_eq!(pins.model_digest, "sha256:9abfb544db56b8d4a3f6944b805ed284a0d72ddb9143d773862a9d3dc146cfd7");
    }

    #[test]
    fn an_unreadable_shard_keeps_the_flash_next_pin() {
        assert_eq!(ModelPins::of_shard0(Path::new("no-such-shard.gguf")), ModelPins::of_kernel_set(FLASH_NEXT.id));
    }

    #[test]
    fn descriptors_are_found_by_their_pair_digest_and_the_original_one_stays_first() {
        let [flash_next, qwen4] = pinned_model_descriptors();
        assert_eq!(flash_next, pinned_model_descriptor());
        assert_ne!(flash_next.artifact_digest, qwen4.artifact_digest);
        assert_eq!(pinned_model_descriptor_of(&qwen4.artifact_digest), Some(qwen4));
        assert_eq!(pinned_model_descriptor_of("sha256:00"), None);
    }
}
