//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;

#[test]
fn topology_validation_requires_the_exact_contiguous_closed_sequence() {
    assert_eq!(
        validate_descriptors(
            3,
            [
                (0, BoundLayerKind::Gdn),
                (1, BoundLayerKind::Qsa),
                (2, BoundLayerKind::Gdn),
            ]
            .into_iter(),
        ),
        Ok(Dimension::new(3).unwrap())
    );
    assert_eq!(
        validate_descriptors(
            2,
            [(0, BoundLayerKind::Gdn), (0, BoundLayerKind::Qsa)].into_iter(),
        ),
        Err(Error::InvalidLayer)
    );
    assert_eq!(
        validate_descriptors(
            2,
            [(0, BoundLayerKind::Gdn), (2, BoundLayerKind::Qsa)].into_iter(),
        ),
        Err(Error::InvalidLayer)
    );
    assert_eq!(
        validate_descriptors(
            1,
            [(0, BoundLayerKind::Qsa), (1, BoundLayerKind::Gdn)].into_iter()
        ),
        Err(Error::InvalidDimension)
    );
    assert_eq!(
        validate_descriptors(0, std::iter::empty()),
        Err(Error::InvalidDimension)
    );
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[test]
#[ignore = "requires the two exact pinned IQ3_S GGUF shards and an available NVIDIA GPU"]
fn pinned_artifact_refuses_missing_output_before_layers_without_state_commit() {
    use crate::model_binding::qwen4exp_input::ModelBinding;
    use leleka_cuda_driver::Driver;
    use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
    use std::{env, path::PathBuf, rc::Rc};

    const SHARD0_SHA256: &str =
        "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3";
    const SHARD1_SHA256: &str =
        "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113";

    // Paths are supplied only by the operator for this ignored test; the
    // artifact identities remain fixed in source and cannot be overridden.
    let shard0_path = env::var_os("LELEKA_STRA169_IQ3S_SHARD0")
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("missing pinned shard 0 test path"));
    let shard1_path = env::var_os("LELEKA_STRA169_IQ3S_SHARD1")
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("missing pinned shard 1 test path"));

    let shard0 = VerifiedGgufFile::open(&shard0_path, SHARD0_SHA256)
        .unwrap_or_else(|_| panic!("pinned shard 0 verification failed"));
    let shard1 = VerifiedGgufFile::open(&shard1_path, SHARD1_SHA256)
        .unwrap_or_else(|_| panic!("pinned shard 1 verification failed"));
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1)
        .unwrap_or_else(|error| panic!("pinned Qwen artifact binding failed: {error}"));
    let binding = ModelBinding::from_artifact(artifact)
        .unwrap_or_else(|_| panic!("pinned runtime binding failed"));

    let driver = Driver::load().unwrap_or_else(|_| panic!("CUDA driver load failed"));
    let device = driver
        .device(0)
        .unwrap_or_else(|_| panic!("CUDA device selection failed"));
    let context = device
        .create_context(64 * 1024 * 1024)
        .unwrap_or_else(|_| panic!("CUDA context creation failed"));
    let context = Rc::new(context);
    let mut session = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));

    let token = TokenId::new(0, Dimension::new(248_320).unwrap()).unwrap();
    let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
    let identity = binding.identity();
    assert_eq!(
        QwenForward::step(&binding, token, position, &mut session),
        Err(Error::Unsupported(Stage::Output))
    );

    // Verify rollback in a no-GPU transaction at the same position. The
    // deliberate error keeps this inspection transaction unpublished.
    let state_probe = session.transact(token, position, &identity, |txn| {
        assert_eq!(txn.input_predecessors()?, [-1, -1]);
        let layers = Dimension::new(u64::from(binding.layer_count()))?;
        for descriptor in binding.ordered_layers() {
            let layer = LayerId::new(u64::from(descriptor.index()), layers)?;
            match descriptor.kind() {
                BoundLayerKind::Gdn => assert_eq!(txn.gdn_prior(layer)?.next_position(), 0),
                BoundLayerKind::Qsa => assert_eq!(txn.qsa_prior(layer)?.next_position(), 0),
            }
        }
        assert_eq!(txn.ple_prior()?.next_position(), 0);
        Err(Error::NonFinite)
    });
    assert_eq!(state_probe, Err(Error::NonFinite));
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[test]
#[ignore = "requires exact pinned shards, qualified QSA assets and an available NVIDIA GPU"]
fn pinned_artifact_two_tokens_finish_all_layers_and_commit_state() {
    use crate::model_binding::qwen4exp_input::ModelBinding;
    use leleka_cuda_driver::Driver;
    use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
    use std::{env, path::PathBuf, rc::Rc};

    let path = |name| {
        env::var_os(name)
            .map(PathBuf::from)
            .expect("missing pinned test path")
    };
    // Neither the supplied path nor the test can override the model identity.
    let shard0 = VerifiedGgufFile::open(
        &path("LELEKA_STRA169_IQ3S_SHARD0"),
        "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3",
    )
    .expect("pinned shard 0 verification failed");
    let shard1 = VerifiedGgufFile::open(
        &path("LELEKA_STRA169_IQ3S_SHARD1"),
        "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113",
    )
    .expect("pinned shard 1 verification failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1)
        .unwrap_or_else(|error| panic!("pinned artifact binding failed: {error}"));
    let binding = ModelBinding::from_artifact(artifact).expect("runtime binding failed");
    eprintln!("integration: exact artifact and all role descriptors bound");

    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device selection failed");
    let context = Rc::new(
        device
            .create_context(1024 * 1024 * 1024)
            .expect("CUDA context creation failed"),
    );
    let output =
        OutputStage::load(&binding, context.as_ref()).expect("output head load failed");
    let mut session = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
    let vocabulary = Dimension::new(248_320).unwrap();
    let context_length = crate::qwen_forward::contract::position_dimension();

    // Synthetic public token IDs, never a captured user request. A finite
    // bounded result proves composition only, not independent model parity.
    for (position, id) in [0, 1].into_iter().enumerate() {
        let token = TokenId::new(id, vocabulary).unwrap();
        let position = Position::new(position as u64, context_length).unwrap();
        let greedy =
            QwenForward::step_with_output(&binding, token, position, &mut session, &output)
                .unwrap_or_else(|error| {
                    panic!("full forward at {} failed: {error:?}", position.get())
                });
        assert!(greedy.get() < 248_320);
        eprintln!(
            "integration: 48 layers and finite head completed at {}, greedy={}",
            position.get(),
            greedy.get()
        );
    }
    let identity = binding.identity();
    let inspected = session.transact(
        TokenId::new(1, vocabulary).unwrap(),
        Position::new(2, context_length).unwrap(),
        &identity,
        |txn| {
            assert_eq!(txn.input_predecessors()?, [0, 1]);
            assert_eq!(txn.ple_prior()?.next_position(), 2);
            let layers = Dimension::new(u64::from(binding.layer_count()))?;
            for descriptor in binding.ordered_layers() {
                let layer = LayerId::new(u64::from(descriptor.index()), layers)?;
                match descriptor.kind() {
                    BoundLayerKind::Gdn => assert_eq!(txn.gdn_prior(layer)?.next_position(), 2),
                    BoundLayerKind::Qsa => assert_eq!(txn.qsa_prior(layer)?.next_position(), 2),
                }
            }
            Err(Error::NonFinite) // Never publish the inspection transaction.
        },
    );
    assert_eq!(inspected, Err(Error::NonFinite));
}
