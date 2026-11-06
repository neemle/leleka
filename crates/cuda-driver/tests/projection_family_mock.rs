#![cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
use leleka_cuda_driver::{
    DenseFormat as D, Driver, Error, ProjectionKind as K, ProjectionSpec, RoutedFormat as R,
};
use std::{fs, path::PathBuf, process::Command};
const KINDS: [K; 10] = [
    K::Dense(D::Q8_0),
    K::Dense(D::Q4_K),
    K::Routed(R::IQ3_XXS),
    K::Routed(R::IQ3_S),
    K::Routed(R::IQ2_S),
    K::Dense(D::IQ4_NL),
    K::Routed(R::IQ4_NL),
    K::Dense(D::IQ4_XS),
    K::Routed(R::IQ4_XS),
    K::Routed(R::Q2_0),
];

#[path = "projection_family_mock/common_protocol_matrix.rs"]
mod common_protocol_matrix;
#[path = "projection_family_mock/family_public_q8_child.rs"]
mod family_public_q8_child;
