//! Unit tests of the preview preparation: conversion of small GGUF files, the supported source kinds, overlays, PLE
//! partitioning, and sharded and streamed archives with their verification and tampering checks.

mod convert;
mod fixtures;
mod overlay;
mod ple_partition;
mod sharded;
mod source_kinds;
