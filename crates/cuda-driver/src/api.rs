//! Closed optional asynchronous owned-copy ABI. Loaded only by the new API.
//! CUDA Driver 12.8 memory/stream/event ABI: registered host ranges remain owned
//! until a successfully recorded event completes; NOT_READY is not success.
use crate::{Error, Result};

#[derive(Clone, Copy)]
pub(crate) struct Stream(pub(crate) usize);
#[derive(Clone, Copy)]
pub(crate) struct Event(pub(crate) usize);

#[derive(Clone, Copy, Default)]
pub(crate) struct MappedCopyArguments {
    pub(crate) source: u64,
    pub(crate) count: u64,
    pub(crate) destination: u64,
    pub(crate) words: i64,
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod driver_backed;
#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use driver_backed::AsyncApi;

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct AsyncApi;

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
pub(crate) use driver_backed::{MappedApi, page_size};
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct MappedApi;

mod async_api;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
#[allow(unused_imports)]
pub(crate) use async_api::page_size;
