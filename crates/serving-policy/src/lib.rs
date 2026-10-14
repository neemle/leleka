//! Pure Rust ports of the Original Strata serving-layer policies (`engine/strata/serve/*.py` and the
//! host-side parts of `src/program/generate.cpp`). No I/O, no async runtime, no `unsafe`.
//!
//! Each module cites the Original code it transcribes and is tested against fixtures produced by running
//! that code (see `control-plane/tests/golden/gen_goldens.py` and `oracle/`).

pub mod fixed;
pub mod reasoning;
pub mod shared;
