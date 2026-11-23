//! Pure Rust ports of the Original Strata serving-layer policies (`Strata 41cf05a0, serve/*.py` and the
//! host-side parts of `src/program/generate.cpp`). No I/O, no async runtime, no `unsafe`.
//!
//! Each module cites the Original code it transcribes and is tested against fixtures produced by running
//! that code (see `control-plane/tests/golden/gen_goldens.py` and `oracle/`).

pub mod cors;
pub mod cvec;
pub mod fixed;
pub mod idle;
pub mod reasoning;
pub mod shared;
pub mod stop;
pub mod stride;
pub mod timings;
pub mod vision;
pub mod watchdog;
