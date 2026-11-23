//! Offline tooling ported from `Strata 41cf05a0, tools/*.py`, byte for byte, with no Python at run time.
//!
//! | Rust module        | Python oracle                | what it writes                                        |
//! |--------------------|------------------------------|-------------------------------------------------------|
//! | `embd_bf16_pack`   | `tools/embd_bf16_pack.py`    | one-tensor BF16 token-embedding GGUF                  |
//! | `ple_fp8_pack`     | `tools/ple_fp8_pack.py`      | one-tensor FP8 PLE table GGUF with `strata.ple.*` KVs |
//! | `draft_vocab`      | `tools/draft_vocab.py`       | int32 token-id subset for the MTP draft head          |
//! | `make_profile`     | `tools/make_profile.py`      | `STRP` v1 expert-cache profile                        |
//! | `mtp_rt`           | `tools/mtp_rt.py`            | MTP `experts.bin`, `dense.bin`, `dense.txt`           |
//!
//! Differential harness: `scripts/offline/diff_tools.py` runs each oracle and the matching `leleka-api tools`
//! subcommand on synthetic inputs and compares every output byte. Offline conversion only; production serving
//! never links this crate's CLI paths into a request path.

pub mod cli;
pub mod draft_vocab;
pub mod gguf_write;
pub mod half;
pub mod make_profile;
pub mod mtp_rt;
pub mod packs;
pub mod safetensors;

pub type Error = Box<dyn std::error::Error>;
pub type Result<T> = std::result::Result<T, Error>;
