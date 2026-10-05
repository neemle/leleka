# Leleka / Strata Next

Leleka is the independent Rust NVIDIA inference runtime being developed from
this repository. The complete tracked Strata Next source tree was imported from
`paveldhq/strata-next` commit
`1263e88f8947b9796924eb7e8d8d7af08b589049`; see `docs/upstream.md` for the
pinned Strata engine provenance. The imported desktop application, Rust control
plane, deployment code, model tooling, tests, and reference engine are all here.

The migration is staged: Leleka must eventually run without a Strata process,
Strata source, Python, or a separately installed CUDA Toolkit on the target
host. Until the replacement passes the same protocol, model-quality, and
operational gates, Strata remains the behavior baseline. No model family or
performance gain is claimed for Leleka until its real-model gates pass.

## Repository layout

- `crates/backend-api/` — Leleka's versioned Rust backend contract.
- `desktop/`, `desktop-core/` — current desktop application and its Rust core.
- `control-plane/` — current Rust API, Responses handling, and worker supervisor.
- `engine/strata/` — pinned upstream Strata reference; retained during migration.
- `gpu/` — experimental optimization components, including KAR.
- `integrations/`, `manifests/`, `deploy/`, `scripts/` — client integration,
  model profiles, packaging, and development/test tooling.
- `PROJECT_CHARTER.md`, `docs/` — requirements, provenance, decisions, and
  performance/quality gates.

Model weights, request captures, credentials, local logs, and generated build
artifacts remain outside Git or under ignored paths.

## Current Leleka scope

The Leleka implementation currently defines a backend contract for model
identity, capability declarations, loading, generation, cancellation, unloading,
typed output events, and exactly-one terminal stream behavior. It has no
inference backend or CUDA integration yet. The repository also contains the
existing Strata Next desktop and control-plane implementations as migration
source; their presence does not mean Leleka can serve a model independently.

## Development

Run the Rust workspace tests and lint:

```sh
cargo test --workspace --locked
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

For the Linux release requirements, see [PROJECT_CHARTER.md](PROJECT_CHARTER.md)
and [the independent engine design](docs/architecture/independent-nvidia-engine.md).
