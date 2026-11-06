//! Black-box and flow tests with a test double for the runtime programs (no GPU, no model).
//! Run with `cargo test -p leleka-deploy --features test-fakes`.
#![cfg(all(target_os = "linux", feature = "test-fakes"))]

mod dry_run_and_usage;
mod engine_supervision;
mod expert_profile_install;
mod harness;
mod reconfigure_flow;
mod sealed_archive;
mod supervisor_lifecycle;
mod up_flow;
mod verify_commands;
