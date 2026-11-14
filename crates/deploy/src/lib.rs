//! `leleka`: deploy and run the Leleka runtime (engine + gateway + API) with one command.
//!
//! No Python, no shell glue at run time: `leleka up` preflights the host, fetches and verifies the model, builds the
//! KAR archive, installs the binaries, writes the configuration, starts the service and waits for readiness;
//! `leleka run` is the supervisor that the systemd unit (or a terminal) executes. See `docs/deploy.md`.
pub mod app;
pub mod cli;
pub mod config;
pub mod doctor;
pub mod env_settings;
pub mod expert_profile;
pub mod facts;
pub mod http;
pub mod layout;
pub mod logs;
pub mod logview;
pub mod manifest;
pub mod plan;
pub mod preflight;
pub mod profile;
pub mod reconfigure;
pub mod resources;
pub mod sealed;
pub mod service;
pub mod steps;
pub mod supervisor;
pub mod units;
pub mod watchdog;
pub mod winfront;
pub mod winservice;
#[cfg(windows)]
pub mod winsys;
pub mod wsl;
