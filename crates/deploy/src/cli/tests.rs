//! Unit tests of the `leleka` command-line parser: flag syntax and per-command flag tables, and the arguments of
//! `reconfigure`, parsed against a fake environment (root or not, home directory).

use super::*;

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn parse_as(root: bool, args: &[&str]) -> Result<Command, String> {
    parse(
        &strings(args),
        &Environment {
            root,
            home: Some("/home/para".into()),
            var: crate::env_settings::nothing,
        },
    )
}

mod flags;
mod reconfigure_args;
