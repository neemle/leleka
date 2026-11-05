//! Bounded, whole-completion tool semantics for the experimental native adapter.
//! This module performs no publication or execution and mints no identifiers.
use std::collections::{HashMap, HashSet};
use std::io::{self, Write};

use serde_json::{Value, json};

use crate::runtime_prompt::{Effort, Message, Role};
use crate::runtime_tool_catalog::{Catalog, alias};
use crate::runtime_tool_parser::{self, Segment};

const REQUEST_LIMIT: usize = 1024 * 1024;
const OUTPUT_LIMIT: usize = 8 * 1024 * 1024;
const TOOL_LIMIT: usize = 128;
const ITEM_LIMIT: usize = 1024;

pub struct ToolPlan {
    pub prompt: String,
    pub max_output_tokens: u32,
    pub policy: ToolPolicy,
    pub sampling: leleka_sampler_ref::params::FixedPoint,
}

pub enum ValidatedSegment {
    Text(String),
    Call(Value),
}

pub struct ToolPolicy {
    catalog: Catalog,
    identities: HashMap<String, Identity>,
    schemas: HashMap<String, jsonschema::Validator>,
    choice: Choice,
    parallel: bool,
}

struct Identity {
    name: String,
    namespace: Option<String>,
    custom: bool,
}

enum Choice {
    None,
    Auto,
    Required,
    Forced(String),
    Allowed {
        required: bool,
        names: HashSet<String>,
    },
}

struct Count(usize);

struct Pending {
    id: String,
    custom: bool,
    markup: String,
    output: Option<String>,
}

mod fields;
#[allow(unused_imports)]
pub use fields::*;
mod impl_toolpolicy;
#[allow(unused_imports)]
pub use impl_toolpolicy::*;
mod impl_write_for_count;
#[allow(unused_imports)]
pub use impl_write_for_count::*;
mod history;
#[allow(unused_imports)]
pub use history::*;
