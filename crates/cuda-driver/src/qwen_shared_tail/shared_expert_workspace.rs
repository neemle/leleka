//! Groups the submodules `shared_expert_workspace_append_close`, `shared_expert_workspace_bring_up`, `shared_expert_...
//! Split out of `qwen_shared_tail` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "shared_expert_workspace/shared_expert_workspace_append_close.rs"]
mod shared_expert_workspace_append_close;
#[path = "shared_expert_workspace/shared_expert_workspace_bring_up.rs"]
mod shared_expert_workspace_bring_up;
#[path = "shared_expert_workspace/shared_expert_workspace_compose.rs"]
mod shared_expert_workspace_compose;
#[path = "shared_expert_workspace/shared_phases.rs"]
mod shared_phases;
