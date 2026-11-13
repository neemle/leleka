//! Groups the submodules `draft_rounds`, `original_mtp_actor_adopt_loaded`.
//! Split out of `loaded` to keep its files under the line limit.

#[allow(unused_imports)]
use super::*;

#[path = "original_mtp_actor/draft_rounds.rs"]
mod draft_rounds;
#[path = "original_mtp_actor/original_mtp_actor_adopt_loaded.rs"]
mod original_mtp_actor_adopt_loaded;
