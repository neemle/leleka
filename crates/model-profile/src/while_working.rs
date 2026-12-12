//! What the host is asked to keep up while model work (load, prefill, decode) runs. The machine itself is always kept
//! from sleeping during work; a profile can only add to that. Nothing here changes a system setting.

use serde::Deserialize;

/// The `while_working` section of a profile. Every switch is off when the section or the key is absent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WhileWorking {
    /// Also hold the screen on while work runs. THE SCREEN STAYS ON, SO THE IDLE LOCK THAT FOLLOWS IT TURNING OFF DOES
    /// NOT START: an unattended machine stays unlocked for as long as it works. A screen saver or an inactivity policy
    /// may still lock it. It does not stop a GPU power cap.
    #[serde(default)]
    pub keep_display_on_and_block_idle_lock: bool,
}
