//! Unit scope and run mode: how the mode follows from the options and the host.

use super::{Facts, Mode, ModeChoice, UnitScope, UnitScopeTag};

impl UnitScopeTag {
    pub fn scope(self) -> UnitScope {
        match self {
            UnitScopeTag::System => UnitScope::System,
            UnitScopeTag::User => UnitScope::User,
        }
    }
}
impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Mode::Systemd(UnitScopeTag::System) => "systemd (system unit)",
            Mode::Systemd(UnitScopeTag::User) => "systemd (user unit)",
            Mode::Foreground => "foreground",
            Mode::None => "prepare only",
        }
    }
}

/// `--mode auto`: root with systemd gets a system unit, a user with a systemd user session a user unit, everything
/// else (WSL without systemd, containers) runs in the foreground.
pub fn resolve_mode(choice: ModeChoice, facts: &Facts, user_session: bool) -> Mode {
    match choice {
        ModeChoice::System => Mode::Systemd(UnitScopeTag::System),
        ModeChoice::User => Mode::Systemd(UnitScopeTag::User),
        ModeChoice::Foreground => Mode::Foreground,
        ModeChoice::None => Mode::None,
        ModeChoice::Auto => {
            if facts.systemd_system && facts.tool("systemctl") {
                if facts.root {
                    Mode::Systemd(UnitScopeTag::System)
                } else if user_session {
                    Mode::Systemd(UnitScopeTag::User)
                } else {
                    Mode::Foreground
                }
            } else {
                Mode::Foreground
            }
        }
    }
}
