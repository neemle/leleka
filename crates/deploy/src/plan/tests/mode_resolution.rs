//! Run mode resolution.

use super::{Dirs, Facts, Mode, ModeChoice, UnitScopeTag, resolve_mode};

#[test]
fn mode_resolution() {
    let mut facts = Facts {
        root: true,
        systemd_system: true,
        ..Facts::default()
    };
    facts.tools.insert("systemctl".into(), true);
    assert_eq!(
        resolve_mode(ModeChoice::Auto, &facts, false),
        Mode::Systemd(UnitScopeTag::System)
    );
    facts.root = false;
    check_user_and_foreground_choices(&mut facts);
    let _ = Dirs {
        prefix: "/".into(),
        state: "/".into(),
        assets: "/".into(),
    };
}

fn check_user_and_foreground_choices(facts: &mut Facts) {
    assert_eq!(
        resolve_mode(ModeChoice::Auto, facts, true),
        Mode::Systemd(UnitScopeTag::User)
    );
    assert_eq!(
        resolve_mode(ModeChoice::Auto, facts, false),
        Mode::Foreground
    );
    facts.systemd_system = false;
    assert_eq!(
        resolve_mode(ModeChoice::Auto, facts, true),
        Mode::Foreground
    );
    assert_eq!(resolve_mode(ModeChoice::None, facts, true), Mode::None);
}
