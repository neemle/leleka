//! Run mode resolution.

#[allow(unused_imports)]
use super::*;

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
    assert_eq!(
        resolve_mode(ModeChoice::Auto, &facts, true),
        Mode::Systemd(UnitScopeTag::User)
    );
    assert_eq!(
        resolve_mode(ModeChoice::Auto, &facts, false),
        Mode::Foreground
    );
    facts.systemd_system = false;
    assert_eq!(
        resolve_mode(ModeChoice::Auto, &facts, true),
        Mode::Foreground
    );
    assert_eq!(resolve_mode(ModeChoice::None, &facts, true), Mode::None);
    let _ = Dirs {
        prefix: "/".into(),
        state: "/".into(),
        assets: "/".into(),
    };
}
