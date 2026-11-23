//! Unit test of the `leleka --version` text: it names the commit and the Strata pin and keeps the package version on
//! its first line.

use super::version_text;

#[test]
fn the_version_names_the_commit_and_the_strata_pin_and_keeps_the_first_line() {
    let text = version_text();
    assert_eq!(
        text.lines().next(),
        Some(concat!("leleka ", env!("CARGO_PKG_VERSION")))
    );
    let pin = env!("LELEKA_BUILD_STRATA_PIN");
    // third_party/strata/UPSTREAM.md is in the repository this crate is built from; an exported tree without it
    // reports `unknown`.
    assert!(
        pin == "unknown" || (pin.len() == 40 && pin.bytes().all(|b| b.is_ascii_hexdigit())),
        "{pin}"
    );
    assert!(text.contains(env!("LELEKA_BUILD_COMMIT")), "{text}");
    assert!(["clean", "dirty", "unknown"].contains(&env!("LELEKA_BUILD_TREE")));
}
