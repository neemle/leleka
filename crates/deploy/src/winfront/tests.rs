//! Unit test of the route choice of `leleka.exe`: the route flag wins over the environment and is removed from the
//! arguments forwarded to the engine side.

use super::*;

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[test]
fn the_route_flag_wins_over_the_environment_and_is_removed() {
    let (route, rest) =
        split_route(&strings(&["up", "--native", "--gpu", "0"]), Some("wsl")).unwrap();
    assert_eq!(
        (route, rest),
        (Some(Route::Native), strings(&["up", "--gpu", "0"]))
    );
    let (route, _) = split_route(&strings(&["up"]), Some("wsl")).unwrap();
    assert_eq!(route, Some(Route::Wsl));
    let (route, _) = split_route(&strings(&["up"]), None).unwrap();
    assert_eq!(route, None);
    assert!(split_route(&strings(&["up"]), Some("docker")).is_err());
}
