//! Pins the MTP chain of zero (STRA-409, the target-only baseline of a model without a usable draft): the controller
//! drafts nothing, every window is the committed token alone, the text is the greedy one and no draft work is asked of
//! the engine.

use super::{Fake, OriginalSpecController, config, drive, expected, prompt};

#[test]
fn a_chain_of_zero_runs_one_row_windows_and_drafts_nothing() {
    for max_t in [2usize, 4, 8] {
        let p = prompt(6);
        let mut e = Fake::new(&p[..5]);
        let mut c = OriginalSpecController::new(config(max_t, 1, 0)).unwrap();
        c.begin_request(&p, 20, 0.0, &[]).unwrap();
        let out = drive(&mut c, &mut e, &mut || false).unwrap();
        c.finish_request(&mut e).unwrap();
        assert_eq!(out, expected(&p, 20), "max_t {max_t}: the greedy text");
        assert_eq!(e.count("verify"), 20, "max_t {max_t}: one window per token");
        assert_eq!((e.count("seed"), e.count("chain"), e.count("replay")), (0, 0, 0), "max_t {max_t}: no draft work");
    }
}

#[test]
fn the_text_does_not_depend_on_the_widest_window_when_nothing_is_drafted() {
    let p = prompt(6);
    let texts: Vec<Vec<i32>> = [2usize, 4, 8]
        .iter()
        .map(|&max_t| {
            let mut e = Fake::new(&p[..5]);
            let mut c = OriginalSpecController::new(config(max_t, 1, 0)).unwrap();
            c.begin_request(&p, 30, 0.0, &[]).unwrap();
            drive(&mut c, &mut e, &mut || false).unwrap()
        })
        .collect();
    assert!(texts.windows(2).all(|pair| pair[0] == pair[1]));
}
