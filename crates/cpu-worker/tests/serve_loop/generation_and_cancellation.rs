//! Streaming a generation to its stop token or budget, prefix reuse, cancellation by stop, and reported errors.

#[allow(unused_imports)]
use super::*;

#[test]
fn a_generation_streams_tokens_until_the_stop_token() {
    let s = Session::start(Mock::new());
    s.send("GEN 50 4,5,6");
    s.out.wait_for("DONE", |l| l.iter().any(|x| x.starts_with("DONE")));
    let lines = s.finish();
    assert_eq!(lines[0], "READY 64 stop");
    assert!(lines.contains(&"PP 2 3".to_string()) && lines.contains(&"PP 3 3".to_string()));
    assert!(lines.contains(&"REUSED 0".to_string()));
    // 7, 8, 9: the stop token is emitted and ends the generation
    assert_eq!(tokens(&lines), vec![7, 8, 9]);
    let done = lines.last().unwrap();
    let fields: Vec<&str> = done.split_whitespace().collect();
    assert_eq!(&fields[..2], ["DONE", "3"]); // generated
    assert_eq!(fields[2], "3"); // prompt tokens
    assert_eq!(fields[5], "stop");
    assert_eq!(fields[8], "0"); // reused
}

#[test]
fn the_output_budget_ends_a_generation_with_length() {
    let s = Session::start(Mock::new());
    s.send("GEN 2 1,2,3 4");
    s.send("GEN 2 1,2");
    s.out.wait_for("DONE", |l| l.iter().any(|x| x.starts_with("DONE")));
    let lines = s.finish();
    assert!(
        lines.iter().any(|l| l.starts_with("ERR ")),
        "a second token list is refused"
    );
    assert_eq!(tokens(&lines), vec![3, 4]);
    assert!(lines.last().unwrap().contains(" length "));
}

#[test]
fn a_repeated_prefix_is_reused_and_reported() {
    let s = Session::start(Mock::new());
    s.send("GEN 1 1,2,3,4,5,6");
    s.out.wait_for("first DONE", |l| {
        l.iter().filter(|x| x.starts_with("DONE")).count() == 1
    });
    s.send("GEN 1 1,2,3,4,5,6,7,8");
    s.out.wait_for("second DONE", |l| {
        l.iter().filter(|x| x.starts_with("DONE")).count() == 2
    });
    let lines = s.finish();
    let reused: Vec<&String> = lines.iter().filter(|l| l.starts_with("REUSED")).collect();
    assert_eq!(reused, ["REUSED 0", "REUSED 6"]);
    let done: Vec<&String> = lines.iter().filter(|l| l.starts_with("DONE")).collect();
    assert!(done[1].split_whitespace().nth(8) == Some("6"));
}

#[test]
fn stop_cancels_a_running_generation_and_a_stale_stop_is_ignored() {
    let mut mock = Mock::new();
    mock.step_delay = Duration::from_millis(15);
    mock.context = 100_000;
    let s = Session::start(mock);
    s.send("GEN 5000 0");
    s.out
        .wait_for("some tokens", |l| l.iter().filter(|x| x.starts_with("T ")).count() >= 3);
    s.send("STOP");
    s.out
        .wait_for("DONE after STOP", |l| l.iter().any(|x| x.starts_with("DONE")));
    assert!(s.out.lines().last().unwrap().contains(" cancel "));
    // a STOP while idle must not cancel the next request
    s.send("STOP");
    std::thread::sleep(Duration::from_millis(50));
    s.send("GEN 2 1");
    s.out.wait_for("second DONE", |l| {
        l.iter().filter(|x| x.starts_with("DONE")).count() == 2
    });
    let lines = s.finish();
    assert!(lines.last().unwrap().contains(" length "), "{:?}", lines.last());
}

#[test]
fn errors_are_reported_and_the_loop_keeps_serving() {
    let mut mock = Mock::new();
    mock.context = 20;
    let s = Session::start(mock);
    s.send("HELLO");
    s.send("GEN 30 1,2");
    s.send("GEN 1 1,2");
    s.out.wait_for("DONE", |l| l.iter().any(|x| x.starts_with("DONE")));
    let lines = s.finish();
    let errors: Vec<&String> = lines.iter().filter(|l| l.starts_with("ERR ")).collect();
    assert_eq!(errors.len(), 2);
    assert!(errors[0].contains("unknown command"));
    assert!(errors[1].contains("exceed context"));
    assert_eq!(tokens(&lines), vec![3]);
}
