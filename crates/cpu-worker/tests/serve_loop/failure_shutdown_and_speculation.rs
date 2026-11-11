//! Engine failure, quit, a broken output pipe, and speculative decoding with rollback.

#[allow(unused_imports)]
use super::*;

#[test]
fn an_engine_failure_becomes_an_err_line_and_the_next_request_still_runs() {
    let mut mock = Mock::new();
    mock.fail_at = Some(3);
    let s = Session::start(mock);
    s.send("GEN 5 1,2,3");
    s.out.wait_for("ERR", |l| l.iter().any(|x| x.starts_with("ERR ")));
    s.send("GEN 1 5,6");
    s.out.wait_for("DONE", |l| l.iter().any(|x| x.starts_with("DONE")));
    let lines = s.finish();
    assert!(lines.iter().any(|l| l == "ERR engine exploded"));
    assert_eq!(s_done(&lines), 1);
}

#[test]
fn quit_ends_the_loop_without_waiting_for_more_input() {
    let s = Session::start(Mock::new());
    s.send("GEN 1 1,2");
    s.out.wait_for("DONE", |l| l.iter().any(|x| x.starts_with("DONE")));
    assert_eq!(s.done_count(), 1);
    s.send("QUIT");
    // the sender stays open: serve must return on QUIT alone
    let handle = s.handle;
    let deadline = Instant::now() + Duration::from_secs(10);
    let handle = handle.unwrap();
    while !handle.is_finished() {
        assert!(Instant::now() < deadline, "serve did not return after QUIT");
        std::thread::sleep(Duration::from_millis(5));
    }
    handle.join().unwrap().unwrap();
}

#[test]
fn a_broken_output_pipe_ends_serving_with_an_error() {
    struct Broken;
    impl Write for Broken {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "gone"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut mock = Mock::new();
    let result = serve(&mut mock, BufReader::new(&b"GEN 1 1\n"[..]), Broken, &[9], 1);
    assert!(result.is_err());
}

#[test]
fn speculative_decoding_emits_exactly_the_tokens_plain_decoding_does() {
    for request in [
        "GEN 300 1,2,3,4,5,6,7,8",
        "GEN 300 temperature=0.8 seed=7 1,2,3,4,5,6,7,8",
        "GEN 300 temperature=1.5 top_p=0.9 seed=99 4,4,4,1,2,3",
    ] {
        let (plain, plain_counts) = run_hashing(false, request);
        let (speculative, counts) = run_hashing(true, request);
        assert_eq!(plain.len(), 300, "{request}");
        assert_eq!(speculative, plain, "{request}");
        assert_eq!(plain_counts, (0, 0));
        assert!(counts.0 > 0, "no draft was ever verified for {request}");
    }
}

#[test]
fn wrong_drafts_are_rolled_back_out_of_the_cache() {
    // low-temperature sampling follows the hash, so repeated contexts mostly match, but the second choice is taken
    // now and then; the rollback must leave the cache consistent for the run to equal the plain one
    let request = "GEN 400 temperature=1.0 seed=3 0,1,2,3,0,1,2,3,0,1,2,3";
    let (plain, _) = run_hashing(false, request);
    let (speculative, counts) = run_hashing(true, request);
    assert_eq!(speculative, plain);
    assert!(counts.1 > 0, "no draft was ever rejected: {counts:?}");
}
