use super::*;

type Calls = Arc<Mutex<Vec<(bool, KeepUp)>>>;

/// Records every request (`true`) and release (`false`); `refuse` makes each request fail.
struct Recording {
    calls: Calls,
    refuse: bool,
}

impl PowerRequests for Recording {
    fn request(&self, what: KeepUp) -> bool {
        self.calls.lock().unwrap().push((true, what));
        !self.refuse
    }
    fn release(&self, what: KeepUp) {
        self.calls.lock().unwrap().push((false, what));
    }
}

fn recording(refuse: bool) -> (Arc<HostActivity>, Calls) {
    let calls = Calls::default();
    (HostActivity::new(Box::new(Recording { calls: Arc::clone(&calls), refuse })), calls)
}

fn taken(calls: &Calls) -> Vec<(bool, KeepUp)> {
    std::mem::take(&mut calls.lock().unwrap())
}

const ASK: (bool, KeepUp) = (true, KeepUp::Machine);
const FREE: (bool, KeepUp) = (false, KeepUp::Machine);
const ASK_DISPLAY: (bool, KeepUp) = (true, KeepUp::Display);
const FREE_DISPLAY: (bool, KeepUp) = (false, KeepUp::Display);

#[test]
fn the_first_holder_asks_once_and_the_last_one_releases() {
    let (activity, calls) = recording(false);
    assert!(taken(&calls).is_empty());
    let first = activity.hold();
    let second = activity.hold();
    assert_eq!(taken(&calls), [ASK]);
    drop(first);
    assert!(taken(&calls).is_empty(), "one unit of work is still in flight");
    drop(second);
    assert_eq!(taken(&calls), [FREE]);
    drop(activity.hold());
    assert_eq!(taken(&calls), [ASK, FREE], "idle then busy again");
}

#[test]
fn an_early_error_return_releases() {
    fn fails(activity: &Arc<HostActivity>) -> Result<(), ()> {
        let _awake = activity.hold();
        Err(())
    }
    let (activity, calls) = recording(false);
    assert!(fails(&activity).is_err());
    assert_eq!(taken(&calls), [ASK, FREE]);
}

#[test]
fn a_panic_while_working_releases() {
    let (activity, calls) = recording(false);
    let worker = Arc::clone(&activity);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _awake = worker.hold();
        panic!("work failed");
    }));
    assert!(outcome.is_err());
    assert_eq!(taken(&calls), [ASK, FREE]);
}

#[test]
fn the_display_is_left_alone_unless_wanted() {
    let (activity, calls) = recording(false);
    drop(activity.hold());
    assert_eq!(taken(&calls), [ASK, FREE]);
    activity.keep_display_on_while_working(true);
    assert!(taken(&calls).is_empty(), "nothing is held while idle");
    drop(activity.hold());
    assert_eq!(taken(&calls), [ASK, ASK_DISPLAY, FREE, FREE_DISPLAY]);
}

#[test]
fn a_display_choice_made_during_work_applies_to_it() {
    let (activity, calls) = recording(false);
    let awake = activity.hold();
    activity.keep_display_on_while_working(true);
    assert_eq!(taken(&calls), [ASK, ASK_DISPLAY]);
    activity.keep_display_on_while_working(false);
    assert_eq!(taken(&calls), [FREE_DISPLAY]);
    drop(awake);
    assert_eq!(taken(&calls), [FREE]);
}

#[test]
fn a_refused_request_is_not_released() {
    let (activity, calls) = recording(true);
    drop(activity.hold());
    assert_eq!(taken(&calls), [ASK]);
}
