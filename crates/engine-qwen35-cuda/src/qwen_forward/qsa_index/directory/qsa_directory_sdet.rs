//! Pins the persistent `Directory` at its 65536-entry limit: successors share their retained roots and payloads
//! (Rc identity), and iteration, replacement and fork of any earlier version leave the other versions unchanged.

use super::{Directory, Error, MAX_ENTRIES};
use std::rc::Rc;

#[test]
fn persistent_directory_boundaries_preserve_retained_roots_and_payload_identity() {
    let empty = Directory::<u32>::new();
    check_empty(&empty);
    let payloads: Vec<_> = (0..65536u32).map(Rc::new).collect();
    let (directory, retained) = grow(&empty, &payloads);
    assert_eq!(MAX_ENTRIES, 65536);
    assert_eq!(directory.len(), 65536);
    assert!(directory.get(65536).is_none());
    assert!(directory.get(usize::MAX).is_none());
    check_shared_root(&directory, &payloads);

    for prior in &retained {
        check_iteration(prior, &payloads);
        check_replacement(prior, &payloads);
        if prior.len() < 65536 {
            check_fork(prior, &payloads);
        }
    }
    assert!(empty.is_empty());
    assert!(empty.root.is_none());
    assert_eq!(directory.iter().len(), 65536);
    assert!(Rc::ptr_eq(directory.get(65535).unwrap(), &payloads[65535]));
}

fn check_empty(empty: &Directory<u32>) {
    assert!(empty.is_empty());
    assert_eq!(empty.iter().len(), 0);
    assert!(empty.get(0).is_none());
    assert!(matches!(empty.replace_last(Rc::new(9)), Err(Error::InvalidDimension)));
}

/// A clone shares the root and the payloads; a full directory refuses another append and keeps its root.
fn check_shared_root(directory: &Directory<u32>, payloads: &[Rc<u32>]) {
    let root = directory.root.as_ref().unwrap();
    let payload_refs = Rc::strong_count(&payloads[65535]);
    let clone = directory.clone();
    assert!(Rc::ptr_eq(root, clone.root.as_ref().unwrap()));
    assert_eq!(Rc::strong_count(&payloads[65535]), payload_refs);
    assert!(matches!(directory.appended(Rc::new(7)), Err(Error::InvalidDimension)));
    assert!(Rc::ptr_eq(root, directory.root.as_ref().unwrap()));
}

/// Every payload appended in turn; the directories at the interesting lengths are retained.
fn grow(empty: &Directory<u32>, payloads: &[Rc<u32>]) -> (Directory<u32>, Vec<Directory<u32>>) {
    let mut directory = empty.clone();
    let mut retained = Vec::new();
    for (index, value) in payloads.iter().enumerate() {
        directory = directory.appended(Rc::clone(value)).unwrap();
        let length = index + 1;
        if [63, 64, 65, 4095, 4096, 4097, 65535, 65536].contains(&length) {
            retained.push(directory.clone());
            assert_eq!(directory.len(), length);
            assert!(directory.get(length).is_none());
            assert!(Rc::ptr_eq(directory.get(index).unwrap(), value));
        }
    }
    (directory, retained)
}

fn check_iteration(prior: &Directory<u32>, payloads: &[Rc<u32>]) {
    let mut iter = prior.iter();
    assert_eq!(iter.size_hint(), (prior.len(), Some(prior.len())));
    for (index, expected) in payloads[..prior.len()].iter().enumerate() {
        assert_eq!(iter.len(), prior.len() - index);
        let value = iter.next().unwrap();
        assert_eq!(**value, index as u32);
        assert!(Rc::ptr_eq(value, expected));
    }
    assert_eq!(iter.len(), 0);
    assert!(iter.next().is_none());
    assert!(iter.next().is_none());
}

fn check_replacement(prior: &Directory<u32>, payloads: &[Rc<u32>]) {
    let replacement = Rc::new(900000u32);
    let replaced = prior.replace_last(Rc::clone(&replacement)).unwrap();
    assert_eq!(replaced.len(), prior.len());
    assert!(Rc::ptr_eq(replaced.get(prior.len() - 1).unwrap(), &replacement));
    assert!(Rc::ptr_eq(prior.get(prior.len() - 1).unwrap(), &payloads[prior.len() - 1]));
    for (actual, expected) in replaced.iter().take(prior.len() - 1).zip(payloads) {
        assert!(Rc::ptr_eq(actual, expected));
    }
}

fn check_fork(prior: &Directory<u32>, payloads: &[Rc<u32>]) {
    let extra = Rc::new(800000u32);
    let fork = prior.appended(Rc::clone(&extra)).unwrap();
    assert_eq!(fork.len(), prior.len() + 1);
    assert!(Rc::ptr_eq(fork.get(prior.len()).unwrap(), &extra));
    assert!(prior.get(prior.len()).is_none());
    for (actual, expected) in fork.iter().take(prior.len()).zip(payloads) {
        assert!(Rc::ptr_eq(actual, expected));
    }
}
