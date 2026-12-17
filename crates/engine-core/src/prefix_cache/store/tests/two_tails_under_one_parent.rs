//! Pins that the lookup and the admission path choose the SAME resume node when two request-end checkpoints of one
//! block both continue a prompt: the deeper of them, whichever was inserted first. The two paths used to have their
//! own selectors, and the admission one took the first tail of the parent's list.

use super::{Consider, G, chain, put, put_tail, put_tail_keeping, store, tokens};

#[test]
fn the_deeper_of_two_matching_tails_is_the_resume_node_of_the_lookup_and_of_the_admission_too() {
    let mut s = store(100_000);
    let a = tokens(1, 2, 8);
    put(&mut s, &a, 3, false);
    // the prompt end of a request, then its decode end: the shorter tail is left standing under the same parent, so
    // it is the FIRST entry of that block's tail list and the deeper one is the second
    assert_eq!(put_tail(&mut s, &a, 3 * G + 3), Consider::Exists);
    put_tail_keeping(&mut s, &a, 3 * G + 7, 3 * G + 3);
    // a request that continues the decode end matches both tails: the same prompt, the same parent, two lengths
    let mut next = a[..3 * G + 7].to_vec();
    next.push(900);
    let deepest = s.longest_match(&next, next.len()).expect("the deeper tail continues this prompt");
    assert_eq!(deepest.tokens, 3 * G + 7, "the lookup took the first tail inserted, not the deepest one");
    assert_eq!(s.deepest_match(&chain(&next, G), &next, next.len()), Some(deepest), "the two paths disagree");
    // and the node admitted from here continues from that same resume point
    assert_eq!(put(&mut s, &next, 4, true), Consider::Exists);
    assert_eq!(s.longest_match(&next, next.len()).unwrap().tokens, 4 * G);
    s.check_invariants();
}
