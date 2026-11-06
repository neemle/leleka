//! Tests of tests by topic (moved out of the test file by STRA-338): what_is_not_superseded, disabled_caches_store_nothing, take_out_of_range_is_none_and_prefix_len_is_generic_over_token_types, struct_sizes_match_the_64_bit_original_layout.

#[allow(unused_imports)]
use super::*;


#[test]
fn what_is_not_superseded() {
    let mut cache = ConversationCache::new(1 << 20, 8);
    let mut other = image(&[1, 2, 3, 4, 50, 51, 52]);
    other.checkpoints = vec![cp(&[1, 2, 3, 4]), cp(&[1, 2, 3, 4, 50, 51])];
    cache.put(other, 0).unwrap();
    cache.put(image(&[1, 2, 3, 4, 7, 7]), 0).unwrap(); // no checkpoints
    let mut steered = image_mode(&[1, 2, 3, 4, 60, 61], false);
    steered.checkpoints = vec![cp(&[1, 2, 3, 4, 60])];
    cache.put(steered, 0).unwrap();
    let mut branch = image(&[1, 2, 3, 4, 60, 70, 71]);
    branch.checkpoints = vec![cp(&[1, 2, 3, 4]), cp(&[1, 2, 3, 4, 60, 70])];
    cache.put(branch, 0).unwrap();
    let mut incoming = image(&[1, 2, 3, 4, 60, 80, 81]);
    incoming.checkpoints = vec![cp(&[1, 2, 3, 4]), cp(&[1, 2, 3, 4, 60])];
    assert!(
        cache.put(incoming, 0).is_ok(),
        "park a conversation sharing roots with all of them"
    );
    assert!(
        cache.size() == 5 && cache.superseded() == 0,
        "none of them is superseded"
    );
    let mut same_state = image(&[1, 2, 3, 4, 60, 70]); // live equal to the branch's deepest point
    same_state.checkpoints = vec![cp(&[1, 2, 3, 4])];
    assert!(
        cache.put(same_state, 0).is_ok() && cache.superseded() == 1 && cache.size() == 5,
        "the live state equal to an entry's deepest checkpoint supersedes it"
    );
    let mut huge = image(&[1, 2, 3, 4, 60, 80]);
    huge.checkpoints = vec![cp(&[1, 2, 3, 4]), cp(&[1, 2, 3, 4, 60])];
    huge.live.gdn = vec![0; 2 << 20];
    assert!(
        cache.put(huge, 0).is_err() && cache.size() == 5 && cache.superseded() == 1,
        "an oversized put drops nothing"
    );
}

#[test]
fn disabled_caches_store_nothing() {
    let disabled = ConversationCache::<SavedConversation>::new(0, 4);
    let no_slots = ConversationCache::<SavedConversation>::new(1024, 0);
    assert!(
        !disabled.enabled() && !no_slots.enabled(),
        "both disable switches"
    );
    let (mut disabled, mut no_slots) = (disabled, no_slots);
    assert!(
        disabled.put(image(&[1, 2, 3]), 0).is_err()
            && no_slots.put(image(&[1, 2, 3]), 0).is_err()
    );
    assert_eq!(
        disabled.best(&A, &[], true).tokens,
        0,
        "disabled cache has no matches"
    );
    assert!(!disabled.make_room(0, 0) && !disabled.can_fit(0, 0));
    disabled.retain(exact_kv_layers(), 4);
    assert_eq!(
        disabled.retained_bytes(),
        0,
        "a disabled cache retains nothing"
    );
}

#[test]
fn take_out_of_range_is_none_and_prefix_len_is_generic_over_token_types() {
    let mut cache = ConversationCache::new(1024, 2);
    assert!(cache.take(0).is_none());
    cache.put(image(&[1, 2, 3]), 0).unwrap();
    assert!(cache.take(1).is_none());
    assert_eq!(cache.best(&[1u32, 2, 3, 4], &[], true).tokens, 3);
    assert_eq!(cache.best(&[1i32, 2, 3, 4], &[], true).tokens, 3);
    assert_eq!(
        cache.best(&[1i64, 2, 4, 4], &[], true).tokens,
        0,
        "diverging token"
    );
    assert_eq!(B.len(), 4);
}

#[test]
fn struct_sizes_match_the_64_bit_original_layout() {
    // The accounting charges sizeof(ConversationCheckpoint)/sizeof(ConversationKv)
    // per directory slot; the C++ harness prints 200 and 216 on LP64.
    assert_eq!(size_of::<ConversationCheckpoint>(), 200);
    assert_eq!(size_of::<ConversationKv>(), 216);
    assert_eq!(size_of::<ConversationImageKey>(), 16);
}
