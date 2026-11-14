//! Tests of the sampler chain: top-k rules, repeat penalty on negative and positive logits, greedy and ordering ties
//! by lowest id, penalty window and history, shape checks, per-row counters, temperature zero and min-p.

use super::*;

fn p() -> SamplerParams {
    SamplerParams {
        seed: 7,
        ..SamplerParams::default()
    }
}

#[test]
fn sampled_k_rules() {
    assert_eq!(sampled_k(20, 1000), 20);
    assert_eq!(sampled_k(0, 1000), 64);
    assert_eq!(sampled_k(-5, 1000), 64);
    assert_eq!(sampled_k(63, 1000), 63);
    assert_eq!(sampled_k(64, 1000), 64);
    assert_eq!(sampled_k(65, 1000), 64);
    assert_eq!(sampled_k(20, 8), 8);
}

#[test]
fn repeat_penalty_multiplies_negative_and_divides_positive() {
    let q = SamplerParams {
        penalty_repeat: 2.0,
        ..p()
    };
    assert_eq!(apply_penalties(-3.0, 1, &q), -6.0);
    assert_eq!(apply_penalties(4.0, 1, &q), 2.0);
    assert_eq!(apply_penalties(4.0, 0, &q), 4.0);
    let r = SamplerParams {
        penalty_freq: 0.5,
        penalty_present: 1.5,
        ..p()
    };
    // count 3: 3*0.5 + 1*1.5 = 3.0 off the (unchanged) logit
    assert_eq!(apply_penalties(10.0, 3, &r), 7.0);
}

#[test]
fn greedy_ties_go_to_lowest_index_and_empty_rows_answer_zero() {
    assert_eq!(greedy_pick(&[1.0, 3.0, 3.0, 2.0]), 1);
    assert_eq!(greedy_pick(&[f32::NEG_INFINITY, f32::NAN]), 0);
    assert_eq!(greedy_pick(&[f32::NAN, -1.0]), 1);
}

#[test]
fn selection_is_descending_with_lowest_id_ties() {
    let s = select_topk(&[1.0, 5.0, 5.0, 2.0, 5.0], 4);
    assert_eq!(s.ids, vec![1, 2, 4, 3]);
    assert_eq!(s.logits, vec![5.0, 5.0, 5.0, 2.0]);
}

#[test]
fn selection_sentinel_is_id_zero_neg_inf() {
    let s = select_topk(&[f32::NEG_INFINITY, 1.0, f32::NAN], 3);
    assert_eq!(s.ids, vec![1, 0, 0]);
    assert_eq!(s.logits[0], 1.0);
    assert!(s.logits[1] == f32::NEG_INFINITY && s.logits[2] == f32::NEG_INFINITY);
}

#[test]
fn penalty_window_is_the_tail() {
    let h = [-1, -1, 5, 6, 7];
    assert_eq!(penalty_window(&h, 2), &[6, 7]);
    assert_eq!(penalty_window(&h, 99), &h);
    assert_eq!(penalty_window(&h, 0), &[] as &[i32]);
    assert_eq!(penalty_window(&h, -3), &[] as &[i32]);
}

#[test]
fn history_is_required_when_penalising() {
    let q = SamplerParams {
        penalty_last_n: 4,
        ..p()
    };
    assert_eq!(
        sample_row(&[0.0, 1.0], &[], &q, 0),
        Err(SamplerError::HistoryRequired)
    );
    assert_eq!(
        sample_tokens(&[0.0, 1.0], 1, 2, None, &q),
        Err(SamplerError::HistoryRequired)
    );
}

#[test]
fn shapes_are_checked() {
    assert_eq!(
        sample_tokens(&[0.0; 5], 2, 3, None, &p()),
        Err(SamplerError::LogitsLength {
            expected: 6,
            actual: 5
        })
    );
    assert_eq!(
        sample_tokens(&[0.0; 6], 2, 3, Some((&[0; 5], 3)), &p()),
        Err(SamplerError::HistoryShape {
            expected: 6,
            actual: 5
        })
    );
    assert_eq!(sample_tokens(&[], 0, 3, None, &p()), Ok(vec![]));
    assert_eq!(
        sample_tokens(&[], 1, 0, None, &p()),
        Err(SamplerError::EmptyVocabulary)
    );
}

#[test]
fn counter_advances_per_row_and_batch_equals_singles() {
    let vocab = 16;
    let count = 32;
    let logits = vec![0.0f32; count * vocab];
    let q = SamplerParams {
        top_k: 16,
        top_p: 1.0,
        seed: 123,
        counter: (1 << 32) + 7,
        ..p()
    };
    let batch = sample_tokens(&logits, count, vocab, None, &q).unwrap();
    let singles: Vec<i32> = (0..count)
        .map(|i| {
            let one = SamplerParams {
                counter: q.counter + i as u64,
                ..q
            };
            sample_tokens(&logits[..vocab], 1, vocab, None, &one).unwrap()[0]
        })
        .collect();
    assert_eq!(batch, singles);
    assert!(
        batch.iter().any(|&t| t != batch[0]),
        "uniform logits must vary across draws"
    );
}

#[test]
fn temperature_zero_or_greedy_flag_is_argmax() {
    let l = [0.0, 2.0, 1.0];
    let q = SamplerParams {
        temperature: 0.0,
        ..p()
    };
    assert_eq!(sample_row(&l, &[], &q, 0), Ok(1));
    let g = SamplerParams {
        greedy: true,
        temperature: 1.0,
        ..p()
    };
    assert_eq!(sample_row(&l, &[], &g, 0), Ok(1));
}

#[test]
fn min_p_cuts_a_prefix_of_the_list() {
    let sel = Selection {
        ids: vec![3, 1, 2],
        logits: vec![5.0, 4.9, 0.0],
    };
    let q = SamplerParams {
        top_p: 1.0,
        min_p: 0.5,
        ..p()
    };
    let pick = pick_from_list(&sel, &q, 0);
    assert_eq!(pick.n_keep, 2);
}
