//! Pins the expert group plan: every (row, slot) pair planned once with experts in first-use order, masked GPU
//! entries left out but still validated, bad router output refused, and scatter offsets of each output slot.

#[cfg(test)]
use super::plan_experts;
use super::{Error, ExpertJob, HIDDEN, TOP_K, output_offset, plan_experts_where, scatter, selection};

fn ids(rows: &[[i32; TOP_K]]) -> Vec<i32> {
    rows.iter().flatten().copied().collect()
}

#[test]
fn every_pair_is_planned_exactly_once_and_experts_keep_first_use_order() {
    let a = [5, 1, 9, 2, 3, 4, 6, 7, 8, 0];
    let b = [9, 5, 11, 12, 13, 14, 15, 16, 17, 18];
    let plan = plan_experts(&ids(&[a, b]), 2).unwrap();
    assert_eq!(plan[0], ExpertJob { expert: 5, pairs: vec![(0, 0), (1, 1)] });
    assert_eq!(plan[1], ExpertJob { expert: 1, pairs: vec![(0, 1)] });
    assert_eq!(plan[2], ExpertJob { expert: 9, pairs: vec![(0, 2), (1, 0)] });
    let total: usize = plan.iter().map(|j| j.pairs.len()).sum();
    assert_eq!(total, 20);
    let mut all: Vec<_> = plan.iter().flat_map(|j| j.pairs.iter().copied()).collect();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 20);
    // distinct experts: 10 + 8 new in row 1 (9 and 5 shared)
    assert_eq!(plan.len(), 18);
}

#[test]
fn a_mask_leaves_the_gpu_entries_out_but_still_validates_them() {
    let a = [5, 1, 9, 2, 3, 4, 6, 7, 8, 0];
    let b = [9, 5, 11, 12, 13, 14, 15, 16, 17, 18];
    let mut include = vec![true; 20];
    // expert 5 on the GPU in both rows, expert 9 only in row 0
    include[0] = false;
    include[11] = false;
    include[2] = false;
    let plan = plan_experts_where(&ids(&[a, b]), 2, Some(&include)).unwrap();
    assert!(plan.iter().all(|j| j.expert != 5));
    assert_eq!(plan.iter().find(|j| j.expert == 9).unwrap().pairs, vec![(1, 0)]);
    assert_eq!(plan.iter().map(|j| j.pairs.len()).sum::<usize>(), 17);
    // a repeat is refused even inside a masked entry
    let mut bad = a;
    bad[1] = 5;
    assert_eq!(plan_experts_where(&ids(&[bad]), 1, Some(&[false; 10])), Err(Error::InvalidExpert));
    assert_eq!(plan_experts_where(&ids(&[a]), 1, Some(&[true; 9])), Err(Error::InvalidDimension));
}

#[test]
fn invalid_router_output_is_refused_not_repaired() {
    let good = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    assert_eq!(plan_experts(&ids(&[good]), 0), Err(Error::InvalidDimension));
    assert_eq!(plan_experts(&good, 2), Err(Error::InvalidDimension));
    assert_eq!(plan_experts(&vec![0; 90], 9), Err(Error::InvalidDimension));
    let mut out_of_range = good;
    out_of_range[3] = 512;
    assert_eq!(plan_experts(&ids(&[out_of_range]), 1), Err(Error::InvalidExpert));
    out_of_range[3] = -1;
    assert_eq!(plan_experts(&ids(&[out_of_range]), 1), Err(Error::InvalidExpert));
    let mut repeated = good;
    repeated[9] = 0;
    assert_eq!(plan_experts(&ids(&[repeated]), 1), Err(Error::InvalidExpert));
}

#[test]
fn scatter_writes_each_slot_at_the_documented_offset_and_nothing_else() {
    let rows = 3;
    let mut out = vec![-1.0f32; rows * TOP_K * HIDDEN];
    let job = ExpertJob { expert: 7, pairs: vec![(0, 4), (2, 9)] };
    let mut values = vec![0.0f32; 2 * HIDDEN];
    values[..HIDDEN].fill(1.0);
    values[HIDDEN..].fill(2.0);
    scatter(&mut out, &job, &values).unwrap();
    for row in 0..rows {
        for slot in 0..TOP_K {
            let at = output_offset(row, slot);
            let want = match (row, slot) {
                (0, 4) => 1.0,
                (2, 9) => 2.0,
                _ => -1.0,
            };
            assert!(out[at..at + HIDDEN].iter().all(|&v| v == want), "slot ({row},{slot})");
        }
    }
    assert_eq!(output_offset(1, 3), (TOP_K + 3) * HIDDEN);
    // wrong value count / out-of-window pair
    assert_eq!(scatter(&mut out, &job, &values[..HIDDEN]), Err(Error::InvalidDimension));
    let far = ExpertJob { expert: 1, pairs: vec![(rows, 0)] };
    assert_eq!(scatter(&mut out, &far, &values[..HIDDEN]), Err(Error::InvalidDimension));
}

#[test]
fn selection_rejects_negative_ids_and_short_rows() {
    let good = ids(&[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]);
    assert_eq!(selection(&good, 0), Ok([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]));
    assert_eq!(selection(&good, 1), Err(Error::InvalidDimension));
    let mut bad = good.clone();
    bad[2] = -3;
    assert_eq!(selection(&bad, 0), Err(Error::InvalidExpert));
}
