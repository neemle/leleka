//! Pins the selected-cell plan: page lineage, tail checkpoints, reset, refusals and order, and that weak entries
//! retire without retaining reset pages or speculative branch payloads.

use super::{
    BindingIdentity, Error, KV, LayerDirectory, LayerId, Plan, Position, QsaOwner, QsaPending, QsaPrior, Rc, Result,
    TokenLayer, plan,
};
use crate::qwen_forward::contract::{Dimension, TokenId};

fn append(prior: &QsaPrior, word: u16) -> Result<QsaPrior> {
    let identity = TokenLayer::new(
        TokenId::new(7, Dimension::new(248320)?)?,
        Position::new(prior.next_position(), crate::qwen_forward::contract::position_dimension())?,
        prior.layer(),
    );
    let mut index = [0.0; 640];
    index[384..512].fill(0.25);
    index[512..].fill(-0.5);
    QsaPending::new(prior, identity, &word.to_le_bytes().repeat(KV), &0x8000u16.to_le_bytes().repeat(KV), &index)
        .map(QsaPending::into_prior)
}

// Pure planning fixture; it never claims a device upload or invents a ModelBinding.
// Real immutable QsaPending pages supply all cell lineage and halfword payloads.
#[test]
fn selected_cell_plan_preserves_page_lineage_tail_checkpoint_reset_and_order() {
    let binding = BindingIdentity::test_identity();
    let owner = QsaOwner::new();
    let layer = LayerId::new(3, Dimension::new(48).unwrap()).unwrap();
    let empty = QsaPrior::empty(binding.clone(), &owner, layer).unwrap();
    let mut four = empty.clone();
    for offset in 0..4 {
        four = append(&four, 0x3c00 + offset).unwrap();
    }
    let (first, reuse) = assert_four_cell_plans(&four);
    let grown = grow_past_the_tail(&four, &first, &reuse);
    assert_reset_and_refusals(binding, layer, &grown);
    assert_weak_entries_retire(grown);
}

/// The prior with five and six cells, and the plans that followed it.
struct Grown {
    five: QsaPrior,
    six: QsaPrior,
    replaced_tail: Plan,
    checkpoint: Plan,
}

fn assert_four_cell_plans(four: &QsaPrior) -> (Plan, Plan) {
    let empty_directory = LayerDirectory::empty().unwrap();
    let first = plan(&empty_directory, four, &[0, 1, 2, 3]).unwrap();
    let (original_k, original_v) = four.gather(&[0, 1, 2, 3]).unwrap();
    assert_eq!(first.k.as_slice(), original_k.as_ref());
    assert_eq!(first.v.as_slice(), original_v.as_ref());
    assert_eq!(first.misses, [0, 1, 2, 3]);
    let reuse = plan(&first.next, four, &[0, 1, 2, 3]).unwrap();
    assert!(reuse.misses.is_empty() && reuse.k.is_empty() && reuse.v.is_empty());
    assert_eq!(reuse.selected, first.selected);
    (first, reuse)
}

fn grow_past_the_tail(four: &QsaPrior, first: &Plan, reuse: &Plan) -> Grown {
    let five = append(four, 0x3c04).unwrap();
    let added = plan(&reuse.next, &five, &[0, 1, 2, 3, 4]).unwrap();
    assert_eq!(added.misses.len(), 1);
    assert_eq!(&added.selected[..4], first.selected.as_slice());
    let six = append(&five, 0x3c05).unwrap();
    let replaced_tail = plan(&added.next, &six, &[0, 1, 2, 3, 4, 5]).unwrap();
    assert_eq!(replaced_tail.misses.len(), 2);
    assert_eq!(&replaced_tail.selected[..4], first.selected.as_slice());
    // A live checkpoint can reuse its exact old immutable tail, never a newer tail.
    let checkpoint = plan(&replaced_tail.next, &five, &[0, 1, 2, 3, 4]).unwrap();
    assert!(checkpoint.misses.is_empty());
    assert_eq!(checkpoint.selected, added.selected);
    Grown { five, six, replaced_tail, checkpoint }
}

fn assert_reset_and_refusals(binding: BindingIdentity, layer: LayerId, grown: &Grown) {
    let (five, checkpoint) = (&grown.five, &grown.checkpoint);
    let reset = QsaPrior::empty(binding, &QsaOwner::new(), layer).unwrap();
    let reset = append(&reset, 0x3c00).unwrap();
    let reset_plan = plan(&checkpoint.next, &reset, &[0]).unwrap();
    assert_eq!(reset_plan.misses.len(), 1);
    assert!(matches!(plan(&checkpoint.next, five, &[0, 1, 3, 2, 4]), Err(Error::InvalidPosition)));
    assert!(matches!(plan(&checkpoint.next, five, &[0, 1, 2, 3, 5]), Err(Error::InvalidPosition)));
    assert!(matches!(append(five, 0x7c00), Err(Error::NonFinite)));
    assert!(plan(&checkpoint.next, five, &[0, 1, 2, 3, 4]).unwrap().misses.is_empty());
}

fn assert_weak_entries_retire(grown: Grown) {
    let Grown { six, replaced_tail, .. } = grown;
    // Weak entries retain neither reset pages nor speculative branch host payloads.
    let retired = Rc::downgrade(&six.0.pages[1]);
    drop(six);
    assert!(retired.upgrade().is_none());
    assert!(
        replaced_tail
            .next
            .cells
            .iter()
            .flatten()
            .filter(|cell| cell.offset <= 1)
            .any(|cell| cell.page.upgrade().is_none())
    );
}
