//! Functions: `synthetic_late_prior`, `synthetic_late_prior_for`.
//! Split out of `index_resident` to keep its files under the line limit.

#[cfg(test)]
use super::{BindingIdentity, Directory, KvPage, LayerId, PAGE, QsaOwner, QsaPrior, Rc, State};

#[cfg(test)]
pub(super) fn synthetic_late_prior(position: u64) -> QsaPrior {
    synthetic_late_prior_for(BindingIdentity::test_identity(), position)
}
#[cfg(test)]
/// `BindingIdentity` is pointer-identity: a prior only matches a cache built from the same binding.
pub(super) fn synthetic_late_prior_for(binding: BindingIdentity, position: u64) -> QsaPrior {
    use crate::qwen_forward::contract::Dimension;
    let owner = QsaOwner::new();
    let page = Rc::new(KvPage { k: Box::new([0; PAGE]), v: Box::new([0; PAGE]) });
    let row = Rc::new([0.5; 128]);
    QsaPrior(Rc::new(State {
        parent: std::rc::Weak::new(),
        binding,
        owner,
        layer: LayerId::new(3, Dimension::new(48).unwrap()).unwrap(),
        next_position: position,
        pages: Directory::from_entries(vec![page; (position as usize).div_ceil(4)]).unwrap(),
        pooled: Directory::from_entries(vec![row; position as usize / 4]).unwrap(),
        tail: [0.; 384],
        dead: [0.25; 128],
        native_kv: None,
    }))
}
