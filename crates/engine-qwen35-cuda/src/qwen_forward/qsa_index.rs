//! Artifact-bound QSA preparation. Immutable candidates publish only at token commit.
#![allow(dead_code)]
use super::contract::{Error, LayerId, Position, Result, Stage, TokenLayer};
use super::dense_weight_cache::{DenseWeightCache, QsaSelectionRequest};
use super::gr::ResidualReady;
use super::qsa_attention::QsaGated;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, InputBindingError, ModelBinding, QsaMatrixKind, QsaMatrixRole, QsaWeights,
};
use leleka_cuda_driver::{
    Bf16ProjectionShape, Context, DenseFormat, DeviceBuffer, Error as DriverError, ProjectionKind, ProjectionSpec,
    Q5KProjectionShape, Q6KProjectionShape,
};
use std::{cell::Cell, rc::Rc};
#[path = "qsa_index_resident.rs"]
mod index_resident;
pub(super) use index_resident::QsaIndexKeyCache;
#[path = "qsa_selected_cache.rs"]
mod selected_cache;
pub(super) use selected_cache::{QsaAttendBuffers, QsaSelectedCache};
#[path = "qsa_input_scratch.rs"]
mod input_scratch;
pub(super) use input_scratch::{QsaInputLease, QsaInputScratch};
#[path = "qsa_directory.rs"]
mod directory;
use directory::Directory;
const Q: usize = 6144;
const KV: usize = 512;
const PAGE: usize = 2048;
type PackedKv = (Box<[u8]>, Box<[u8]>);
type QGate = (Box<[f32]>, Box<[f32]>);
#[derive(Clone)]
pub(super) struct QsaOwner(Rc<()>);
struct KvPage {
    k: Box<[u16; PAGE]>,
    v: Box<[u16; PAGE]>,
}
struct State {
    parent: std::rc::Weak<State>,
    binding: BindingIdentity,
    owner: QsaOwner,
    layer: LayerId,
    next_position: u64,
    pages: Directory<KvPage>,
    pooled: Directory<[f32; 128]>,
    tail: [f32; 384],
    dead: [f32; 128],
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_kv: Option<leleka_cuda_driver::QsaKvSnapshot>,
}
#[derive(Clone)]
pub(super) struct QsaPrior(Rc<State>);
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type OracleQsaParts = (Box<[u8]>, Box<[u8]>, Box<[f32]>, [f32; 384], [f32; 128]);
pub(super) struct QsaPending {
    prior: QsaPrior,
    next: QsaPrior,
    identity: TokenLayer,
}
pub(super) struct QsaPrepared {
    binding: BindingIdentity,
    identity: TokenLayer,
    q: Box<[f32]>,
    gate: Box<[f32]>,
    ids: Box<[i32]>,
    candidate: QsaPrior,
    weights: Rc<QsaWeights>,
    pending: Option<QsaPending>,
}
pub(crate) struct QsaIndexStage;
/// The attention step the QSA index is prepared for: the binding, the layer, the certified residual input, its
/// position and the prior state it extends.
#[derive(Clone, Copy)]
pub(super) struct QsaPrepareRequest<'a> {
    pub(super) binding: &'a ModelBinding,
    pub(super) layer: LayerId,
    pub(super) input: &'a ResidualReady,
    pub(super) pos: Position,
    pub(super) prior: &'a QsaPrior,
}
#[derive(Clone, Copy)]
enum Norm {
    Q,
    K,
    Index,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qsa_input_reuse_gpu.rs"]
mod input_reuse_gpu_tests;
#[cfg(test)]
mod tests {
    use super::super::contract::{Dimension, TokenId};
    use super::*;
    fn layer() -> LayerId {
        LayerId::new(3, Dimension::new(48).unwrap()).unwrap()
    }
    fn identity(pos: u64) -> TokenLayer {
        TokenLayer::new(
            TokenId::new(7, Dimension::new(248320).unwrap()).unwrap(),
            Position::new(pos, crate::qwen_forward::contract::position_dimension()).unwrap(),
            layer(),
        )
    }
    fn halves(word: u16) -> Vec<u8> {
        word.to_le_bytes().repeat(KV)
    }
    fn index() -> [f32; 640] {
        let mut v = [0.0; 640];
        v[384..512].fill(0.25);
        v[512..].fill(-0.5);
        v
    }
    #[test]
    fn candidate_pages_use_head_major_four_cell_layout_without_prior_mutation() {
        let b = BindingIdentity::test_identity();
        let o = QsaOwner::new();
        let empty = QsaPrior::empty(b, &o, layer()).unwrap();
        let mut prior = empty.clone();
        let mut first = None;
        for p in 0..4 {
            let pending =
                QsaPending::new(&prior, identity(p), &halves(0x3c00 + p as u16), &halves(0x8000), &index()).unwrap();
            assert_eq!(prior.next_position(), p);
            pending.validate(&prior, identity(p)).unwrap();
            let next = pending.into_prior();
            if p == 0 {
                first = Some(next.clone());
            }
            prior = next;
        }
        assert_eq!(empty.next_position(), 0);
        assert!(empty.0.pages.is_empty());
        let first = first.unwrap();
        assert_eq!(first.0.pages[0].k[256], 0);
        assert_eq!(first.0.pages[0].k[4 * 256], 0x3c00);
        assert_eq!(prior.0.pages[0].k[(4 + 2) * 256], 0x3c02);
        assert_eq!(prior.0.pooled.len(), 1);
        assert_eq!(*prior.0.pooled[0], [-0.5; 128]);
        assert_head_major_cells(&prior);
        assert!(!Rc::ptr_eq(&first.0.pages[0], &prior.0.pages[0]));
    }
    fn assert_head_major_cells(prior: &QsaPrior) {
        let (k, v) = prior.gather(&[0, 1, 2, 3]).unwrap();
        for cell in 0..4 {
            for head in 0..2 {
                let start = (cell * KV + head * 256) * 2;
                assert_eq!(&k[start..start + 2], &(0x3c00 + cell as u16).to_le_bytes());
                assert_eq!(&v[start..start + 2], &0x8000u16.to_le_bytes());
            }
        }
    }
    #[test]
    fn pending_is_exact_prior_bound_and_failed_append_rolls_back() {
        let b = BindingIdentity::test_identity();
        let o = QsaOwner::new();
        let prior = QsaPrior::empty(b.clone(), &o, layer()).unwrap();
        let pending = QsaPending::new(&prior, identity(0), &halves(0), &halves(0), &index()).unwrap();
        let other = QsaPrior::empty(b.clone(), &o, layer()).unwrap();
        assert_eq!(pending.validate(&other, identity(0)), Err(Error::IdentityMismatch));
        assert_eq!(prior.validate(&b, &QsaOwner::new(), layer(), identity(0).position()), Err(Error::IdentityMismatch));
        drop(pending);
        assert_eq!(prior.next_position(), 0);
        assert!(prior.0.pages.is_empty());
        assert!(matches!(
            QsaPending::new(&prior, identity(0), &halves(0x7c00), &halves(0), &index()),
            Err(Error::NonFinite)
        ));
        let mut bad = index();
        bad[639] = f32::NAN;
        assert!(matches!(QsaPending::new(&prior, identity(0), &halves(0), &halves(0), &bad), Err(Error::NonFinite)));
        assert_eq!(prior.next_position(), 0);
    }
    #[test]
    fn immutable_spare_and_causal_ascending_ids_are_refusal_boundaries() {
        let o = QsaOwner::new();
        let prior = QsaPrior::empty(BindingIdentity::test_identity(), &o, layer()).unwrap();
        let first = QsaPending::new(&prior, identity(0), &halves(0), &halves(0), &index()).unwrap().into_prior();
        let mut changed = index();
        changed[384] = f32::from_bits(0x80000000);
        assert!(matches!(
            QsaPending::new(&first, identity(1), &halves(0), &halves(0), &changed),
            Err(Error::IdentityMismatch)
        ));
        assert_eq!(validate_ids(&[0], 1), Ok(()));
        assert_eq!(validate_ids(&[0, 2], 2), Err(Error::InvalidPosition));
        assert_eq!(validate_ids(&[0, 0], 2), Err(Error::InvalidPosition));
        assert_eq!(validate_ids(&[-1], 1), Err(Error::InvalidPosition));
        assert_eq!(validate_ids(&[], 0), Err(Error::InvalidDimension));
        assert_eq!(validate_ids(&[], context() as u64 + 1), Err(Error::InvalidDimension));
        let last: Vec<i32> = (context() - 2051..context()).map(|x| x as i32).collect();
        assert_eq!(validate_ids(&last, context() as u64), Ok(()));
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) mod combined_qsa_observer {
    use std::cell::Cell;
    thread_local! {
        static ACTIONS: Cell<(usize,usize,usize)> = const { Cell::new((0,0,0)) };
        static BYPASS: Cell<bool> = const { Cell::new(false) };
        static COUNTS: Cell<(usize,usize)> = const { Cell::new((0,0)) };
    }
    pub(super) fn bypass() -> bool {
        BYPASS.with(Cell::get)
    }
    pub(super) fn selected(resident: bool) {
        COUNTS.with(|c| {
            let (legacy, cached) = c.get();
            c.set(if resident { (legacy, cached + 1) } else { (legacy + 1, cached) });
        });
    }
    pub(super) fn action(kind: u8) {
        ACTIONS.with(|c| {
            let (r, a, u) = c.get();
            c.set(match kind {
                0 => (r + 1, a, u),
                1 => (r, a + 1, u),
                2 => (r, a, u + 1),
                _ => panic!("invalid QSA action"),
            });
        });
    }
    pub(crate) fn actions() -> (usize, usize, usize) {
        ACTIONS.with(Cell::get)
    }
    pub(crate) fn counts() -> (usize, usize) {
        COUNTS.with(Cell::get)
    }
    pub(crate) fn reset_counts() {
        COUNTS.with(|c| c.set((0, 0)));
        ACTIONS.with(|c| c.set((0, 0, 0)));
    }
    pub(crate) fn without_residency<T>(f: impl FnOnce() -> T) -> T {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                BYPASS.with(|b| b.set(self.0));
            }
        }
        let _restore = Restore(BYPASS.with(|b| b.replace(true)));
        f()
    }
}

// Selected mode17 canonical INT8 state; default halfword state stays separate.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qsa_native_state.rs"]
mod native_state;

// Genuine device prompt producer; old scalar/default/reference paths unchanged.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "qsa_prompt_device.rs"]
pub(in crate::qwen_forward) mod prompt_device;

mod context_fn;
#[allow(unused_imports)]
use context_fn::context;
#[allow(unused_imports)]
use context_fn::device_peak;
mod impl_qsapending;
mod index_kernels;
mod qsa_index_stage;
#[allow(unused_imports)]
use index_kernels::BlockQuery;
#[allow(unused_imports)]
use index_kernels::append;
#[allow(unused_imports)]
use index_kernels::norm;
#[allow(unused_imports)]
use index_kernels::pack;
#[allow(unused_imports)]
pub(super) use index_kernels::project;
#[allow(unused_imports)]
use index_kernels::rope;
#[allow(unused_imports)]
use index_kernels::select;
#[allow(unused_imports)]
use index_kernels::select_with_keys;
#[allow(unused_imports)]
use index_kernels::split;
mod qsa_projection;
#[allow(unused_imports)]
pub(super) use qsa_projection::QsaLayerProjection;
#[allow(unused_imports)]
pub(super) use qsa_projection::admit_budget;
#[allow(unused_imports)]
use qsa_projection::dispatch_projection;
#[allow(unused_imports)]
pub(super) use qsa_projection::project_cached_out;
#[allow(unused_imports)]
use qsa_projection::project_device;
#[allow(unused_imports)]
use qsa_projection::project_input;
#[allow(unused_imports)]
use qsa_projection::project_input_numeric;
#[allow(unused_imports)]
pub(super) use qsa_projection::project_out_numeric;
#[allow(unused_imports)]
use qsa_projection::{ProjectionSources, QsaMatrixLayout};
mod validate_ids_fn;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::allocate;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::binding_error;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::download;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::download_bytes;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::driver_error;
#[allow(unused_imports)]
pub(in crate::qwen_forward) use validate_ids_fn::project_cached_out_scratch;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::project_scratch_out_numeric;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::release;
#[allow(unused_imports)]
use validate_ids_fn::reserve;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::upload;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::upload_bytes;
#[allow(unused_imports)]
use validate_ids_fn::validate_half;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::validate_ids;
#[allow(unused_imports)]
pub(super) use validate_ids_fn::validate_values;
