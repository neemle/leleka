//! Pins the router contract against an independent reference: typed results keep tie order and weights, wrong
//! binding, token or layer identity and bad topology or logits are refused before dispatch, malformed or non-finite
//! routes are never published, driver failures return no partial route, and rank weights never grow.

use super::{
    BindingIdentity, DriverError, EXPERTS, Error, ExpertId, LOGITS_BYTES, LayerId, Result, RoutedExperts, RouterLogits,
    SELECTED, Stage, TokenId, TokenLayer, map_driver_error, route_with,
};
use crate::qwen_forward::contract::{Dimension, Position};

// The oracle's explicit lane-index loops preserve the fixed warp traversal.
#[allow(clippy::needless_range_loop)]
#[path = "../../../tests/stra166_reference.rs"]
mod independent_reference;

fn token(value: u64) -> TokenId {
    TokenId::new(value, Dimension::new(248_320).unwrap()).unwrap()
}

fn position(value: u64) -> Position {
    Position::new(value, crate::qwen_forward::contract::position_dimension()).unwrap()
}

fn layer(value: u64) -> LayerId {
    LayerId::new(value, Dimension::new(48).unwrap()).unwrap()
}

fn base_ids() -> [i32; SELECTED] {
    std::array::from_fn(|index| index as i32)
}

fn route_fixture(
    binding: BindingIdentity,
    values: [f32; EXPERTS],
    ids: [i32; SELECTED],
    weights: [f32; SELECTED],
) -> Result<RoutedExperts> {
    let logits = RouterLogits::fixture(binding.clone(), token(7), position(0), layer(3), values)?;
    route_with(binding, EXPERTS as u32, &logits, logits.identity, |_| Ok((ids, weights)))
}

#[test]
fn typed_result_preserves_independent_tie_order_and_weights() {
    let binding = BindingIdentity::test_identity();
    let values = [0.0; EXPERTS];
    let expected = independent_reference::reference(&values).unwrap();
    let routed = route_fixture(binding.clone(), values, expected.ids, expected.weights).unwrap();

    assert_eq!((*routed.experts()).map(ExpertId::get), expected.ids.map(|id| id as u32));
    for (actual, expected) in routed.weights().iter().zip(expected.weights) {
        assert_eq!(actual.get().to_bits(), expected.to_bits());
    }
    assert_eq!(routed.validate_binding(&binding), Ok(()));
    routed.validate_for(token(7), position(0), layer(3)).unwrap();
    assert_eq!(routed.validate_for(token(7), position(0), layer(4)), Err(Error::IdentityMismatch));
    assert_eq!(routed.validate_binding(&BindingIdentity::test_identity()), Err(Error::IdentityMismatch));
}

#[test]
fn dominant_route_keeps_zero_weights_and_exact_id_order() {
    let binding = BindingIdentity::test_identity();
    let mut values = [0.0; EXPERTS];
    values[511] = 1000.0;
    let expected = independent_reference::reference(&values).unwrap();
    let routed = route_fixture(binding, values, expected.ids, expected.weights).unwrap();
    assert_eq!((*routed.experts()).map(ExpertId::get), [511, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(routed.weights()[0].get(), 1.0);
    assert!(routed.weights()[1..].iter().all(|weight| weight.get() == 0.0));
}

#[test]
fn wrong_binding_or_token_layer_identity_refuses_before_dispatch() {
    let binding = BindingIdentity::test_identity();
    let other = BindingIdentity::test_identity();
    let logits = RouterLogits::fixture(binding.clone(), token(7), position(0), layer(3), [0.0; EXPERTS]).unwrap();
    let mut called = false;
    let wrong_binding = route_with(other, EXPERTS as u32, &logits, logits.identity, |_| {
        called = true;
        Ok((base_ids(), [0.1; SELECTED]))
    });
    assert_eq!(wrong_binding.err(), Some(Error::IdentityMismatch));
    assert!(!called);

    let mismatched =
        route_with(binding, EXPERTS as u32, &logits, TokenLayer::new(token(8), position(0), layer(3)), |_| {
            panic!("identity mismatch must fail before CUDA dispatch")
        });
    assert_eq!(mismatched.err(), Some(Error::IdentityMismatch));
}

#[test]
fn malformed_ids_and_duplicate_experts_are_rejected() {
    let binding = BindingIdentity::test_identity();
    let values = [0.0; EXPERTS];
    let mut ids = base_ids();
    ids[0] = -1;
    assert_eq!(route_fixture(binding.clone(), values, ids, [0.1; SELECTED]).err(), Some(Error::InvalidExpert));

    let mut ids = base_ids();
    ids[9] = 512;
    assert_eq!(route_fixture(binding.clone(), values, ids, [0.1; SELECTED]).err(), Some(Error::InvalidExpert));

    let mut ids = base_ids();
    ids[9] = ids[0];
    assert_eq!(route_fixture(binding, values, ids, [0.1; SELECTED]).err(), Some(Error::InvalidExpert));
}

#[test]
fn nonfinite_or_out_of_range_weights_are_never_published() {
    let binding = BindingIdentity::test_identity();
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut weights = [0.1; SELECTED];
        weights[4] = invalid;
        assert_eq!(route_fixture(binding.clone(), [0.0; EXPERTS], base_ids(), weights).err(), Some(Error::NonFinite));
    }
    for invalid in [-f32::MIN_POSITIVE, 1.0 + f32::EPSILON] {
        let mut weights = [0.1; SELECTED];
        weights[4] = invalid;
        assert_eq!(
            route_fixture(binding.clone(), [0.0; EXPERTS], base_ids(), weights).err(),
            Some(Error::InvalidDimension)
        );
    }
}

#[test]
fn invalid_topology_and_logits_fail_before_dispatch() {
    let binding = BindingIdentity::test_identity();
    let logits = RouterLogits::fixture(binding.clone(), token(7), position(0), layer(3), [0.0; EXPERTS]).unwrap();
    let mut called = false;
    assert_eq!(
        route_with(binding.clone(), 511, &logits, logits.identity, |_| {
            called = true;
            Ok((base_ids(), [0.1; SELECTED]))
        })
        .err(),
        Some(Error::InvalidDimension)
    );
    assert!(!called);

    let mut nonfinite = [0.0; EXPERTS];
    nonfinite[2] = f32::NAN;
    assert_eq!(
        RouterLogits::fixture(binding, token(7), position(0), layer(3), nonfinite).err(),
        Some(Error::NonFinite)
    );
}

#[test]
fn driver_failure_never_returns_a_partial_route() {
    let binding = BindingIdentity::test_identity();
    let logits = RouterLogits::fixture(binding.clone(), token(7), position(0), layer(3), [0.0; EXPERTS]).unwrap();
    let result = route_with(binding, EXPERTS as u32, &logits, logits.identity, |_| Err(Error::CudaExecution));
    assert!(matches!(result, Err(Error::CudaExecution)));
}

#[test]
fn fixed_driver_errors_map_to_closed_runtime_categories() {
    assert_eq!(map_driver_error(DriverError::UnsupportedQwenOperation), Error::Unsupported(Stage::MoeRoute));
    assert_eq!(map_driver_error(DriverError::InvalidQwenShape), Error::InvalidDimension);
    assert_eq!(
        map_driver_error(DriverError::ShapeMismatch { expected: LOGITS_BYTES, actual: LOGITS_BYTES - 4 }),
        Error::InvalidDimension
    );
    assert_eq!(map_driver_error(DriverError::ContextMismatch), Error::IdentityMismatch);
    assert_eq!(map_driver_error(DriverError::HostAllocation), Error::InputAllocation);
    assert_eq!(map_driver_error(DriverError::BudgetExceeded), Error::InputAllocation);
    assert_eq!(map_driver_error(DriverError::Driver { operation: "synthetic", code: 7 }), Error::CudaExecution);
    assert_eq!(map_driver_error(DriverError::ContextPoisoned), Error::CudaExecution);
}

struct RankFixture {
    ids: [i32; SELECTED],
    binding: BindingIdentity,
    logits: RouterLogits,
    identity: TokenLayer,
    input_bits: [u32; EXPERTS],
}

fn rank_fixture() -> RankFixture {
    // Independent literals: IDs intentionally are not sorted. Equal final
    // weights need not represent equal pre-normalization probabilities.
    let ids = [511, 2, 63, 128, 7, 320, 44, 91, 256, 13];
    let binding = BindingIdentity::test_identity();
    let mut values = [0.0; EXPERTS];
    values[0] = -0.0;
    values[3] = 0.25;
    values[511] = -0.5;
    let input_bits = values.map(f32::to_bits);
    let logits = RouterLogits::fixture(binding.clone(), token(7), position(0), layer(3), values).unwrap();
    let identity = logits.identity;
    RankFixture { ids, binding, logits, identity, input_bits }
}

fn assert_rank_increase_refused(fixture: &RankFixture, weights: [f32; SELECTED]) {
    let mut calls = 0;
    let result = route_with(fixture.binding.clone(), EXPERTS as u32, &fixture.logits, fixture.identity, |input| {
        calls += 1;
        assert_eq!(input.map(f32::to_bits), fixture.input_bits);
        Ok((fixture.ids, weights))
    });
    assert!(matches!(result, Err(Error::InvalidDimension)));
    assert_eq!(calls, 1);
    assert_rank_inputs_untouched(fixture);
}

fn assert_rank_weights_kept(fixture: &RankFixture, weights: [f32; SELECTED]) {
    let mut calls = 0;
    let routed = route_with(fixture.binding.clone(), EXPERTS as u32, &fixture.logits, fixture.identity, |input| {
        calls += 1;
        assert_eq!(input.map(f32::to_bits), fixture.input_bits);
        Ok((fixture.ids, weights))
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(routed.experts().map(ExpertId::get), fixture.ids.map(|id| id as u32));
    assert_eq!(routed.weights().map(|weight| weight.get().to_bits()), weights.map(f32::to_bits));
    assert_eq!(routed.identity(), fixture.identity);
    assert_eq!(routed.validate_binding(&fixture.binding), Ok(()));
    assert_rank_inputs_untouched(fixture);
}

fn assert_rank_inputs_untouched(fixture: &RankFixture) {
    assert_eq!(fixture.logits.values.map(f32::to_bits), fixture.input_bits);
    assert_eq!(fixture.logits.identity, fixture.identity);
    assert!(fixture.logits.binding.matches(&fixture.binding));
}

#[test]
fn returned_rank_weights_refuse_increases_and_preserve_equal_zero_order() {
    let fixture = rank_fixture();
    for weights in [
        [0.125, 0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125],
        [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0, 0.0, 0.0, 0.125],
    ] {
        assert_rank_increase_refused(&fixture, weights);
    }
    for weights in [
        [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.0, -0.0],
        [0.1; SELECTED],
        [0.0; SELECTED],
        [-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0],
    ] {
        assert_rank_weights_kept(&fixture, weights);
    }
}
