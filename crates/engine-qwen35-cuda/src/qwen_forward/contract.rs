//! Checked, private scalar and shape seam. No model payload or device carrier.
// These declarations intentionally have no production caller until leaf handoff.
#![allow(dead_code)]

use crate::model_binding::qwen4exp_input::BindingError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Stage {
    Binding,
    Input,
    Gr,
    Gdn,
    QsaIndex,
    QsaAttention,
    MoeRoute,
    MoeExpert,
    Output,
    Greedy,
    Executor,
    Session,
}

/// Fixed errors contain no paths, model bytes, prompts or arbitrary native text.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Error {
    Unsupported(Stage),
    InvalidDimension,
    InvalidToken,
    InvalidPosition,
    InvalidLayer,
    InvalidExpert,
    Overflow,
    NonFinite,
    IdentityMismatch,
    InputRead,
    InputAllocation,
    CudaExecution,
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

impl From<leleka_engine_core::spec::SpecError> for Error {
    fn from(error: leleka_engine_core::spec::SpecError) -> Self {
        match error {
            leleka_engine_core::spec::SpecError::InvalidDimension => Self::InvalidDimension,
        }
    }
}

impl From<BindingError> for Error {
    fn from(error: BindingError) -> Self {
        match error {
            BindingError::Unsupported => Self::Unsupported(Stage::Binding),
        }
    }
}

/// Positive topology dimension with an explicit signed Driver representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Dimension(u32);

impl Dimension {
    pub(crate) fn new(value: u64) -> Result<Self> {
        let signed = i32::try_from(value).map_err(|_| Error::InvalidDimension)?;
        if signed == 0 {
            return Err(Error::InvalidDimension);
        }
        Ok(Self(signed as u32))
    }

    pub(crate) fn from_signed(value: i64) -> Result<Self> {
        Self::new(u64::try_from(value).map_err(|_| Error::InvalidDimension)?)
    }

    pub(crate) fn get(self) -> u32 {
        self.0
    }

    pub(crate) fn as_driver_i32(self) -> i32 {
        // Constructor already established the positive i32 range.
        self.0 as i32
    }
}

/// The serving context in cells: every sequence position lies in `0..serving_cells()`.
///
/// This is the ONE runtime context bound. It is `262144` (the trained context, the previous hard-coded pin)
/// unless `crate::serving::apply_effective_context` configured the process from a resolved
/// `context_policy::EffectiveContext` before the first session. The artifact's own metadata context
/// (`InputConstants::trained_context`) stays pinned to 262144: that is the model's identity, not a serving limit.
pub(crate) fn serving_cells() -> u64 {
    leleka_cuda_driver::serving_context().geometry.cells() as u64
}

/// The `Position` dimension of the current serving context; every `Position` of a run shares it.
pub(crate) fn position_dimension() -> Dimension {
    // The driver validated the cell count (positive, at most the charter ceiling) when it was configured.
    Dimension::new(serving_cells()).expect("serving cells are a validated positive i32")
}

// Retain the checked domain bound in each ID: equal numeric IDs from different
// topology extents are not interchangeable at the identity seam.
macro_rules! bounded_id {
    ($name:ident, $error:ident) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub(crate) struct $name {
            value: u32,
            bound: Dimension,
        }

        impl $name {
            pub(crate) fn new(value: u64, bound: Dimension) -> Result<Self> {
                let value = u32::try_from(value).map_err(|_| Error::$error)?;
                if value >= bound.get() {
                    return Err(Error::$error);
                }
                Ok(Self { value, bound })
            }

            pub(crate) fn from_signed(value: i64, bound: Dimension) -> Result<Self> {
                Self::new(u64::try_from(value).map_err(|_| Error::$error)?, bound)
            }

            pub(crate) fn get(self) -> u32 {
                self.value
            }
        }
    };
}

bounded_id!(TokenId, InvalidToken);
bounded_id!(LayerId, InvalidLayer);
bounded_id!(ExpertId, InvalidExpert);

/// Zero-based token position, bounded by the verified context extent and i32.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Position {
    value: u64,
    bound: Dimension,
}

impl Position {
    pub(crate) fn new(value: u64, bound: Dimension) -> Result<Self> {
        if value >= u64::from(bound.get()) {
            return Err(Error::InvalidPosition);
        }
        Ok(Self { value, bound })
    }

    pub(crate) fn from_signed(value: i64, bound: Dimension) -> Result<Self> {
        Self::new(
            u64::try_from(value).map_err(|_| Error::InvalidPosition)?,
            bound,
        )
    }

    pub(crate) fn get(self) -> u64 {
        self.value
    }

    pub(crate) fn as_driver_i32(self) -> i32 {
        // Positive bounded context length is at most i32::MAX.
        self.value as i32
    }
}

/// Checked positive product and byte extent; never a tensor or allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Extent(usize);

impl Extent {
    pub(crate) fn product(dimensions: &[Dimension]) -> Result<Self> {
        if dimensions.is_empty() {
            return Err(Error::InvalidDimension);
        }
        let mut elements = 1_usize;
        for dimension in dimensions {
            let size = usize::try_from(dimension.get()).map_err(|_| Error::Overflow)?;
            elements = elements.checked_mul(size).ok_or(Error::Overflow)?;
        }
        Ok(Self(elements))
    }

    pub(crate) fn elements(self) -> usize {
        self.0
    }

    pub(crate) fn bytes(self, element_bytes: Dimension) -> Result<usize> {
        self.0
            .checked_mul(usize::try_from(element_bytes.get()).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FiniteF32(f32);

impl FiniteF32 {
    pub(crate) fn new(value: f32) -> Result<Self> {
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(Self(value))
    }

    pub(crate) fn get(self) -> f32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TokenLayer {
    token: TokenId,
    position: Position,
    layer: LayerId,
}

impl TokenLayer {
    pub(crate) fn new(token: TokenId, position: Position, layer: LayerId) -> Self {
        Self {
            token,
            position,
            layer,
        }
    }

    pub(crate) fn token(self) -> TokenId {
        self.token
    }

    pub(crate) fn layer(self) -> LayerId {
        self.layer
    }

    pub(crate) fn position(self) -> Position {
        self.position
    }

    pub(crate) fn validate(self, token: TokenId, position: Position, layer: LayerId) -> Result<()> {
        if self != Self::new(token, position, layer) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_binding::qwen4exp_input::ModelBinding;

    #[test]
    fn positive_dimensions_have_checked_driver_representations() {
        assert_eq!(Dimension::new(1).unwrap().as_driver_i32(), 1);
        let maximum = Dimension::new(i32::MAX as u64).unwrap();
        assert_eq!(maximum.get(), i32::MAX as u32);
        assert_eq!(maximum.as_driver_i32(), i32::MAX);
        for value in [0, i32::MAX as u64 + 1, u64::MAX] {
            assert_eq!(Dimension::new(value), Err(Error::InvalidDimension));
        }
        assert_eq!(Dimension::from_signed(-1), Err(Error::InvalidDimension));
        assert_eq!(
            Dimension::from_signed(i64::MIN),
            Err(Error::InvalidDimension)
        );
    }

    #[test]
    fn ids_are_zero_based_and_exclusive_at_the_topology_bound() {
        let bound = Dimension::new(4).unwrap();
        for value in [0, 3] {
            assert_eq!(TokenId::new(value, bound).unwrap().get(), value as u32);
            assert_eq!(LayerId::new(value, bound).unwrap().get(), value as u32);
            assert_eq!(ExpertId::new(value, bound).unwrap().get(), value as u32);
        }
        for value in [4, u32::MAX as u64, u64::MAX] {
            assert_eq!(TokenId::new(value, bound), Err(Error::InvalidToken));
            assert_eq!(LayerId::new(value, bound), Err(Error::InvalidLayer));
            assert_eq!(ExpertId::new(value, bound), Err(Error::InvalidExpert));
        }
        assert_eq!(TokenId::from_signed(-1, bound), Err(Error::InvalidToken));
        assert_eq!(LayerId::from_signed(-1, bound), Err(Error::InvalidLayer));
        assert_eq!(ExpertId::from_signed(-1, bound), Err(Error::InvalidExpert));
    }

    #[test]
    fn positions_validate_context_and_driver_limits_before_use() {
        let bound = Dimension::new(i32::MAX as u64).unwrap();
        for value in [0, i32::MAX as u64 - 1] {
            let pos = Position::new(value, bound).unwrap();
            assert_eq!(pos.get(), value);
            assert_eq!(pos.as_driver_i32(), value as i32);
        }
        for value in [i32::MAX as u64, u64::MAX] {
            assert_eq!(Position::new(value, bound), Err(Error::InvalidPosition));
        }
        assert_eq!(
            Position::from_signed(-1, bound),
            Err(Error::InvalidPosition)
        );
    }

    #[test]
    fn shapes_reject_empty_products_and_arithmetic_overflow() {
        let d = |n| Dimension::new(n).unwrap();
        let shape = Extent::product(&[d(2), d(3), d(5)]).unwrap();
        assert_eq!(shape.elements(), 30);
        assert_eq!(shape.bytes(d(4)), Ok(120));
        assert_eq!(Extent::product(&[]), Err(Error::InvalidDimension));
        assert_eq!(
            Extent::product(&[d(i32::MAX as u64); 3]),
            Err(Error::Overflow)
        );
        let large = Extent::product(&[d(i32::MAX as u64); 2]);
        if usize::BITS == 64 {
            assert_eq!(large.unwrap().bytes(d(16)), Err(Error::Overflow));
        } else {
            assert_eq!(large, Err(Error::Overflow));
        }
    }

    #[test]
    fn finite_values_preserve_bits_and_refuse_nan_and_infinity() {
        for value in [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
        ] {
            assert_eq!(
                FiniteF32::new(value).unwrap().get().to_bits(),
                value.to_bits()
            );
        }
        for value in [
            f32::NAN,
            f32::from_bits(0x7f80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert_eq!(FiniteF32::new(value), Err(Error::NonFinite));
        }
    }

    #[test]
    fn identity_rejects_token_layer_and_topology_bound_substitution() {
        let bound = Dimension::new(4).unwrap();
        let token = TokenId::new(0, bound).unwrap();
        let layer = LayerId::new(0, bound).unwrap();
        let position = Position::new(0, bound).unwrap();
        let identity = TokenLayer::new(token, position, layer);
        assert_eq!(identity.token(), token);
        assert_eq!(identity.layer(), layer);
        assert_eq!(identity.position(), position);
        assert_eq!(
            identity.validate(token, Position::new(1, bound).unwrap(), layer),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(identity.validate(token, position, layer), Ok(()));
        assert_eq!(
            identity.validate(TokenId::new(1, bound).unwrap(), position, layer),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            identity.validate(token, position, LayerId::new(1, bound).unwrap()),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            identity.validate(
                TokenId::new(0, Dimension::new(5).unwrap()).unwrap(),
                position,
                layer
            ),
            Err(Error::IdentityMismatch)
        );
    }

    #[test]
    fn model_binding_shell_refuses_without_loading_or_returning_a_model() {
        assert!(matches!(
            ModelBinding::bind(),
            Err(BindingError::Unsupported)
        ));
        assert_eq!(
            Error::from(BindingError::Unsupported),
            Error::Unsupported(Stage::Binding)
        );
    }

    #[test]
    fn session_shell_cannot_create_committed_or_pending_state() {
        assert!(matches!(
            super::super::session::QwenSession::new(),
            Err(Error::Unsupported(Stage::Session))
        ));
    }
}
