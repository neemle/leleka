//! Speculative-decoding decision policy: the draft policy of the Original and the adaptive window policy.
//! Pure arithmetic on measured round data; the device round and the controller that drives it live in `leleka-runtime`.

pub mod adaptive;
pub mod policy;

/// What the policies refuse: a dimension outside the window the verifier supports.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpecError {
    InvalidDimension,
}
