//! The only place `leleka-gateway-text` reads the process environment. The two switches change how the prompt is
//! rendered, so they are named here with what they mean instead of being read where the renderer happens to need them.
//!
//! * `STRATA_KEEP_EMPTY_TURNS=1`: render completed empty assistant turns as `ChatTemplate.render` of the Original
//!   does; without it they are dropped from the prompt.
//! * `STRATA_REFERENCE_RENDER=1`: send every prompt through the Jinja template (no native fast path).

/// Is `STRATA_KEEP_EMPTY_TURNS` exactly `1`?
pub(crate) fn keep_empty_turns() -> bool {
    std::env::var_os("STRATA_KEEP_EMPTY_TURNS").is_some_and(|value| value == "1")
}

/// Is `STRATA_REFERENCE_RENDER` exactly `1`?
pub(crate) fn reference_render() -> bool {
    std::env::var_os("STRATA_REFERENCE_RENDER").is_some_and(|value| value == "1")
}
