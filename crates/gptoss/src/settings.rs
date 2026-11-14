//! The only place of this crate that reads the process environment: the operator's EXPERIMENTAL lossy probes, as typed
//! values (none is set in production; none is covered by a quality gate).

/// `LELEKA_EXPERIMENTAL_EXPERTS_USED=N`: route every token to N experts, as written (unchecked).
pub(crate) fn experts_used() -> Option<usize> {
    std::env::var("LELEKA_EXPERIMENTAL_EXPERTS_USED").ok().and_then(|v| v.parse::<usize>().ok())
}

/// `LELEKA_EXPERIMENTAL_FAKE_BITS=N`: fake-quantize the attention and output tensors to N bits, as written.
pub(crate) fn fake_bits() -> Option<u32> {
    std::env::var("LELEKA_EXPERIMENTAL_FAKE_BITS").ok().and_then(|v| v.parse::<u32>().ok())
}

/// `LELEKA_EXPERIMENTAL_KAR_TENSORS=a,b`: the name fragments of the tensors the KAR probe touches.
pub(crate) fn kar_tensor_fragments() -> Option<String> {
    std::env::var("LELEKA_EXPERIMENTAL_KAR_TENSORS").ok()
}

/// `LELEKA_EXPERIMENTAL_KAR_LEVELS=N`: the KAR probe's levels for the attention and output tensors, as written.
pub(crate) fn kar_levels() -> Option<u8> {
    std::env::var("LELEKA_EXPERIMENTAL_KAR_LEVELS").ok().and_then(|v| v.parse::<u8>().ok())
}

/// `LELEKA_EXPERIMENTAL_KAR_EXPERT_LAYERS=first-last`: the layers whose experts the KAR probe touches.
pub(crate) fn kar_expert_layers() -> Option<(usize, usize)> {
    let text = std::env::var("LELEKA_EXPERIMENTAL_KAR_EXPERT_LAYERS").ok()?;
    let (first, last) = text.split_once('-')?;
    Some((first.trim().parse().ok()?, last.trim().parse().ok()?))
}

/// `LELEKA_EXPERIMENTAL_KAR_EXPERT_LEVELS=N`: the KAR probe's levels for the expert tensors, as written.
pub(crate) fn kar_expert_levels() -> Option<u8> {
    std::env::var("LELEKA_EXPERIMENTAL_KAR_EXPERT_LEVELS").ok().and_then(|v| v.parse::<u8>().ok())
}
