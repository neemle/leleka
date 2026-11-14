//! Pure platform and environment rule behind the DMA staging options: WSL2 and native Windows make the batch copy
//! and the stream write opt-in. Separate from dma_options so it can be tested with a fake environment.

/// `dma_options` for a platform and an environment: `wsl` (WSL2 passthrough) makes the batch copy and the stream
/// write opt-in, `windows` (native) the batch copy only.
pub(super) fn dma_options_for(wsl: bool, windows: bool, env: impl Fn(&str) -> String) -> (bool, bool, bool) {
    let default = |name: &str, off_by_default: bool| match env(name).as_str() {
        "on" | "write" => true,
        "off" | "host" => false,
        _ => !off_by_default,
    };
    (
        env("LELEKA_PCIE_DMA_MANY") != "off",
        default("LELEKA_PCIE_DMA_BATCH", wsl || windows),
        default("LELEKA_PCIE_FLAGB", wsl) && env("LELEKA_PCIE_FLAGB") != "host",
    )
}
