//! The profile label of the pipelined-chain gate (split out of the finish-chain file to keep it under its line limit).

/// Which condition of the pipelined chain decided this draft (profile counters `mtp.chain_gate.*`, one per draft).
pub(super) fn chain_gate(switch_on: bool, (coupled, min_p, limit): (bool, f32, i32)) -> &'static str {
    if !switch_on {
        "mtp.chain_gate.switch_off"
    } else if coupled {
        "mtp.chain_gate.coupled"
    } else if min_p > 0.0 {
        "mtp.chain_gate.min_p"
    } else if limit <= 2 {
        "mtp.chain_gate.short"
    } else {
        "mtp.chain_gate.pipelined"
    }
}
