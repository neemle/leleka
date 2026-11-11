//! Per-stage timings of a forward pass.

#[allow(unused_imports)]
use super::*;

/// Wall time spent in each phase of the forward pass, summed over tokens (diagnostics only).
/// Region phases include the wait for the slowest participant, so they measure what the thread
/// pool delivers, not what one core does.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub tokens: u32,
    pub qkv_region: std::time::Duration,
    pub attention: std::time::Duration,
    pub o_region: std::time::Duration,
    pub router: std::time::Duration,
    pub gateup_region: std::time::Duration,
    pub activation: std::time::Duration,
    pub down_region: std::time::Duration,
    pub lm_head: std::time::Duration,
    /// Expert weight sets (gate, up and down of one expert) read, summed over layers and passes.
    pub experts_read: u64,
}

impl Profile {
    /// Milliseconds per token for each phase, one line.
    pub fn report(&self) -> String {
        let n = f64::from(self.tokens.max(1));
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0 / n;
        let total = ms(self.qkv_region)
            + ms(self.attention)
            + ms(self.o_region)
            + ms(self.router)
            + ms(self.gateup_region)
            + ms(self.activation)
            + ms(self.down_region)
            + ms(self.lm_head);
        format!(
            "per token ms: qkv {:.1} | attention {:.1} | o-proj {:.1} | router {:.1} | gate+up {:.1} | activation \
                {:.1} | down {:.1} | lm-head {:.1} | total {:.1}",
            ms(self.qkv_region),
            ms(self.attention),
            ms(self.o_region),
            ms(self.router),
            ms(self.gateup_region),
            ms(self.activation),
            ms(self.down_region),
            ms(self.lm_head),
            total
        )
    }
}
