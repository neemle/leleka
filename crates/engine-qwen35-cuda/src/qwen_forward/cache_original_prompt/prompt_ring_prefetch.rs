//! EXPERIMENTAL prompt copy-ring prefetch (`LELEKA_PREFILL_RING_PREFETCH`, off by default;
//! docs/experiments/ring-prefetch.md): once a layer's copy ring has drained, the experts the next layer is predicted to
//! miss are copied into its ring's stage slots through this layer's row lease, so the PCIe copies run under this
//! layer's combine and the next layer's mixer instead of after the next router.

#[allow(unused_imports)]
use super::*;
use crate::qwen_forward::contract::Dimension;
use leleka_cuda_driver::{OriginalMmqCopySchedule, OriginalMoePromptLayer, PrefetchSource};

/// Copies the next layer's predicted misses ahead; nothing when the switch is off or this is the last layer. Never
/// fails the layer: the next ring copies whatever was not prefetched.
pub(super) fn prefetch_next_layer<'ctx>(
    layer_program: &OriginalMoePromptLayer<'_, '_, '_, 'ctx>,
    schedule: &mut OriginalMmqCopySchedule<'ctx>,
    scan: &mut SpanScan<'_, 'ctx>,
) {
    if schedule.ring_prefetch().is_none() {
        return;
    }
    let Some(next) = next_layer(scan) else { return };
    let bank = scan.bank;
    let lookup = SpanScan {
        binding: scan.binding,
        layer: next,
        bank,
        finite: &mut *scan.finite,
        span_cache: &mut *scan.span_cache,
        span_cache_on: scan.span_cache_on,
    };
    let sources = |expert: u32| lookup.prefetch_source(expert);
    let copied = layer_program.prefetch_ring_layer(schedule, bank, next.get() as usize, sources);
    crate::bringup_trace!("DBG ring prefetch: layer {} copied {copied}", next.get());
}

/// The layer after this one, unless this is the last.
fn next_layer(scan: &SpanScan<'_, '_>) -> Option<LayerId> {
    let count = scan.binding.layer_count();
    let next = scan.layer.get().checked_add(1).filter(|n| *n < count)?;
    LayerId::new(u64::from(next), Dimension::new(u64::from(count)).ok()?).ok()
}

impl SpanScan<'_, '_> {
    /// The bank spans and formats of an expert of this scan's layer that was admitted before (its bytes passed the
    /// finite scan), from the span cache or a walk of the binding that changes nothing; `None` for any other expert.
    fn prefetch_source(&self, expert: u32) -> PrefetchSource {
        let bit = self.layer.get() as usize * 512 + expert as usize;
        if bit >= BITS || self.finite[bit / 64] >> (bit % 64) & 1 == 0 {
            return None;
        }
        if self.span_cache_on
            && let Some((spans, format)) = self.span_cache.1.get(bit).and_then(Option::as_ref)
        {
            return Some((spans.clone(), *format));
        }
        let bound = self.bound_weights(expert).ok()?;
        let ((spans, _), format) = self.walk(&bound, expert, true).ok()?;
        Some((spans, format))
    }
}
