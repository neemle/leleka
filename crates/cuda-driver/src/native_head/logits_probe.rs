//! A diagnostic read of the verifier head's logits, installed by a harness and absent otherwise: after a window's
//! real drain the head hands each row of full-vocabulary logits to the installed function. Nothing is read, copied
//! or printed unless a harness installed a probe, so the serving path is unchanged.

use super::{Error, OriginalNativeHeadRows, Result};
use std::sync::OnceLock;

/// What a probe sees: the position of the row (window start plus the row's index), the index of the row in the
/// window, and its logits for the whole vocabulary.
pub type LogitsProbe = fn(position: u64, row: usize, logits: &[f32]);

static PROBE: OnceLock<LogitsProbe> = OnceLock::new();

/// Install the probe of this process; the first installation wins and a later one is ignored.
pub fn install_logits_probe(probe: LogitsProbe) {
    let _ = PROBE.set(probe);
}

impl OriginalNativeHeadRows<'_> {
    /// Hand every row of the completed logits to the installed probe, if there is one.
    pub(super) fn probe_completed_logits(&self, position: u64) -> Result<()> {
        let Some(probe) = PROBE.get() else {
            return Ok(());
        };
        let row_bytes = self.head.vocab * 4;
        let logits = self.logits.as_ref().ok_or(Error::ContextPoisoned)?;
        let bytes = logits.copy_to_range_owned(0, self.t * row_bytes)?;
        for (row, chunk) in bytes.chunks_exact(row_bytes).enumerate() {
            let values: Vec<f32> =
                chunk.chunks_exact(4).map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect();
            probe(position + row as u64, row, &values);
        }
        Ok(())
    }
}
