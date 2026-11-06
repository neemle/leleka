//! Moved out of the parent module by STRA-338: impl MtpSession.

#[allow(unused_imports)]
use super::*;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MtpSession {
    pub(in crate::qwen_forward) fn test_chunk_snapshot(&self) -> MtpChunkNumericSnapshot {
        MtpChunkNumericSnapshot {
            binding: self.binding.clone(),
            next_position: self.next_position,
            cells: Rc::clone(&self.kv.cells),
            residual: self.residual.clone(),
        }
    }
    pub(in crate::qwen_forward) fn test_chunk_eq(
        &self,
        expected: &MtpChunkNumericSnapshot,
    ) -> bool {
        self.binding.matches(&expected.binding)
            && self.next_position == expected.next_position
            && self.kv.next_position == expected.next_position
            && self.kv.cells.len() == expected.cells.len()
            && self
                .kv
                .cells
                .iter()
                .zip(expected.cells.iter())
                .all(|(a, b)| a.key == b.key && a.value == b.value)
            && match (&self.residual, &expected.residual) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.len() == b.len()
                        && a.iter()
                            .zip(b.iter())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                }
                _ => false,
            }
    }
}
