//! Window PLE rows decoded ahead of their window (`LELEKA_PLE_ON_CHAIN`): impl KarPleCache.

use super::{AHEAD_ROWS_KEEP, AheadRow, Error, KarPleBinding, KarPleCache, Result};

impl<'ctx> KarPleCache<'ctx> {
    /// The decoded values of the sixteen rows: the ones `gather_ahead` already decoded when it holds them, else a
    /// gather now. `LELEKA_PLE_ON_CHAIN=verify` also gathers the held rows directly and refuses a window whose held
    /// values differ in any bit (the identity check).
    pub(in super::super) fn gather(&mut self, binding: &KarPleBinding, rows: &[u64; 16]) -> Result<Box<[f32]>> {
        let Some(at) = self.ahead_rows.iter().position(|held| &held.rows == rows) else {
            return self.gather_direct(binding, rows);
        };
        self.admit_binding(binding)?;
        let held = self.ahead_rows.swap_remove(at).values;
        super::super::original_serve_profile::add("ple.ahead_hit", 0.0);
        let verify = binding.settings().decode.ple_on_chain == crate::settings::PleOnChain::Verify;
        if verify {
            self.verify_held(binding, rows, &held)?;
        }
        Ok(held)
    }
    // `LELEKA_PLE_ON_CHAIN=verify`: the held values against a direct gather of the same rows, bit for bit.
    fn verify_held(&mut self, binding: &KarPleBinding, rows: &[u64; 16], held: &[f32]) -> Result<()> {
        if !same_bits(held, &self.gather_direct(binding, rows)?) {
            eprintln!("leleka-ple-on-chain: MISMATCH rows {rows:?}");
            return Err(Error::IdentityMismatch);
        }
        self.verified += 1;
        if self.verified == 1 || self.verified.is_multiple_of(500) {
            eprintln!("leleka-ple-on-chain: verified {} window rows equal to a direct gather", self.verified);
        }
        Ok(())
    }
    /// Gather the sixteen rows of a window row that is not asked for yet and keep the values for its `gather`. The
    /// decoded value of a row depends only on its packet, so gathering early or in another order changes no value.
    pub(in super::super) fn gather_ahead(&mut self, binding: &KarPleBinding, rows: &[u64; 16]) -> Result<()> {
        let values = self.gather_direct(binding, rows)?;
        self.ahead_rows.push(AheadRow { rows: *rows, values });
        if self.ahead_rows.len() > AHEAD_ROWS_KEEP {
            self.ahead_rows.remove(0);
        }
        Ok(())
    }
    /// A new round's window starts: rows gathered for an earlier one that no window took are dropped.
    pub(in super::super) fn forget_ahead_rows(&mut self) {
        self.ahead_rows.clear();
    }
}
// Two decoded rows equal in every bit (NaN payloads included; the decode refuses non-finite values anyway).
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
