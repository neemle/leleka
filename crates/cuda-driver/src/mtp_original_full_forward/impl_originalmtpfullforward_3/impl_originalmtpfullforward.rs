//! Moved out of the parent module by STRA-338: impl OriginalMtpFullForward.

#[allow(unused_imports)]
use super::*;

#[path = "prefix_parts.rs"]
mod prefix_parts;
#[path = "prefix_rows.rs"]
mod prefix_rows;

impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Builds the literal full=true T1 prefix with genuine retained model roles.
    /// The resulting graph resource owns all scratch, records, weights and ring;
    /// this method neither launches nor declares any input/output complete.
    pub(in super::super) fn prefix_commands(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        t: usize,
        step_row: usize,
    ) -> Result<(Vec<ScalarCommand>, Option<OriginalMtpNativeGather<'ctx>>)> {
        self.prefix_preflight(scalar, ring, policy)?;
        let retained = Rc::clone(&self.inner.weights.prefix);
        let (wh, embedding) = Self::prefix_roles(scalar, ring, &retained)?;
        self.prefix_check_shape(scalar, ring, t, step_row)?;
        let prefix_policy = Self::prefix_scalar_policy(policy);
        let a = self.prefix_addresses(scalar, t, step_row)?;
        let mut cmds = Self::prefix_start(scalar)?;
        let native_embedding = Self::prefix_native_embedding(scalar, &retained, t)?;
        if let Some(embedding) = embedding {
            Self::prefix_embedding_lookup(&mut cmds, embedding, &a, t)?;
        }
        let q = Self::prefix_embedding_branch(scalar, &mut cmds, &a, &wh, t)?;
        Self::prefix_hidden_branch(scalar, &mut cmds, &a, &wh, (q, t))?;
        Self::prefix_mix_and_gr(scalar, &mut cmds, &a, &wh, (t, &prefix_policy))?;
        let (kc, vc) = Self::prefix_kv_projection(scalar, ring, &mut cmds, &a, (&wh, q, t))?;
        for row in 0..t {
            Self::prefix_row_commands(scalar, ring, &mut cmds, &a, (&policy.kv, &wh, kc, vc, row))?;
        }
        Self::prefix_publish_steps(scalar, ring, &mut cmds, (a.step, t))?;
        Ok((cmds, native_embedding))
    }
}
