//! Builds the full=true T1 prefix command list of the draft step from the retained model roles; it only records
//! commands and launches nothing. Its row, part and embedding helpers are the prefix_parts and prefix_rows submodules.

use super::{
    Arg, BufferHandle, DeviceBuffer, DraftKvPolicy, EmbeddingKind, Error, LaunchShape, MTP_ORIGINAL_MAX_CELLS,
    MTP_ORIGINAL_WINDOW, MtpOriginalInt8, OriginalMtpEmbedding, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpNativeGather, OriginalMtpRetainedPrefix, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
    PrefixEmbedding, PrefixRows, ProjectionBuffers, Rc, Result, ScalarCommand, ScalarPrefixPlan, checked,
    validate_scalar_prefix,
};

use super::super::{DraftShape, POS_ROW_BYTES, role_extents};

mod prefix_parts;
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
        covered: PrefixRows,
    ) -> Result<ScalarPrefixPlan<'ctx>> {
        let PrefixRows { rows: t, step_row } = covered;
        self.prefix_preflight(scalar, ring, policy)?;
        let retained = Rc::clone(&self.inner.weights.prefix);
        let (wh, embedding) = Self::prefix_roles(scalar, ring, &retained)?;
        self.prefix_check_shape(scalar, ring, t, step_row)?;
        let prefix_policy = Self::prefix_scalar_policy(policy);
        let a = self.prefix_addresses(scalar, t, step_row)?;
        let mut cmds = Self::prefix_start(scalar)?;
        let native_embedding = Self::prefix_embeddings(scalar, &retained, &mut cmds, embedding, (&a, t))?;
        let q = Self::prefix_embedding_branch(scalar, &mut cmds, &a, &wh, t)?;
        Self::prefix_mix_inputs(scalar, &mut cmds, (&a, &wh), (q, t, &prefix_policy))?;
        Self::prefix_tail(scalar, ring, &mut cmds, &a, (&policy.kv, &wh, q, t))?;
        Ok(ScalarPrefixPlan { commands: cmds, native_embedding, step_row })
    }
}
