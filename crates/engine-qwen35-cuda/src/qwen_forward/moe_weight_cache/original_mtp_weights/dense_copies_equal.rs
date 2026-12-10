//! Merges the two device copies of the MTP dense roles on the RT-directory path: when both are read back and prove
//! byte-equal, the cache adopts the RT bank allocation and frees its own, so the model holds one copy. Also builds
//! the retained original MTP weights from the cache.

use super::{
    Cell, Context, Dense, Error, ModelBinding, MoeWeightCache, MtpDenseShare, MtpKind, MtpRole, Rc, Result,
    RetainedDense, RetainedOriginalMtpWeights, WeightSource, binding_error, driver_error,
};

/// Two copies of a dense role may be merged only when kind, shape, length and every byte agree.
pub(super) fn dense_copies_equal(a: (MtpKind, usize, usize, &[u8]), b: (MtpKind, usize, usize, &[u8])) -> bool {
    (a.0, a.1, a.2) == (b.0, b.1, b.2) && a.3 == b.3
}
impl<'ctx> MoeWeightCache<'ctx> {
    /// The RT-directory serve path holds the MTP layer's dense roles twice: the pinned pack's copy that this cache
    /// uploaded (read by the prompt path's draft-KV recording through `mtp_matrix`) and the RT bank's own. When a
    /// role's two device copies are proven byte-equal here (both read back and compared), this cache adopts the RT
    /// bank's allocation and releases its own, so the model holds one copy. Values read by any kernel do not change.
    /// Roles the RT bank lacks (the indexer roles) and roles that differ are left alone.
    pub(in crate::qwen_forward) fn share_rt_mtp_dense(
        &mut self,
        retained: &RetainedOriginalMtpWeights<'ctx>,
    ) -> Result<MtpDenseShare> {
        if retained.source != WeightSource::RtDirectory || !std::ptr::eq(retained.context, self.context) {
            return Err(Error::IdentityMismatch);
        }
        let mut report = MtpDenseShare::default();
        for entry in self.dense.iter_mut() {
            Self::share_entry(&self.failed, entry, retained, &mut report)?;
        }
        Ok(report)
    }
    fn share_entry(
        failed: &Cell<bool>,
        entry: &mut Dense<'ctx>,
        retained: &RetainedOriginalMtpWeights<'ctx>,
        report: &mut MtpDenseShare,
    ) -> Result<()> {
        let Some(rt) = retained.dense.iter().find(|r| r.role == entry.role) else {
            report.kept += 1;
            return Ok(());
        };
        if Rc::ptr_eq(&rt.buffer, &entry.buffer) {
            return Ok(());
        }
        if (rt.kind, rt.rows, rt.columns) != (entry.kind, entry.rows, entry.columns)
            || rt.buffer.len() != entry.buffer.len()
        {
            report.kept += 1;
            return Ok(());
        }
        if !Self::device_copies_equal(entry, rt)? {
            report.kept += 1;
            report.differing += 1;
            return Ok(());
        }
        Self::adopt_rt_buffer(failed, entry, rt, report)
    }
    fn device_copies_equal(entry: &Dense<'ctx>, rt: &RetainedDense<'ctx>) -> Result<bool> {
        let mine = entry.buffer.copy_to_owned(entry.buffer.len()).map_err(driver_error)?;
        let theirs = rt.buffer.copy_to_owned(rt.buffer.len()).map_err(driver_error)?;
        Ok(dense_copies_equal((entry.kind, entry.rows, entry.columns, &mine), (rt.kind, rt.rows, rt.columns, &theirs)))
    }
    fn adopt_rt_buffer(
        failed: &Cell<bool>,
        entry: &mut Dense<'ctx>,
        rt: &RetainedDense<'ctx>,
        report: &mut MtpDenseShare,
    ) -> Result<()> {
        let old = std::mem::replace(&mut entry.buffer, Rc::clone(&rt.buffer));
        if let Ok(buffer) = Rc::try_unwrap(old) {
            report.released_bytes += buffer.len();
            if buffer.release().is_err() {
                failed.set(true);
                return Err(Error::CudaExecution);
            }
        }
        report.shared += 1;
        Ok(())
    }
    fn retain_dense_roles(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
        roles: Vec<MtpRole>,
    ) -> Result<Vec<RetainedDense<'ctx>>> {
        let mut dense = Vec::new();
        dense.try_reserve_exact(roles.len()).map_err(|_| Error::InputAllocation)?;
        for role in roles {
            let (kind, rows, columns, _) = self.mtp_matrix(binding, context, role)?;
            let entry = self.dense.iter().find(|entry| entry.role == role).ok_or(Error::IdentityMismatch)?;
            if self.dense.iter().filter(|entry| entry.role == role).count() != 1 {
                return Err(Error::IdentityMismatch);
            }
            dense.push(RetainedDense { role, kind, rows, columns, buffer: Rc::clone(&entry.buffer) });
        }
        Ok(dense)
    }
    pub(in crate::qwen_forward) fn retain_original_mtp_weights(
        &self,
        binding: &ModelBinding,
        context: &Context<'ctx>,
    ) -> Result<RetainedOriginalMtpWeights<'ctx>> {
        self.validate(binding, context)?;
        let pack = binding.mtp_weights().map_err(binding_error)?;
        let roles = pack.dense_roles(binding).map_err(binding_error)?;
        if roles.len() != self.dense.len() {
            return Err(Error::IdentityMismatch);
        }
        let dense = self.retain_dense_roles(binding, context, roles)?;
        let experts = Rc::clone(self.bank.as_ref().ok_or(Error::IdentityMismatch)?);
        if experts.len() as u64 != pack.expert_file_bytes() {
            return Err(Error::InvalidDimension);
        }
        Ok(RetainedOriginalMtpWeights {
            binding: binding.identity(),
            context: self.context,
            dense,
            experts,
            source: WeightSource::Pinned,
            dense_file_bytes: pack.dense_file_bytes(),
            loaded_bytes: 0,
            extras: Vec::new(),
        })
    }
}
