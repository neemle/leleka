//! Private real-arena continuation of the exact old prompt program.
use super::run_phases::HostStaging;
use super::*;
impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_original_arena(
        &mut self,
        p0: u32,
        t: u32,
        pooled: &[f32],
        tail: &[f32],
        dead: &[f32],
        raw_h: ffi::BufferHandle,
        qfull_h: ffi::BufferHandle,
        iq_h: ffi::BufferHandle,
        gamma: [ffi::BufferHandle; 4],
        out: [ffi::BufferHandle; 5],
        ws: &mut NativeBatchWorkspace<'ctx>,
        decode: bool,
    ) -> Result<()> {
        let (n, p) = (t as usize, p0 as usize);
        self.upload_run_state(p, pooled, tail, dead)?;
        let mut prepared = self.prepare_run((t, p0, decode), Some((raw_h, iq_h)), out[0])?;
        self.push_run_commands(&mut prepared.commands, &prepared.plan, Some(qfull_h), gamma, out)?;
        let (mut host, plan) = HostStaging::new(prepared, None);
        self.execute_run(&plan, out, ws, &mut host)?;
        self.check_run_flags(&host.flags)?;
        self.check_selected_ids(out[3], p, n)
    }
    pub(super) fn final_state_original_arena(
        &mut self,
        p0: usize,
        t: usize,
        initial_tail: &[f32],
        raw_h: ffi::BufferHandle,
    ) -> Result<QsaPromptIndexState> {
        self.final_state_with(p0, t, initial_tail, Some(raw_h))
    }
}
