//! Moved out of the parent module by STRA-338: impl QsaPromptIndexWorkspace (3).

use super::run_phases::{HostStaging, RunPlan, run_theta, step_bytes};
#[allow(unused_imports)]
use super::*;

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self,
        p0: u32,
        t: u32,
        pooled: &[f32],
        tail: &[f32],
        dead: &[f32],
        raw: &[f32],
        k: &[f32],
        v: &[f32],
        qfull: &[f32],
        iq: &[f32],
        gamma: [ffi::BufferHandle; 4],
        out: [ffi::BufferHandle; 5],
        ws: &mut NativeBatchWorkspace<'ctx>,
        decode: bool,
    ) -> Result<()> {
        let n = t as usize;
        let p = p0 as usize;
        self.upload_run_inputs(p, pooled, tail, dead, raw, qfull, iq)?;
        let steps = step_bytes(p, n)?;
        let status = self.handle(10, 64)?;
        let mut commands: Vec<(Launch, Arguments)> = Vec::new();
        commands.try_reserve_exact(32 + 4 * n.div_ceil(256)).map_err(|_| Error::HostAllocation)?;
        let theta = run_theta()?;
        let (decode_positions, positions) = if decode {
            let (words, span) = self.decode_position_words(p0, n)?;
            (words, Some(span))
        } else {
            (Vec::new(), None)
        };
        let plan = self.run_plan((t, p0, decode), out[0], status, (positions, theta))?;
        self.push_run_commands(&mut commands, &plan, gamma, out)?;
        let k_bytes = encode(k)?;
        let v_bytes = encode(v)?;
        let mut host = HostStaging {
            commands,
            steps,
            zero: vec![0u8; 64],
            flags: vec![0u8; 64],
            k_bytes,
            v_bytes,
            decode_positions,
        };
        self.execute_run(&plan, out, ws, &mut host)?;
        self.check_run_flags(&host.flags)?;
        self.check_selected_ids(out[3], p, n)
    }

    /// Runs the staged copies and launches under the context guard, then reads the status words back.
    fn execute_run(
        &mut self,
        plan: &RunPlan,
        out: [ffi::BufferHandle; 5],
        ws: &mut NativeBatchWorkspace<'ctx>,
        host: &mut HostStaging,
    ) -> Result<()> {
        let context = self.context;
        let blas = ws.blas()?;
        let guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.fail_run(ws);
                return Err(error);
            }
        };
        let operation = self.submit_run(blas, plan, out, host);
        let sync = blas.synchronize();
        let read = if sync.is_ok() { context.driver.api.copy_to(plan.status, &mut host.flags) } else { Ok(()) };
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || read.is_err() || pop.is_err() {
            self.fail_run(ws);
            std::mem::forget(std::mem::take(host));
            return combine(combine(combine(operation, sync), read), pop);
        }
        combine(combine(combine(operation, sync), read), pop)
    }
}
