//! Non-resident run of the QSA prompt index program: uploads the prior image and rows, stages the commands and
//! executes them under the context guard, then checks the status words and the selected IDs.

use super::run_phases::{HostStaging, RunPlan};
use super::{
    IndexProgramSpans, NativeBatchWorkspace, QsaPromptIndexWorkspace, Result, SelectRequest, combine, encode, ffi,
};

impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    /// Uploads the prior image and the rows of `request`, runs the index program over them and checks the status
    /// words and the selected IDs.
    pub(super) fn run(
        &mut self,
        request: &SelectRequest<'_>,
        spans: IndexProgramSpans,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        let SelectRequest { prior, rows, is_decode: decode } = *request;
        let (t, p0, out) = (rows.row_count, rows.first_position, spans.outputs);
        let (n, p) = (t as usize, p0 as usize);
        self.upload_run_inputs(prior, &rows)?;
        let mut prepared = self.prepare_run((t, p0, decode), None, out[0])?;
        self.push_run_commands(&mut prepared.commands, &prepared.plan, None, spans)?;
        let kv = Some([encode(rows.keys)?, encode(rows.values)?]);
        let (mut host, plan) = HostStaging::new(prepared, kv);
        self.execute_run(&plan, out, ws, &mut host)?;
        self.check_run_flags(&host.flags)?;
        self.check_selected_ids(out[3], p, n)
    }

    /// Runs the staged copies and launches under the context guard, then reads the status words back.
    pub(super) fn execute_run(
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
