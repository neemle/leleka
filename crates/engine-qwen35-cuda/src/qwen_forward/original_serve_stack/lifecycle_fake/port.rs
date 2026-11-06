//! The per-round seam: `OriginalServePort` over the scripted device.
use super::{FakeDevice, model};
use crate::qwen_forward::contract::{Error, Result};
use crate::qwen_forward::original_serve_engine::{DraftCompletion, OriginalServePort};

/// A verify window: the rows the engine staged and the model's answer to each.
pub(crate) struct Window {
    inputs: Vec<i32>,
    outputs: Vec<i32>,
    position: i64,
}

impl OriginalServePort for FakeDevice {
    type Window = Window;
    type Seed = ();
    type TargetCheckpoint = (Vec<i32>, i64);
    type DraftCheckpoint = i64;
    type Adaptive = u64;

    fn validate_current(&self, consumed: &[i32], input: i32, position: i64) -> Result<()> {
        let s = self.state();
        let ok = s.committed.len() as i64 == position + 1
            && s.committed.get(..consumed.len()) == Some(consumed)
            && s.committed[position as usize] == input;
        ok.then_some(()).ok_or(Error::IdentityMismatch)
    }

    fn checkpoint_target(&self) -> Result<Self::TargetCheckpoint> {
        let s = self.state();
        if s.pending.is_some() {
            return Err(Error::CudaExecution);
        }
        Ok((s.committed.clone(), s.sampler_cell))
    }

    fn checkpoint_draft(&self) -> Result<i64> {
        Ok(self.state().committed.len() as i64)
    }

    fn restore_target(&mut self, checkpoint: &Self::TargetCheckpoint) -> Result<()> {
        self.log("restore-target");
        let mut s = self.state();
        s.committed = checkpoint.0.clone();
        s.sampler_cell = checkpoint.1;
        Ok(())
    }

    fn restore_draft(&mut self, _: &i64) -> Result<()> {
        self.log("restore-draft");
        Ok(())
    }

    fn apply_pending(&mut self) -> Result<()> {
        Ok(())
    }

    fn run_window(&mut self, position: i64, inputs: &[i32], _consumed: &[i32]) -> Result<Window> {
        self.log(format!("run t={}", inputs.len()));
        self.begin_round()?;
        let outputs = inputs.iter().map(|&x| model(x)).collect();
        Ok(Window {
            inputs: inputs.to_vec(),
            outputs,
            position,
        })
    }

    fn validate_window(&self, window: &Window, position: i64, inputs: &[i32]) -> Result<()> {
        let same = window.position == position && window.inputs == inputs;
        same.then_some(()).ok_or(Error::IdentityMismatch)
    }

    fn window_outputs<'a>(&self, window: &'a Window) -> &'a [i32] {
        &window.outputs
    }

    fn commit_window(&mut self, window: &mut Window, keep: usize) -> Result<()> {
        self.log(format!("commit keep={keep}"));
        let (inputs, outputs) = (window.inputs.clone(), window.outputs.clone());
        self.state().pending = Some(super::Pending {
            keep,
            inputs,
            outputs,
        });
        Ok(())
    }

    /// The accepted rows and the token after them become the committed branch; the next input is that last token.
    fn wait_commit(&mut self) -> Result<()> {
        let Some(pending) = self.state().pending.take() else {
            return Ok(());
        };
        self.log("wait-commit");
        let mut s = self.state();
        s.committed
            .extend_from_slice(&pending.inputs[1..pending.keep]);
        s.committed.push(pending.outputs[pending.keep - 1]);
        s.sampler_cell += pending.keep as i64;
        Ok(())
    }

    fn drain_window(&mut self, _: Window) -> Result<()> {
        self.log("drain-window");
        Ok(())
    }

    fn discard_window(&mut self) -> Result<()> {
        self.log("discard-window");
        Ok(())
    }

    fn begin_adaptation(&mut self, next_round: u64) -> Result<u64> {
        Ok(next_round)
    }

    fn join_adaptation(&mut self, _: u64) -> Result<()> {
        Ok(())
    }

    fn stage_draft_history(&mut self, _: &[i32], _: i32) -> Result<()> {
        Ok(())
    }

    fn draft_committed(
        &mut self,
        _window: &Window,
        position: i64,
        accepted_row: usize,
        outputs: &[i32],
        max_drafts: usize,
        min_p: f32,
        _coupled: bool,
    ) -> Result<DraftCompletion> {
        self.log(format!("draft a={accepted_row}"));
        let (ids, probabilities) = self.draft_chain(outputs[accepted_row], max_drafts, min_p);
        Ok(DraftCompletion {
            ids,
            probabilities,
            first_cell: position + accepted_row as i64,
            accepted_row,
        })
    }

    fn drain_draft(&mut self) -> Result<()> {
        Ok(())
    }

    fn draft_first(
        &mut self,
        _: &(),
        _t: usize,
        cell: i64,
        token: i32,
        max_drafts: usize,
        min_p: f32,
        _coupled: bool,
    ) -> Result<DraftCompletion> {
        self.log("draft-first");
        let (ids, probabilities) = self.draft_chain(token, max_drafts, min_p);
        Ok(DraftCompletion {
            ids,
            probabilities,
            first_cell: cell,
            accepted_row: 0,
        })
    }

    fn drain_first(&mut self) -> Result<()> {
        Ok(())
    }
}
