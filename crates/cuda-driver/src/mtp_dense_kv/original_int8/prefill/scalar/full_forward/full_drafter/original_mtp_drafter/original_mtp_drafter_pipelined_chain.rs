//! The pipelined draft chain of `OriginalMtpDrafter` (`LELEKA_DRAFT_CHAIN_PIPELINE`, greedy drafts only), moved out of
//! `original_mtp_drafter_finish_chain.rs` (size).

use super::original_mtp_drafter_finish_chain::{ChainGraphs, chain_key};
use super::{
    Context, Error, MtpOriginalInt8, OriginalGpuStream, OriginalGraphKey, OriginalMtpDrafter, OriginalMtpFullPolicy,
    OriginalMtpStepOutput, Result,
};

impl<'ctx> OriginalMtpDrafter<'ctx> {
    /// Chain steps 1..limit enqueued back to back behind the round graph (greedy drafts with `min_p` 0: the depth is
    /// known up front, every step's cell record is static and its token comes from the device), one stream drain, then
    /// every step's output is read and the shared numerical flags are checked once. The kernels and their order are
    /// those of the sequential path; only the host round trip between two steps (stream sync, flag read-back, record
    /// write, launch) is gone. The step graphs of this path are recorded without the flag resets, so a fault of any
    /// step stays set until the single read. While a graph is missing it is recorded first, on the idle stream.
    pub(super) fn finish_chain_pipelined(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        (key, limit): (OriginalGraphKey, i32),
        (ids, probabilities): (&mut [i32; 8], &mut [f32; 8]),
    ) -> Result<usize> {
        let steps = 1..limit as usize;
        let first = if self.chain_graphs_recorded(steps.clone())? {
            None
        } else {
            let first = self.finish_first_step(key)?;
            self.record_chain_graphs(ring, policy, steps.clone())?;
            Some(first)
        };
        let _span = crate::host_profile::span("mtp.chain_pipelined");
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let outputs = Self::run_chain(self.context, (graphs, stream), (key, steps), first);
        let outputs = outputs.inspect_err(|_| self.fail_if_poisoned())?;
        for (j, output) in outputs.into_iter().enumerate() {
            ids[j] = output.token;
            probabilities[j] = output.probability;
        }
        Ok(limit as usize)
    }

    /// Enqueues the steps back to back, drains the stream once and reads every output.
    fn run_chain(
        context: &'ctx Context<'ctx>,
        (graphs, stream): (&mut ChainGraphs<'ctx>, &mut OriginalGpuStream<'ctx>),
        (key, steps): (OriginalGraphKey, std::ops::Range<usize>),
        first: Option<OriginalMtpStepOutput>,
    ) -> Result<Vec<OriginalMtpStepOutput>> {
        // LELEKA_SERVE_PROFILE: the GPU time of the whole run (events around the enqueues), next to its wall time
        let mut timing = Self::timing_events(context);
        if let Some((a, _)) = timing.as_mut() {
            let _ = a.record(stream);
        }
        Self::enqueue_chain(graphs, stream, steps.clone())?;
        if let Some((_, b)) = timing.as_mut() {
            let _ = b.record(stream);
        }
        let done = stream.synchronize_with_receipt()?;
        if let Some(ms) = timing.as_ref().and_then(|(a, b)| a.elapsed_ms(b).ok()) {
            crate::host_profile::add("gpu.mtp_chain_pipelined", f64::from(ms));
        }
        Self::chain_outputs(graphs, key, steps, &done, first)
    }

    fn enqueue_chain(
        graphs: &mut ChainGraphs<'ctx>,
        stream: &mut OriginalGpuStream<'ctx>,
        steps: std::ops::Range<usize>,
    ) -> Result<()> {
        for j in steps {
            let graph = graphs.find_mut(chain_key(j))?.ok_or(Error::InvalidQwenShape)?;
            graph.mtp_stage_chain_ahead()?;
            graph.enqueue(stream)?;
        }
        Ok(())
    }

    /// The outputs of the round graph (when its read was deferred) and of every step, after the one drain; the flag
    /// words are checked with the last step.
    fn chain_outputs(
        graphs: &mut ChainGraphs<'ctx>,
        key: OriginalGraphKey,
        steps: std::ops::Range<usize>,
        done: &crate::OriginalStreamDrained<'ctx>,
        first: Option<OriginalMtpStepOutput>,
    ) -> Result<Vec<OriginalMtpStepOutput>> {
        let mut outputs = Vec::with_capacity(steps.len() + 1);
        outputs.push(match first {
            Some(output) => output,
            None => graphs.find_mut(key)?.ok_or(Error::InvalidQwenShape)?.mtp_finish_drained(done, false)?,
        });
        let last = steps.end - 1;
        for j in steps {
            let graph = graphs.find_mut(chain_key(j))?.ok_or(Error::InvalidQwenShape)?;
            outputs.push(graph.mtp_finish_drained(done, j == last)?);
        }
        Ok(outputs)
    }

    fn chain_graphs_recorded(&mut self, steps: std::ops::Range<usize>) -> Result<bool> {
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        for j in steps {
            if graphs.find_mut(chain_key(j))?.is_none() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Records the missing no-reset step graphs; the stream must be idle (the round graph was read back).
    fn record_chain_graphs(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        steps: std::ops::Range<usize>,
    ) -> Result<()> {
        for j in steps {
            self.record_chain_graph(ring, policy, j)?;
        }
        Ok(())
    }

    fn record_chain_graph(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        j: usize,
    ) -> Result<()> {
        let full = self.full.as_ref().ok_or(Error::ContextPoisoned)?;
        let scalar = self.scalar.as_ref().ok_or(Error::ContextPoisoned)?;
        let graphs = self.graphs.as_mut().ok_or(Error::ContextPoisoned)?;
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let captures = graphs.captures();
        let pol = policy.for_capture(j, false);
        let graph = graphs.record(
            chain_key(j),
            stream,
            || full.prepare_chain_step(scalar, ring, j, &pol),
            |c, r| r.capture(c),
        )?;
        let metadata = graph.mtp_resource_metadata()?;
        if graphs.captures() != captures {
            self.graph_metadata = self.graph_metadata.checked_add(metadata).ok_or(Error::BudgetExceeded)?;
        }
        Ok(())
    }
}
