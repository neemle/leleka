//! The shared walk of the global expert stream (`consume_layer` and its grouped form), split out by STRA-338 size pass
//! 2.

use super::{
    BufferHandle, Entry, Error, ORIGINAL_MMQ_GROUP, Ordering, OriginalGpuStream, OriginalStreamAll,
    OriginalStreamAllGatheredGroup, OriginalStreamAllGroupProducer, OriginalStreamAllMember, Result, abi, thread,
};

/// What a streamed expert's callback gets: the issued entry, its ring slot, its target blob and the used event.
pub(crate) struct Streamed<'a> {
    api: &'a abi::Api,
    entry: Entry,
    target: BufferHandle,
    used: usize,
}

impl Streamed<'_> {
    /// Exact Original used mark, after the producer's last read of the blob.
    fn record_used(&self, compute: &mut OriginalGpuStream<'_>) -> Result<()> {
        compute.with_enqueue(|s| self.api.record(self.used, s))
    }
}

/// A layer of a stream-all walk and the end of its entries in the job list.
#[derive(Clone, Copy)]
struct WalkedLayer {
    layer: u8,
    end: usize,
}

/// One expert of a sorted layer list and its place in the 16-wide gather groups.
pub(crate) struct GroupStep<'a> {
    expert: u32,
    ids: &'a [u32],
    j: usize,
    slot: usize,
    last: bool,
}

impl GroupStep<'_> {
    fn gather<'ctx, P: OriginalStreamAllGroupProducer<'ctx>>(
        &self,
        producer: &mut P,
        (context, blob, bytes): (&'ctx crate::Context<'ctx>, BufferHandle, usize),
        compute: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        let member =
            OriginalStreamAllMember { context, expert: self.expert, blob, bytes, _borrow: std::marker::PhantomData };
        producer.gather(&member, self.slot, compute)
    }
    fn project_if_last<'ctx, P: OriginalStreamAllGroupProducer<'ctx>>(
        &self,
        producer: &mut P,
        compute: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        if !self.last {
            return Ok(());
        }
        producer.project(&OriginalStreamAllGatheredGroup { first: self.j - self.slot, experts: self.ids }, compute)
    }
}

impl<'s, 'arena, 'loan, 'ctx> OriginalStreamAll<'s, 'arena, 'loan, 'ctx> {
    /// The layer is the next one, inside the scope, and the experts are strictly ascending ids.
    pub(crate) fn check_layer(&self, layer: u8, experts: &[u32]) -> Result<()> {
        if layer != self.next_layer
            || layer < self.first
            || layer >= self.end
            || experts.len() > self.experts
            || experts.windows(2).any(|p| p[0] >= p[1])
            || experts.iter().any(|e| *e as usize >= self.experts)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn streams_next(&self, expert: u32, layer_end: usize) -> bool {
        self.cursor < layer_end && self.issuer.entries[self.cursor].expert == expert
    }
    /// The streamed expert under the cursor: wait for its issued copy, let `produce` read the blob on the compute
    /// stream, then give the ring slot back.
    fn consume_streamed(
        &mut self,
        layer: u8,
        produce: impl FnOnce(&Streamed<'_>, &mut OriginalGpuStream<'ctx>) -> Result<()>,
    ) -> Result<()> {
        let k = self.cursor;
        let entry = self.issuer.entries[k];
        if entry.layer != layer {
            return Err(Error::InvalidQwenShape);
        }
        while self.issuer.issued.load(Ordering::Acquire) <= k {
            self.healthy()?;
            thread::yield_now();
        }
        let slot = k % self.issuer.ring;
        let api = &self.stager.api;
        let copied = self.issuer.events.copied[slot];
        let compute = self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
        compute.with_enqueue(|s| api.wait(s, copied))?;
        let streamed = Streamed { api, entry, target: self.issuer.targets[slot], used: self.issuer.events.used[slot] };
        produce(&streamed, compute)?;
        self.cursor += 1;
        self.give_back()
    }
    /// Ascending global stream walk of one layer; `resident` finds the blob of an expert the stream does not carry.
    pub(crate) fn walk_layer(
        &mut self,
        layer: u8,
        experts: &[u32],
        mut producer: impl FnMut(u32, BufferHandle, usize, &mut OriginalGpuStream<'ctx>) -> Result<()>,
        mut resident: impl FnMut(&Self, u8, u32) -> Result<(BufferHandle, usize)>,
    ) -> Result<()> {
        let layer_end = self.layer_start[layer as usize + 1];
        for &e in experts {
            self.walk_expert(WalkedLayer { layer, end: layer_end }, e, &mut producer, &mut resident)?;
        }
        self.release_unused(self.experts as u32, layer_end)?;
        self.next_layer += 1;
        Ok(())
    }
    fn walk_expert(
        &mut self,
        walked: WalkedLayer,
        e: u32,
        producer: &mut impl FnMut(u32, BufferHandle, usize, &mut OriginalGpuStream<'ctx>) -> Result<()>,
        resident: &mut impl FnMut(&Self, u8, u32) -> Result<(BufferHandle, usize)>,
    ) -> Result<()> {
        let WalkedLayer { layer, end: layer_end } = walked;
        self.release_unused(e, layer_end)?;
        self.healthy()?;
        if self.streams_next(e, layer_end) {
            return self.consume_streamed(layer, |st, compute| {
                producer(e, st.target, st.entry.bytes, compute)?;
                st.record_used(compute)
            });
        }
        let (h, n) = resident(self, layer, e)?;
        producer(e, h, n, self.compute.as_mut().ok_or(Error::ContextPoisoned)?)
    }
    /// Literal ascending global stream walk with default16/actual lastpartial.
    pub(crate) fn walk_grouped<P: OriginalStreamAllGroupProducer<'ctx>>(
        &mut self,
        layer: u8,
        experts: &[u32],
        producer: &mut P,
        mut resident: impl FnMut(&Self, u8, u32) -> Result<(BufferHandle, usize)>,
    ) -> Result<()> {
        let layer_end = self.layer_start[layer as usize + 1];
        let mut group_ids = [0u32; ORIGINAL_MMQ_GROUP];
        for (j, &expert) in experts.iter().enumerate() {
            self.release_unused(expert, layer_end)?;
            self.healthy()?;
            let slot = j % ORIGINAL_MMQ_GROUP;
            group_ids[slot] = expert;
            let last = slot + 1 == ORIGINAL_MMQ_GROUP || j + 1 == experts.len();
            let step = GroupStep { expert, ids: &group_ids[..slot + 1], j, slot, last };
            self.group_step(WalkedLayer { layer, end: layer_end }, &step, producer, &mut resident)?;
        }
        self.release_unused(self.experts as u32, layer_end)?;
        self.next_layer += 1;
        Ok(())
    }
    fn group_step<P: OriginalStreamAllGroupProducer<'ctx>>(
        &mut self,
        walked: WalkedLayer,
        step: &GroupStep<'_>,
        producer: &mut P,
        resident: &mut impl FnMut(&Self, u8, u32) -> Result<(BufferHandle, usize)>,
    ) -> Result<()> {
        let WalkedLayer { layer, end: layer_end } = walked;
        let context = self.stager.context;
        if self.streams_next(step.expert, layer_end) {
            return self.consume_streamed(layer, |st, compute| {
                step.gather(producer, (context, st.target, st.entry.bytes), compute)?;
                // Exact Original used mark AFTER actual gather's last source read, BEFORE
                // the grouped math for the last member. No new host/device synchronization.
                st.record_used(compute)?;
                step.project_if_last(producer, compute)
            });
        }
        let (blob, bytes) = resident(self, layer, step.expert)?;
        let compute = self.compute.as_mut().ok_or(Error::ContextPoisoned)?;
        step.gather(producer, (context, blob, bytes), compute)?;
        step.project_if_last(producer, compute)
    }
}
