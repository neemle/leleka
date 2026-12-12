//! The serve step of `OriginalServeStack::decode_phase` once the expert pool is chosen. The pool is a type parameter:
//! the host calls it through static dispatch on every window group and every round, never through a vtable.

use super::decode_view::{Book, Extra, Ids, Owners, Policy, Reads};
use super::{
    DecodeGraphKey, DecodeResources, DeviceBuffer, DeviceRef, Ending, GraphReuse, HostOwners, OriginalServeHost,
    OriginalServePool, QsaOwnerHome, Rc, RequestSampling, Result, ServeEnv, ServeOutcome, ServeRequest, SpecError,
    TailMode, serve_over_host, teardown_decode,
};
use leleka_cuda_driver::OriginalVerifyQsaJournal;

/// What one request is served with, besides the expert pool and the view's owners.
pub(super) struct ServeJob<'r, 'ctx> {
    pub(super) request: &'r ServeRequest,
    pub(super) sampling: RequestSampling,
    /// The inputs the kept decode graphs are specific to, taken when the switch is on.
    pub(super) key: Option<DecodeGraphKey>,
    /// The token sequence the session holds (the prompt without its last token).
    pub(super) committed: Vec<i32>,
    pub(super) resources: DecodeResources<'ctx>,
}

/// The groups of the decode view the serve step uses; the view's tier is left out, the pool borrows it.
pub(super) struct ServeParts<'s, 'a, 'ctx> {
    pub(super) ids: Ids<'s, 'a, 'ctx>,
    pub(super) reads: Reads<'s, 'ctx>,
    pub(super) owners: Owners<'s, 'ctx>,
    pub(super) extra: Extra<'s, 'ctx>,
    pub(super) policy: Policy<'s>,
    pub(super) book: Book<'s, 'ctx>,
    pub(super) ple_history: &'s DeviceRef<'ctx>,
    pub(super) held: &'s mut GraphReuse<DecodeResources<'ctx>>,
}

/// The pool, the QSA journal with its layer slots, and the PLE history image a host is built over.
type HostTail<'h, 'ctx, P> = (&'h mut P, Rc<OriginalVerifyQsaJournal<'ctx>>, &'h [usize], &'h DeviceBuffer<'ctx>);

impl<'s, 'a, 'ctx> ServeParts<'s, 'a, 'ctx> {
    /// Serve the request over `pool`: build the host, run the engine over the verifier and the host, and take the
    /// owners back.
    pub(super) fn serve_over<P: OriginalServePool<'ctx>>(
        mut self,
        pool: &mut P,
        job: ServeJob<'_, 'ctx>,
        channels: (&mut impl FnMut(&[i32]) -> Result<()>, &mut impl FnMut() -> bool),
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let ServeJob { request, sampling, key, committed, resources } = job;
        let DecodeResources { verifier, qsa, slots } = resources;
        let want_tail = begin_tail(&mut self.policy, &mut self.book);
        let tail = (pool, Rc::clone(&qsa), &slots[..], &**self.ple_history);
        let owners = host_owners((&self.ids, &self.reads, &mut self.owners, &mut self.extra), tail);
        let host = OriginalServeHost::new(owners, committed, self.policy.config.max_context as u64, sampling);
        let env = serve_env(&mut self.policy, &mut self.book, want_tail);
        let (served, verifier, outcome) = serve_over_host(verifier, host, request, channels, env)?;
        let resources = DecodeResources { verifier, qsa, slots };
        let (executor, session) = (&mut *self.owners.executor, &mut *self.owners.session);
        let home = QsaOwnerHome { executor, binding: self.ids.binding, dense: self.reads.dense, session };
        let tail = (self.reads.moe, self.ids.shared);
        let ending = Ending::of(outcome, (key, served.is_ok()), &mut *self.held, tail);
        teardown_decode(resources, ending, home, self.ids.context, &mut *self.book.broken);
        served
    }
}

/// Whether the request ends on a reply checkpoint; the controller drafts past the last round for it, and the settled
/// tail of the previous request is forgotten.
fn begin_tail(policy: &mut Policy<'_>, book: &mut Book<'_, '_>) -> bool {
    let want_tail = policy.config.prefix.as_ref().is_some_and(|p| p.tail == TailMode::Reply) && book.prefix_live;
    policy.controller.set_final_draft(want_tail);
    *book.tail_consumed = None;
    want_tail
}

/// The owners of a host from the view's groups, over the pool, journal and PLE history of `tail`.
fn host_owners<'h, 'ctx, P>(
    groups: (&'h Ids<'_, '_, 'ctx>, &'h Reads<'_, 'ctx>, &'h mut Owners<'_, 'ctx>, &'h mut Extra<'_, 'ctx>),
    tail: HostTail<'h, 'ctx, P>,
) -> HostOwners<'h, 'ctx, P> {
    let (ids, reads, owners, extra) = groups;
    let (pool, qsa, slots, ple_history) = tail;
    HostOwners {
        binding: ids.binding,
        dense: reads.dense,
        context: ids.context,
        session: &mut *owners.session,
        draft: &mut *owners.draft,
        executor: &mut *owners.executor,
        kar: extra.kar.as_deref_mut(),
        history: &mut *extra.history,
        pool,
        qsa,
        slots,
        ple_history,
        policy: extra.policy,
    }
}

/// The borrowed state the serve step reads and writes besides the verifier and the host.
fn serve_env<'r, 'ctx>(
    policy: &'r mut Policy<'_>,
    book: &'r mut Book<'_, 'ctx>,
    want_tail: bool,
) -> ServeEnv<'r, 'ctx> {
    ServeEnv {
        config: policy.config,
        settings: &*policy.settings,
        controller: &mut *policy.controller,
        marks: &mut *book.marks,
        arm_label: book.arm_label,
        conversation: &mut *book.conversation,
        prefix_live: book.prefix_live,
        tail_consumed: &mut *book.tail_consumed,
        broken: &mut *book.broken,
        want_tail,
    }
}
