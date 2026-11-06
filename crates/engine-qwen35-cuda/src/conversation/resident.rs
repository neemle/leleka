//! Parking of device-resident sessions: the conversation policy as the Rust
//! serving actor uses it.
//!
//! The Rust actor's sessions are immutable-producer states that stay on the
//! device (`PrefixSession`), so "parking" a conversation means keeping its
//! session object alive beside the live one instead of copying it to host RAM.
//! The policy is the Original's, unchanged: one LIVE session continues without
//! a copy when its committed tokens are a prefix of the request; otherwise the
//! best parked conversation (longest reusable prefix; ties to the most
//! recently parked) is swapped in and the outgoing one is parked, subject to a
//! slot count and a byte budget with oldest-first eviction. Parking is opt in
//! (budget 0 disables it and leaves exactly one live session).
//!
//! Differences from the host-snapshot manager are structural, not policy:
//!
//!  * bytes are an ACCOUNTING ESTIMATE of retained device state
//!    ([`ResidentPolicy::estimate`]), not an allocation fact, and there is no
//!    host-RAM admission (nothing is copied to host memory);
//!  * no turn-boundary checkpoints: a retained draft/target product pair can
//!    only resume at the end of the tokens it committed (the single position
//!    whose head product exists), so a mid-prompt checkpoint has nothing to
//!    resume from. The checkpoint chain belongs to the snapshot path
//!    ([`super::manager`]).

use super::cache::{CheckpointKey, ConversationCache, ConversationImageKey, ParkedConversation};
use crate::settings::EnvSource;

/// Operator policy for parking resident sessions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentPolicy {
    /// Retained device bytes the parked sessions may account for; 0 disables parking.
    pub budget_bytes: usize,
    pub slots: usize,
    /// Accounting: state every session holds regardless of length (GDN
    /// recurrence + convolution for 36 layers, PLE history).
    pub fixed_bytes: usize,
    /// Accounting: retained K/V per committed token (12 QSA layers, 2 KV
    /// heads, K and V in fp16).
    pub bytes_per_token: usize,
}

impl ResidentPolicy {
    /// Parking off: exactly one live continuation, as before.
    pub const fn disabled() -> Self {
        Self { budget_bytes: 0, slots: 4, fixed_bytes: 118_038_528, bytes_per_token: 24_576 }
    }

    pub fn enabled(&self) -> bool {
        self.budget_bytes != 0 && self.slots != 0
    }

    /// Accounted bytes of a session that committed `tokens` tokens.
    pub fn estimate(&self, tokens: usize) -> usize {
        self.fixed_bytes.saturating_add(tokens.saturating_mul(self.bytes_per_token))
    }

    /// Strict parse of the operator knobs (`LELEKA_CONVERSATION_CACHE_MIB`,
    /// `LELEKA_CONVERSATION_CACHE_SLOTS`). Absent means default; anything that
    /// is not a plain decimal number in range is an error (never a guess).
    pub fn from_values(mib: Option<&str>, slots: Option<&str>) -> Result<Self, &'static str> {
        fn number(text: &str, max: u64) -> Result<u64, &'static str> {
            if text.is_empty() || text.len() > 12 || !text.bytes().all(|b| b.is_ascii_digit()) {
                return Err("invalid conversation cache setting");
            }
            let value: u64 = text.parse().map_err(|_| "invalid conversation cache setting")?;
            if value > max {
                return Err("conversation cache setting out of range");
            }
            Ok(value)
        }
        let mut policy = Self::disabled();
        if let Some(text) = mib {
            policy.budget_bytes =
                usize::try_from(number(text, 1 << 22)? << 20).map_err(|_| "conversation cache too large")?;
        }
        if let Some(text) = slots {
            policy.slots = number(text, 64)? as usize;
        }
        Ok(policy)
    }

    /// The process environment's operator knobs.
    pub fn from_environment() -> Result<Self, &'static str> {
        Self::from_source(crate::settings::process().env())
    }

    /// The same knobs read from `env`: a value that is set but not valid unicode is refused.
    pub(crate) fn from_source(env: &impl EnvSource) -> Result<Self, &'static str> {
        let read = |name: &str| match env.get_os(name) {
            None => Ok(None),
            Some(value) => value.into_string().map(Some).map_err(|_| "invalid conversation cache setting"),
        };
        let (mib, slots) = (read("LELEKA_CONVERSATION_CACHE_MIB")?, read("LELEKA_CONVERSATION_CACHE_SLOTS")?);
        Self::from_values(mib.as_deref(), slots.as_deref())
    }
}

/// A conversation held beside the live one: its committed tokens, the bytes it
/// is accounted for, and the session itself.
pub struct ParkedResident<S> {
    ids: Vec<i32>,
    bytes: usize,
    session: S,
}

impl<S> ParkedConversation for ParkedResident<S> {
    fn live_ids(&self) -> &[i32] {
        &self.ids
    }
    fn live_images(&self) -> &[ConversationImageKey] {
        &[]
    }
    fn checkpoint_keys(&self) -> Vec<CheckpointKey<'_>> {
        Vec::new()
    }
    fn cvec(&self) -> bool {
        true
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeSource {
    Live,
    Parked,
}

/// The session a request continues from.
pub struct Resumed<S> {
    pub session: S,
    /// Committed tokens the session holds (all of them are reused).
    pub tokens: usize,
    pub source: ResumeSource,
}

pub struct ResidentConversations<S> {
    policy: ResidentPolicy,
    live: Option<ParkedResident<S>>,
    cache: ConversationCache<ParkedResident<S>>,
    events: Vec<String>,
}

fn as_ids(tokens: &[u32]) -> Option<Vec<i32>> {
    tokens.iter().map(|&t| i32::try_from(t).ok()).collect()
}

impl<S> ResidentConversations<S> {
    pub fn new(policy: ResidentPolicy) -> Self {
        let cache = ConversationCache::new(policy.budget_bytes, policy.slots);
        Self { policy, live: None, cache, events: Vec::new() }
    }

    pub fn policy(&self) -> ResidentPolicy {
        self.policy
    }
    pub fn parked(&self) -> usize {
        self.cache.size()
    }
    pub fn has_live(&self) -> bool {
        self.live.is_some()
    }
    pub fn cache(&self) -> &ConversationCache<ParkedResident<S>> {
        &self.cache
    }
    pub fn take_events(&mut self) -> Vec<String> {
        std::mem::take(&mut self.events)
    }

    /// Drop every session (unload, a rejected request, an unhealthy device).
    pub fn clear(&mut self) {
        self.live = None;
        self.cache = ConversationCache::new(self.policy.budget_bytes, self.policy.slots);
    }

    /// Park the live session if the policy allows; otherwise it is released.
    /// `held` is a session already taken out for the exchange.
    fn park_live(&mut self, held: usize) {
        let Some(live) = self.live.take() else { return };
        if !self.cache.enabled() {
            return;
        }
        // No checkpoint chain here, so nothing is superseded: the explicit
        // reservation is `make_room`'s oldest-first eviction.
        if !self.cache.make_room(live.bytes, held) {
            self.events
                .push(format!("conversation cache: skip parking ({} MiB exceeds available budget)", live.bytes >> 20));
            return;
        }
        let tokens = live.ids.len();
        let stored = self.cache.put(live, held).is_ok();
        self.events.push(format!(
            "conversation cache: {} {tokens} tokens; parked={} bytes={} evictions={}",
            if stored { "parked" } else { "skipped" },
            self.cache.size(),
            self.cache.bytes(),
            self.cache.evictions()
        ));
    }

    /// Choose the session a request for `prompt` continues from, removing it
    /// from the store, and park the outgoing live session when it is not the
    /// one continuing.
    ///
    /// `usable` is the actor's own admission of a candidate (same model
    /// handle, committed tokens a prefix, device state still validates); a
    /// candidate it rejects is dropped. The live candidate may reuse a prompt
    /// equal to its committed tokens; parked candidates keep the Original's
    /// rule that the last prompt token always starts the next window.
    pub fn take_for(&mut self, prompt: &[u32], mut usable: impl FnMut(&S) -> bool) -> Option<Resumed<S>> {
        let Some(ids) = as_ids(prompt) else {
            self.live = None;
            return None;
        };
        let live_len = self.usable_live_len(&ids, &mut usable);
        let best = self.cache.best(prompt, &[], true);
        let incoming = if best.tokens as usize > live_len { self.cache.take(best.index) } else { None };
        let incoming = self.usable_incoming(incoming, &mut usable);
        let swap = incoming.is_some() || live_len == 0;
        if swap {
            let held = incoming.as_ref().map_or(0, |p| p.bytes);
            self.park_live(held);
        }
        self.resumed(incoming, live_len)
    }

    /// Committed tokens of the live session when it is a prefix of `ids` and still usable, else 0 (an unusable
    /// live session is dropped).
    fn usable_live_len(&mut self, ids: &[i32], usable: &mut impl FnMut(&S) -> bool) -> usize {
        // Strict equality of every committed token; length may equal the prompt.
        let live_ok = self
            .live
            .as_ref()
            .is_some_and(|l| !l.ids.is_empty() && l.ids.len() <= ids.len() && ids[..l.ids.len()] == l.ids[..]);
        let mut live_len = if live_ok { self.live.as_ref().map_or(0, |l| l.ids.len()) } else { 0 };
        if live_ok
            && let Some(l) = &self.live
            && !usable(&l.session)
        {
            self.live = None;
            live_len = 0;
        }
        live_len
    }

    /// The parked candidate when the actor admits it; an unusable one is discarded with an event.
    fn usable_incoming(
        &mut self,
        incoming: Option<ParkedResident<S>>,
        usable: &mut impl FnMut(&S) -> bool,
    ) -> Option<ParkedResident<S>> {
        if let Some(p) = &incoming
            && !usable(&p.session)
        {
            self.events.push("conversation cache: discard unusable parked session".into());
            return None;
        }
        incoming
    }

    /// The session the request continues from: the restored parked one, else the live one.
    fn resumed(&mut self, incoming: Option<ParkedResident<S>>, live_len: usize) -> Option<Resumed<S>> {
        if let Some(p) = incoming {
            self.events.push(format!(
                "conversation cache: restored {} tokens; parked={} bytes={}",
                p.ids.len(),
                self.cache.size(),
                self.cache.bytes()
            ));
            return Some(Resumed { tokens: p.ids.len(), session: p.session, source: ResumeSource::Parked });
        }
        if live_len > 0 {
            let l = self.live.take()?;
            return Some(Resumed { tokens: l.ids.len(), session: l.session, source: ResumeSource::Live });
        }
        None
    }

    /// A completed request's session becomes the live continuation.
    pub fn publish(&mut self, committed: &[u32], session: S) {
        match as_ids(committed) {
            Some(ids) if !ids.is_empty() => {
                let bytes = self.policy.estimate(ids.len());
                self.live = Some(ParkedResident { ids, bytes, session });
            }
            _ => self.live = None,
        }
    }
}

#[cfg(test)]
mod tests;
