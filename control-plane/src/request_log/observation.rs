//! The handle through which handlers and the worker mark a request, the `observe` middleware that creates the record,
//! the building of the log line (outcome, token counts, rates) and the update of the request metrics at the end.

use super::{
    Arc, CURRENT, Done, ENDPOINTS, ERROR_CLASSES, HeaderValue, Instant, Live, Next, OUTCOMES, ObsHandle, Observe,
    Ordering, REQUEST_ID_HEADER, Record, ReqCtx, ReqIdentity, Request, RequestMetrics, Response, State, V,
    class_of_status, endpoint_index, session_tag,
};

impl ObsHandle {
    /// The request being served by the current task, if the `observe` middleware wrapped it.
    pub fn current() -> Self {
        Self(CURRENT.try_with(Arc::clone).ok())
    }

    /// The request's own clock (the one the gateway state holds); the system's when there is no record.
    pub fn now(&self) -> Instant {
        self.0.as_ref().map_or_else(Instant::now, |c| c.clock.now())
    }

    pub fn id(&self) -> Option<String> {
        self.0.as_ref().map(|c| c.id())
    }
    pub fn set_stream(&self, stream: bool) {
        if let Some(c) = &self.0 {
            c.set_stream(stream);
        }
    }
    pub fn engine_start(&self) {
        if let Some(c) = &self.0 {
            c.engine_start();
        }
    }
    pub fn first_token(&self) {
        if let Some(c) = &self.0 {
            c.first_token();
        }
    }
    pub fn done(&self, done: &Done, disconnected: bool) {
        if let Some(c) = &self.0 {
            c.done(done, disconnected);
        }
    }
    pub fn error(&self, message: &str) {
        if let Some(c) = &self.0 {
            c.error(message);
        }
    }
    pub fn engine_restarted(&self) {
        if let Some(c) = &self.0 {
            c.engine_restarted();
        }
    }
    pub fn finalize(&self) {
        if let Some(c) = &self.0 {
            c.finalize();
        }
    }
}

/// Outermost layer of the three generation routes: gives the request an id (and a response header carrying it),
/// reads the session header, and keeps the record for the handler. A rejection (status 4xx/5xx before the engine)
/// is recorded here.
pub async fn observe(State(observe): State<Observe>, request: Request, next: Next) -> Response {
    let endpoint = endpoint_index(request.uri().path());
    let identity = ReqIdentity {
        id: uuid::Uuid::new_v4().to_string(),
        endpoint,
        sid: session_tag(request.headers()),
        model: observe.model.clone(),
    };
    let ctx =
        Arc::new(ReqCtx::new(identity, Some(observe.memory.clone()), observe.clock.clone(), observe.metrics.clone()));
    let id = ctx.id();
    let mut response = CURRENT.scope(ctx.clone(), next.run(request)).await;
    ctx.set_http_status(response.status().as_u16());
    if let Ok(value) = HeaderValue::from_str(&id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    response
}

pub(super) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// Pushes a field unless its value is null.
macro_rules! put {
    ($fields:expr, $key:expr, $value:expr) => {{
        let value: V<'_> = $value;
        if !matches!(value, V::Null) {
            $fields.push(($key, value));
        }
    }};
}

/// Milliseconds from `from` to `to`, saturating.
fn ms_between(from: Instant, to: Instant) -> u64 {
    u64::try_from(to.saturating_duration_since(from).as_millis()).unwrap_or(u64::MAX)
}

/// Uncached prompt tokens per second between the engine taking the request and its first token.
fn prefill_rate(s: &Live) -> Option<f64> {
    match (&s.done, s.engine_start, s.first_token) {
        (Some(d), Some(start), Some(first)) => {
            let fresh = d.prompt_tokens.saturating_sub(d.cached_tokens);
            let secs = first.saturating_duration_since(start).as_secs_f64();
            (fresh > 0 && secs > 0.0).then(|| round1(fresh as f64 / secs))
        }
        _ => None,
    }
}

/// Generated tokens per second of decode time, for answers of more than one token.
fn decode_rate(s: &Live) -> Option<f64> {
    s.done
        .as_ref()
        .and_then(|d| (d.output_tokens > 1).then(|| crate::metrics::token_rate(d.output_tokens, d.decode_ms)).flatten())
        .map(round1)
}

/// The prompt, cached and output token counts, once the engine reported them.
fn token_counts(s: &Live) -> (Option<u64>, Option<u64>, Option<u64>) {
    match &s.done {
        Some(d) => (Some(d.prompt_tokens), Some(d.cached_tokens), Some(d.output_tokens)),
        None => (None, None, None),
    }
}

/// How the request ended.
fn outcome_of(s: &Live, http_failed: bool) -> &'static str {
    match (&s.done, &s.error) {
        (Some(d), _) if d.disconnected => "disconnect",
        (Some(d), _) => d.finish,
        (None, Some(_)) if s.engine_start.is_some() => "error",
        (None, Some(_)) => "rejected",
        (None, None) if http_failed => "rejected",
        (None, None) => "abandoned",
    }
}

/// The error class and the (clipped) text of the failure, when there was one.
fn error_of(s: &Live, http_failed: bool) -> (&'static str, Option<String>) {
    match (&s.error, http_failed) {
        (Some((class, text)), _) => (*class, Some(text.clone())),
        (None, true) => (class_of_status(s.http_status.unwrap_or(0)), None),
        _ => ("none", None),
    }
}

impl Record {
    pub(super) fn from_state(s: &Live, now: Instant) -> Record {
        let (prompt_tokens, cached_tokens, output_tokens) = token_counts(s);
        let http_failed = s.http_status.is_some_and(|c| c >= 400);
        let (error_class, error) = error_of(s, http_failed);
        Record {
            id: s.id.clone(),
            sid: s.sid.clone(),
            endpoint: s.endpoint,
            stream: s.stream,
            model: s.model.clone(),
            profile: s.profile.clone(),
            status: s.http_status,
            outcome: outcome_of(s, http_failed),
            prompt_tokens,
            cached_tokens,
            output_tokens,
            queue_ms: s.engine_start.map(|t| ms_between(s.admitted, t)),
            ttft_ms: s.first_token.map(|t| ms_between(s.admitted, t)),
            prefill_tps: prefill_rate(s),
            decode_tps: decode_rate(s),
            total_ms: ms_between(s.admitted, now),
            restart: s.restart,
            error_class,
            error,
            hardware: s.memory.as_ref().and_then(|m| m.brief()),
        }
    }

    /// The fields of the line, in order. A figure that was not measured is left out (a missing key means unknown),
    /// which also keeps the line short.
    pub fn fields(&self) -> Vec<leleka_obs::Field<'_>> {
        let mut f: Vec<leleka_obs::Field<'_>> = Vec::with_capacity(28);
        self.push_identity(&mut f);
        self.push_measures(&mut f);
        self.push_hardware(&mut f);
        f
    }

    /// The fields that name the request and how it ended.
    fn push_identity<'a>(&'a self, f: &mut Vec<leleka_obs::Field<'a>>) {
        put!(f, "rid", V::Str(&self.id));
        put!(f, "sid", self.sid.as_deref().into());
        put!(f, "ep", V::Str(ENDPOINTS[self.endpoint]));
        put!(f, "stream", self.stream.into());
        put!(f, "model", self.model.as_deref().into());
        put!(f, "prof", self.profile.as_deref().into());
        put!(f, "http", self.status.map(u64::from).into());
        put!(f, "fin", V::Str(self.outcome));
    }

    /// The token counts, timings, rates and the error.
    fn push_measures<'a>(&'a self, f: &mut Vec<leleka_obs::Field<'a>>) {
        put!(f, "ptok", self.prompt_tokens.into());
        put!(f, "ctok", self.cached_tokens.into());
        put!(f, "otok", self.output_tokens.into());
        put!(f, "q_ms", self.queue_ms.into());
        put!(f, "ttft_ms", self.ttft_ms.into());
        put!(f, "pf_tps", self.prefill_tps.into());
        put!(f, "dec_tps", self.decode_tps.into());
        put!(f, "ms", V::UInt(self.total_ms));
        put!(f, "restart", V::Bool(self.restart));
        put!(f, "err", V::Str(self.error_class));
        put!(f, "err_msg", self.error.as_deref().into());
    }

    /// The hardware brief taken when the request ended.
    fn push_hardware<'a>(&'a self, f: &mut Vec<leleka_obs::Field<'a>>) {
        if let Some(h) = &self.hardware {
            put!(f, "gpu_mhz", h.sm_clock_mhz.into());
            put!(f, "gpu_c", h.temp_c.into());
            put!(f, "thr", h.throttle.into());
            put!(f, "mem", h.gate.as_deref().into());
            put!(f, "ram_free_mb", h.ram_available_mib.into());
        }
    }

    pub(super) fn publish(&self, metrics: &RequestMetrics) {
        metrics.observe(self);
        leleka_obs::record("api", "request", &self.fields());
    }
}

impl RequestMetrics {
    pub(super) fn observe(&self, r: &Record) {
        // The status page sees the same moment the line is written: numbers and fixed words only.
        self.rows.push(super::rows::row_of(r));
        let outcome = OUTCOMES.iter().position(|o| *o == r.outcome).unwrap_or(OUTCOMES.len() - 1);
        self.requests[r.endpoint * OUTCOMES.len() + outcome].fetch_add(1, Ordering::Relaxed);
        if r.error_class != "none" {
            let class = ERROR_CLASSES.iter().position(|c| *c == r.error_class).unwrap_or(ERROR_CLASSES.len() - 1);
            self.errors[class].fetch_add(1, Ordering::Relaxed);
        }
        if r.restart {
            self.restarts.fetch_add(1, Ordering::Relaxed);
        }
        self.observe_timings(r);
    }

    /// The latency, size and throughput histograms of one finished request.
    fn observe_timings(&self, r: &Record) {
        self.duration.observe(r.total_ms as f64 / 1000.0);
        if let Some(q) = r.queue_ms {
            self.queue.observe(q as f64 / 1000.0);
        }
        if let Some(t) = r.ttft_ms {
            self.ttft.observe(t as f64 / 1000.0);
        }
        if let Some(p) = r.prompt_tokens {
            self.prompt_tokens.observe(p as f64);
        }
        if let Some(o) = r.output_tokens {
            self.output_tokens.observe(o as f64);
        }
        if let Some(v) = r.decode_tps {
            self.decode_tps.observe(v);
        }
        if let Some(v) = r.prefill_tps {
            self.prefill_tps.observe(v);
        }
    }
}

impl RequestMetrics {
    /// The worker lost the engine (a structured warning is logged; the count feeds `leleka_engine_lost_total`).
    pub fn note_engine_lost(&self, reason: &str) {
        self.engine_lost.fetch_add(1, Ordering::Relaxed);
        leleka_obs::warn("api", "engine_lost", &[("reason", reason.into())]);
    }
}
