//! The request metrics in the Prometheus text format (requests by endpoint and outcome, errors by class, engine lost,
//! attached and restart counters, time and token histograms) and the note that a worker attached to a loaded engine.

use super::{ENDPOINTS, ERROR_CLASSES, OUTCOMES, Ordering, RequestMetrics};
use std::fmt::Write as _;

impl RequestMetrics {
    /// The worker attached to a loaded engine (at start and after every restart).
    pub fn note_engine_attached(&self) {
        let n = self.engine_attached.fetch_add(1, Ordering::Relaxed) + 1;
        leleka_obs::emit_always(leleka_obs::Level::Info, "api", "engine_attached", &[("attaches", n.into())]);
    }

    /// Append the request metrics in the Prometheus text format.
    pub fn render_prometheus(&self, out: &mut String) {
        self.render_requests(out);
        self.render_errors(out);
        self.render_engine_counters(out);
        self.render_histograms(out);
    }

    /// `leleka_requests_total` by endpoint and outcome (a zero line when there is none).
    fn render_requests(&self, out: &mut String) {
        let reg = self;
        leleka_obs::hist::header(
            "leleka_requests_total",
            "Generation requests by endpoint and how they ended.",
            "counter",
            out,
        );
        let mut any = false;
        for (e, endpoint) in ENDPOINTS.iter().enumerate() {
            for (o, outcome) in OUTCOMES.iter().enumerate() {
                let n = reg.requests[e * OUTCOMES.len() + o].load(Ordering::Relaxed);
                if n > 0 {
                    any = true;
                    let _ = writeln!(out, "leleka_requests_total{{endpoint=\"{endpoint}\",outcome=\"{outcome}\"}} {n}");
                }
            }
        }
        if !any {
            let _ = writeln!(out, "leleka_requests_total{{endpoint=\"responses\",outcome=\"stop\"}} 0");
        }
    }

    /// `leleka_request_errors_total` by error class.
    fn render_errors(&self, out: &mut String) {
        let reg = self;
        leleka_obs::hist::header(
            "leleka_request_errors_total",
            "Failed or rejected requests by error class.",
            "counter",
            out,
        );
        for (c, class) in ERROR_CLASSES.iter().enumerate().skip(1) {
            let n = reg.errors[c].load(Ordering::Relaxed);
            let _ = writeln!(out, "leleka_request_errors_total{{class=\"{class}\"}} {n}");
        }
    }

    /// The engine lost, attached and restart-request counters.
    fn render_engine_counters(&self, out: &mut String) {
        let reg = self;
        let counters = [
            (
                "leleka_engine_lost_total",
                "Times the API lost the engine (it restarted, hung or stopped answering).",
                &reg.engine_lost,
            ),
            (
                "leleka_engine_attached_total",
                "Times the API attached to a loaded engine (the first start counts).",
                &reg.engine_attached,
            ),
            ("leleka_requests_engine_restart_total", "Requests during which the engine was lost.", &reg.restarts),
        ];
        for (name, help, value) in counters {
            leleka_obs::hist::header(name, help, "counter", out);
            let _ = writeln!(out, "{name} {}", value.load(Ordering::Relaxed));
        }
    }

    /// The time, token and rate histograms of the requests.
    fn render_histograms(&self, out: &mut String) {
        self.render_time_histograms(out);
        self.render_size_histograms(out);
    }

    /// The time histograms: first token, duration and queue wait.
    fn render_time_histograms(&self, out: &mut String) {
        let reg = self;
        reg.ttft.render("leleka_request_ttft_seconds", "Time from arrival to the first generated token.", out);
        reg.duration.render("leleka_request_duration_seconds", "Time from arrival to the end of the request.", out);
        reg.queue.render("leleka_request_queue_wait_seconds", "Time a request waited before the engine took it.", out);
    }

    /// The token-count and token-rate histograms.
    fn render_size_histograms(&self, out: &mut String) {
        let reg = self;
        reg.prompt_tokens.render("leleka_request_prompt_tokens", "Prompt tokens per request.", out);
        reg.output_tokens.render("leleka_request_output_tokens", "Output tokens per request.", out);
        reg.decode_tps.render("leleka_request_decode_tokens_per_second", "Decode rate per request.", out);
        reg.prefill_tps.render(
            "leleka_request_prefill_tokens_per_second",
            "Prefill rate per request (uncached prompt tokens).",
            out,
        );
    }
}
