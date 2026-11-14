//! Starting the service, configuration of the prefill, memory estimates and accessors.

use super::{
    Client, Dispatch, MAX_ROWS, MemoryProbe, Model, ModelError, NpuPrefill, PrefillJob, PrefillSpan, ServiceConfig,
    State, Timings, par,
};

impl NpuPrefill {
    /// Start the service process and wait until its device is ready.
    pub fn start(config: &ServiceConfig, batch: usize) -> Result<Self, String> {
        let batch = batch.clamp(1, MAX_ROWS);
        let client = Client::start(config, batch)?;
        Ok(Self {
            client,
            batch,
            timings: Timings::default(),
            shadow: None,
            memory_probe: None,
            quantize_activations: false,
            dispatch: Dispatch::best(),
            shifts: std::collections::HashMap::new(),
        })
    }

    /// Compare every product with the same product on a second service (another device) and report the
    /// ones that differ (debugging).
    pub fn with_shadow(mut self, config: &ServiceConfig) -> Result<Self, String> {
        self.shadow = Some(Client::start(config, self.batch)?);
        Ok(self)
    }

    /// Round the activations through the CPU decoder's Q8_0 quantisation before the device sees them (the
    /// default feeds it the exact half-precision values: closer to the mathematical result, a little further
    /// from what the CPU decoder and llama.cpp compute).
    pub fn q8_activations(mut self) -> Self {
        self.quantize_activations = true;
        self
    }

    /// Run the CPU part of the NPU prefill (attention, activation, conversions) on at most `threads` threads (0: all
    /// cores; the default). The limit is process-wide. Leaving cores free matters when the GPU prefill runs at the
    /// same time, since its driver and weight-repacking threads need the CPU too.
    pub fn with_cpu_threads(self, threads: usize) -> Self {
        par::set_threads(threads);
        self
    }

    /// Admit an NPU prefill only while `probe` reports enough free memory for it (see
    /// [`NpuPrefill::estimate_bytes`]); otherwise the request is left to the CPU path.
    pub fn with_memory_probe(mut self, probe: MemoryProbe) -> Self {
        self.memory_probe = Some(probe);
        self
    }

    /// A conservative estimate of the memory a prefill of `tokens` tokens adds (the model's pages are shared
    /// with the service and already counted): the shared region, the expert-path float arrays of one batch (gate,
    /// up, activation, down, gathered inputs), the hidden states and caches of the whole prompt, the service's
    /// slots, and 512 MiB of headroom.
    pub fn estimate_bytes(&self, model: &Model, tokens: usize) -> u64 {
        let c = &model.config;
        let batch = self.batch.min(tokens);
        let entries = batch * c.n_expert_used;
        let arrays = 5 * entries * c.n_ff.max(c.n_embd) * 4;
        let hidden = tokens * c.n_embd * 4;
        let caches = 2 * tokens * c.kv_width() * 2;
        let slots = 256 << 20;
        (self.client.layout.total + arrays + hidden + caches + slots + (512 << 20)) as u64
    }

    pub fn device_name(&self) -> &str {
        self.client.device_name()
    }

    pub fn timings(&self) -> &Timings {
        &self.timings
    }

    /// As the [`PrefillAccelerator`] implementation, but returns the hidden state of every token.
    pub fn prefill_all_hidden(
        &mut self,
        model: &Model,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let job = PrefillJob {
            model,
            cache: state,
            span: PrefillSpan { tokens, pos0 },
            all_hidden: true,
        };
        Ok(self.prefill_part(job, &mut |_| true)?.expect("not cancelled"))
    }
}
