//! A `WindowOps` that records every call as one line of text, and fails at the first call whose name is `fail_at`.

use crate::original_verify::window_record::{ExpertTier, HcHalf, Projection, QuantSource, Rows, WindowOps};
use crate::{Error, Result};

#[derive(Default)]
pub(super) struct Trace {
    pub(super) log: Vec<String>,
    pub(super) fail_at: Option<String>,
}
impl Trace {
    fn record_call(&mut self, s: String) -> Result<()> {
        let fail = self.fail_at.as_deref().is_some_and(|f| s.split_whitespace().next() == Some(f));
        self.log.push(s);
        if fail { Err(Error::InvalidDriverValue("trace")) } else { Ok(()) }
    }
}
fn rows_label(rows: Rows) -> String {
    format!("{}..{}g{}", rows.begin, rows.end, rows.group)
}
impl WindowOps for Trace {
    fn embed(&mut self) -> Result<()> {
        self.record_call("embed".into())
    }
    fn layers(&self) -> usize {
        48
    }
    fn stamp(&mut self, l: usize, s: usize) -> Result<()> {
        self.record_call(format!("stamp {l}.{s}"))
    }
    fn ple_layer1(&mut self, x: Rows) -> Result<()> {
        self.record_call(format!("ple {}", rows_label(x)))
    }
    fn hc_read(&mut self, l: usize, h: HcHalf, a: bool, x: Rows) -> Result<()> {
        self.record_call(format!("hc {l} {:?} apply={a} {}", h, rows_label(x)))
    }
    fn quantize_q8_1(&mut self, l: usize, s: QuantSource, x: Rows) -> Result<()> {
        self.record_call(format!("quant {l} {s:?} {}", rows_label(x)))
    }
    fn mmvq(&mut self, l: usize, p: Projection, x: Rows) -> Result<()> {
        self.record_call(format!("mmvq {l} {p:?} {}", rows_label(x)))
    }
    fn gdn_conv(&mut self, g: usize, x: Rows) -> Result<()> {
        self.record_call(format!("conv g{g} {}", rows_label(x)))
    }
    fn gdn_alpha_beta(&mut self, g: usize, x: Rows) -> Result<()> {
        self.record_call(format!("ab g{g} {}", rows_label(x)))
    }
    fn gdn_recurrence(&mut self, g: usize, x: Rows) -> Result<()> {
        self.record_call(format!("rec g{g} {}", rows_label(x)))
    }
    fn qsa_index_k(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.record_call(format!("idxk q{q} {} b={b}", rows_label(x)))
    }
    fn qsa_k_norm_rope(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.record_call(format!("knr q{q} {} b={b}", rows_label(x)))
    }
    fn qsa_tail_snapshot(&mut self, q: usize) -> Result<()> {
        self.record_call(format!("tail q{q}"))
    }
    fn qsa_kv_append(&mut self, q: usize, x: Rows) -> Result<()> {
        self.record_call(format!("kv q{q} {}", rows_label(x)))
    }
    fn qsa_indexer_append(&mut self, q: usize, x: Rows) -> Result<()> {
        self.record_call(format!("iapp q{q} {}", rows_label(x)))
    }
    fn qsa_q_path(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.record_call(format!("qpath q{q} {} b={b}", rows_label(x)))
    }
    fn qsa_index_q_path(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.record_call(format!("iqpath q{q} {} b={b}", rows_label(x)))
    }
    fn qsa_block_scores_topk(&mut self, q: usize, x: Rows) -> Result<()> {
        self.record_call(format!("scores q{q} {}", rows_label(x)))
    }
    fn qsa_kv_resolve(&mut self, q: usize, x: Rows) -> Result<()> {
        self.record_call(format!("resolve q{q} {}", rows_label(x)))
    }
    fn qsa_decode_attention(&mut self, q: usize, x: Rows) -> Result<()> {
        self.record_call(format!("attn q{q} {}", rows_label(x)))
    }
    fn qsa_gate(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.record_call(format!("gate q{q} {} b={b}", rows_label(x)))
    }
    fn router(&mut self, l: usize, x: Rows, b: bool) -> Result<()> {
        self.record_call(format!("router {l} {} b={b}", rows_label(x)))
    }
    fn doorbell(&mut self, x: Rows) -> Result<()> {
        self.record_call(format!("doorbell {}", rows_label(x)))
    }
    fn shared_expert(&mut self, l: usize, x: Rows, b: bool) -> Result<()> {
        self.record_call(format!("shared {l} {} b={b}", rows_label(x)))
    }
    fn quantize_expert_input(&mut self, l: usize, x: Rows) -> Result<()> {
        self.record_call(format!("xq {l} {}", rows_label(x)))
    }
    fn wait_plan(&mut self, ring: u32, x: Rows) -> Result<()> {
        self.record_call(format!("waitA {ring} {}", rows_label(x)))
    }
    fn expert_groups(&mut self, l: usize, x: Rows, t: ExpertTier) -> Result<()> {
        self.record_call(format!("experts {l} {t:?} {}", rows_label(x)))
    }
    fn wait_copies(&mut self, ring: u32) -> Result<()> {
        self.record_call(format!("waitB {ring}"))
    }
    fn pcie_stage(&mut self, l: usize, x: Rows) -> Result<()> {
        self.record_call(format!("stage {l} {}", rows_label(x)))
    }
    fn wait_cpu(&mut self, ring: u32) -> Result<()> {
        self.record_call(format!("waitM {ring}"))
    }
    fn copy_cpu_rows(&mut self, x: Rows, only: bool) -> Result<()> {
        self.record_call(format!("cpurows {} only={only}", rows_label(x)))
    }
    fn hit_add(&mut self, x: Rows) -> Result<()> {
        self.record_call(format!("hitadd {}", rows_label(x)))
    }
    fn combine(&mut self, l: usize, x: Rows, b: bool) -> Result<()> {
        self.record_call(format!("combine {l} {} b={b}", rows_label(x)))
    }
    fn final_write(&mut self, x: Rows) -> Result<()> {
        self.record_call(format!("final {}", rows_label(x)))
    }
    fn head(&mut self, t: usize) -> Result<()> {
        self.record_call(format!("head {t}"))
    }
}
