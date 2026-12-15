//! claude/chain-kernels: switches and the sealed asset of the latency-hoisted chain kernels (`chain_window.cu`).
//!
//! Every kernel of `chain_window.ptx` replaces one kernel (or kernel pair) of the Original-literal verify window and
//! computes every output with the same operations in the same order (bit-identical; probed model-free by
//! `tools/chain-probe/chain_probe.cpp`). They are OFF unless selected, so the default window is the Original's:
//!
//! * `LELEKA_CHAIN=all` (or `1`, `on`) turns every group on except `qsa` (measured slower, section 6);
//!   a comma list (`glue,ab,gr,qsa`) selects some; `LELEKA_CHAIN_<GROUP>=0|1` overrides one
//!   group (`GLUE`, `AB`, `GR`, `QSA`, `TINY`, `HEAD`, `MTP`).
//! * With neither `LELEKA_CHAIN` nor `LELEKA_CHAIN_GR` set, the served model's `decode.chain_gr` decides `gr` on a
//!   12.x card (Qwen4: on, Flash-Next: off).
//! * `glue`: plan copy (`wait flag A` + `copy_i32_from_mapped` in one launch), CPU-row copy, doorbell publish.
//! * `ab`: GDN alpha/beta gates with the weight loads hoisted.
//! * `gr`: hyper-connection read: norm with the R' values kept in registers, up projection with all loads hoisted.
//! * `qsa`: decode attention chunk with the key/value loads of a round issued together.
//! * `head`: the greedy argmax (and the MTP draft's top-probability sum) with the logit loads of a round issued
//!   together.
//! * `mtp`: the MTP draft chain step: staged hyper-connection read, the load-hoisted attention chunk, a merge over
//!   the used chunks only (with `head`: the load-hoisted greedy argmax and top-probability sum).
//! * `tiny`: dead `to_bf16` of the shared expert dropped, sigmoid + row scale and swiglu + q8_1 quantization fused.
use super::kernels::AssetSpec;

pub(crate) const E_COPY_I32: &str = "chain_copy_i32_from_mapped_kernel";
pub(crate) const E_WAIT_COPY_I32: &str = "chain_wait_copy_i32_kernel";
pub(crate) const E_COPY_ROWS: &str = "chain_copy_rows_from_mapped_kernel";
pub(crate) const E_DOORBELL: &str = "chain_doorbell_publish_kernel";
pub(crate) const E_GDN_AB: &str = "chain_gdn_ab_multi_kernel";
pub(crate) const E_GR_SPLIT: &str = "chain_gr_split";
pub(crate) const E_GR_UP16: &str = "chain_gr_up16";
pub(crate) const E_GR_UP8: &str = "chain_gr_up8";
pub(crate) const E_GR_DOWN_NB2: &str = "chain_gr_down_w8_nb2";
pub(crate) const E_GR_DOWN_NB3: &str = "chain_gr_down_w8_nb3";
pub(crate) const E_GR_DOWN_T2W8: &str = "chain_gr_down_t2w8_nb4";
pub(crate) const E_QSA_CHUNK: &str = "chain_qsa_decode_chunk";
pub(crate) const E_SWIGLU_QUANT: &str = "chain_swiglu_quant_kernel";
pub(crate) const E_SCALE_SIGMOID: &str = "chain_scale_rows_sigmoid_kernel";
pub(crate) const E_SAMPLER_GREEDY: &str = "chain_sampler_greedy_kernel";
pub(crate) const E_ROW_TOP_PROB: &str = "chain_row_top_prob_kernel";
pub(crate) const E_QSA_MERGE_N: &str = "chain_qsa_decode_merge_n";

/// Sealed by `scripts/gpu-bringup/seal_pins.py` (extra-seal-plan.json, group chain-window).
pub(crate) static CHAIN: AssetSpec = AssetSpec {
    name: "chain_window.ptx",
    ptx: concat!(include_str!("../chain_window.ptx"), "\0").as_bytes(),
    sha: [
        163, 171, 220, 65, 134, 182, 109, 81, 168, 12, 142, 245, 47, 99, 111, 24, 147, 162, 19, 107, 136, 124, 214, 84,
        135, 134, 254, 162, 121, 239, 113, 186,
    ],
    entries: &[
        E_COPY_I32,
        E_WAIT_COPY_I32,
        E_COPY_ROWS,
        E_DOORBELL,
        E_GDN_AB,
        E_GR_SPLIT,
        E_GR_UP16,
        E_GR_UP8,
        E_GR_DOWN_NB2,
        E_GR_DOWN_NB3,
        E_GR_DOWN_T2W8,
        E_QSA_CHUNK,
        E_SWIGLU_QUANT,
        E_SCALE_SIGMOID,
        E_SAMPLER_GREEDY,
        E_ROW_TOP_PROB,
        E_QSA_MERGE_N,
    ],
    unsealed: "Original verifier asset unsealed: chain_window.ptx (latency-hoisted chain kernels)",
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChainFlags {
    pub glue: bool,
    pub ab: bool,
    pub gr: bool,
    pub qsa: bool,
    pub tiny: bool,
    pub head: bool,
    pub mtp: bool,
}
impl ChainFlags {
    pub(crate) fn any(&self) -> bool {
        self.glue || self.ab || self.gr || self.qsa || self.tiny || self.head || self.mtp
    }
    /// Parse the master switch and the per-group overrides from an environment lookup.
    pub(crate) fn parse(get: impl Fn(&str) -> Option<String>) -> Self {
        let master = get("LELEKA_CHAIN").unwrap_or_default().to_ascii_lowercase();
        let all = matches!(master.as_str(), "all" | "1" | "on" | "yes" | "true");
        let listed = |name: &str| master.split(',').any(|p| p.trim() == name);
        let one = |name: &str, var: &str| match get(var).as_deref() {
            Some("0") | Some("off") | Some("no") => false,
            Some("1") | Some("on") | Some("yes") => true,
            _ => all || listed(name),
        };
        Self {
            glue: one("glue", "LELEKA_CHAIN_GLUE"),
            ab: one("ab", "LELEKA_CHAIN_AB"),
            gr: one("gr", "LELEKA_CHAIN_GR"),
            // `all` leaves `qsa` out: the load-hoisted chunk measured slower than the Original's (30.2 against
            // 29.0 us at 4 rows, job 9c1b)
            qsa: match get("LELEKA_CHAIN_QSA").as_deref() {
                Some("1") | Some("on") | Some("yes") => true,
                Some("0") | Some("off") | Some("no") => false,
                _ => listed("qsa"),
            },
            tiny: one("tiny", "LELEKA_CHAIN_TINY"),
            head: one("head", "LELEKA_CHAIN_HEAD"),
            mtp: one("mtp", "LELEKA_CHAIN_MTP"),
        }
    }
}

/// The switches, read once per process (they decide which kernels a window graph records).
pub(crate) fn flags() -> ChainFlags {
    #[cfg(test)]
    if let Some(f) = TEST_FLAGS.with(|c| c.get()) {
        return f;
    }
    let mut flags = crate::settings::CHAIN_FLAGS.get();
    if crate::settings::CHAIN_GR_LEFT_TO_MODEL.get() {
        flags.gr = model_chain_gr();
    }
    flags
}

/// The switches as the process environment sets them (what `settings::CHAIN_FLAGS` caches).
pub(crate) fn flags_from_environment() -> ChainFlags {
    ChainFlags::parse(|k| crate::settings::var(k).ok())
}

/// Neither `LELEKA_CHAIN` nor `LELEKA_CHAIN_GR` is set: the served model's profile decides the `gr` group.
pub(crate) fn gr_left_to_model_from_environment() -> bool {
    gr_left_to_model(|k| crate::settings::var(k).ok())
}
fn gr_left_to_model(get: impl Fn(&str) -> Option<String>) -> bool {
    get("LELEKA_CHAIN").is_none() && get("LELEKA_CHAIN_GR").is_none()
}

/// The `gr` group the served model asks for (`KernelSet::decode.chain_gr`), taken on a 12.x card only.
fn model_chain_gr() -> bool {
    crate::arch_ptx::active_kernel_set().decode.chain_gr && crate::arch_ptx::current_device_is_12x()
}

#[cfg(test)]
thread_local! {
    static TEST_FLAGS: std::cell::Cell<Option<ChainFlags>> = const { std::cell::Cell::new(None) };
}
/// Test-only: run `f` with the switches forced on this thread.
#[cfg(test)]
pub(crate) fn with_flags<R>(flags: ChainFlags, f: impl FnOnce() -> R) -> R {
    let old = TEST_FLAGS.with(|c| c.replace(Some(flags)));
    let r = f();
    TEST_FLAGS.with(|c| c.set(old));
    r
}

/// The hyper-connection up projection with 8 columns per block (320 blocks, 5.7 us at 4 rows against 7.7 us for 16
/// columns and 8.9 us for the Original's, job 9c1); `LELEKA_CHAIN_UP8=0` selects the 16-column shape.
pub(crate) fn up8() -> bool {
    crate::settings::CHAIN_UP8.get()
}

/// The hyper-connection down projection tiled over rows AND tokens (8 rows x 2 tokens per block, `ceil(T / 2)` x 41
/// blocks, four tile buffers of two tokens): 9.7 / 11.3 / 15.0 us at 4 / 6 / 8 rows against 16.6 / 19.7 / 29.9 us for
/// the 8-row x all-tokens shape (job p33); same arithmetic per (row, token), so bit-identical. `LELEKA_CHAIN_DOWN=w8`
/// selects the previous shape (the A arm of the paired A/B).
pub(crate) fn down_tiled() -> bool {
    match DOWN_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    crate::settings::CHAIN_DOWN.get()
}

/// Per-arm override of the down-projection shape for paired A/B arms inside one process (-1: none, 0: the 8-row x
/// all-tokens kernels, 1: tiled); read when a window graph is recorded (every request records its own).
static DOWN_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
pub fn set_down_override(value: i8) {
    DOWN_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}

/// The chain asset when any group is on (the window preloads it before capture).
pub(crate) fn assets() -> Vec<&'static AssetSpec> {
    if flags().any() { vec![&CHAIN] } else { Vec::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    #[test]
    fn the_chain_asset_is_sealed_and_exports_every_entry() {
        CHAIN.assert_sealed_and_fail_closed();
        assert!(CHAIN.sealed().is_ok());
        assert_eq!(CHAIN.entries.len(), 17);
    }

    #[test]
    fn the_model_decides_the_gr_group_only_when_no_chain_variable_is_set() {
        assert!(gr_left_to_model(env(&[])));
        assert!(gr_left_to_model(env(&[("LELEKA_CHAIN_GLUE", "1")])));
        // an explicit choice wins either way, `0` included
        assert!(!gr_left_to_model(env(&[("LELEKA_CHAIN", "glue")])));
        assert!(!gr_left_to_model(env(&[("LELEKA_CHAIN_GR", "0")])));
        assert!(!gr_left_to_model(env(&[("LELEKA_CHAIN", "")])));
    }

    #[test]
    fn off_by_default_and_the_master_switch_selects_groups() {
        assert_eq!(ChainFlags::parse(env(&[])), ChainFlags::default());
        assert!(!ChainFlags::parse(env(&[])).any());
        let all = ChainFlags::parse(env(&[("LELEKA_CHAIN", "all")]));
        assert_eq!(all, ChainFlags { glue: true, ab: true, gr: true, qsa: false, tiny: true, head: true, mtp: true });
        let some = ChainFlags::parse(env(&[("LELEKA_CHAIN", "glue, qsa")]));
        assert_eq!(
            some,
            ChainFlags { glue: true, ab: false, gr: false, qsa: true, tiny: false, head: false, mtp: false }
        );
    }

    #[test]
    fn a_group_variable_overrides_the_master_switch() {
        let f = ChainFlags::parse(env(&[("LELEKA_CHAIN", "all"), ("LELEKA_CHAIN_GR", "0")]));
        assert_eq!(f, ChainFlags { glue: true, ab: true, gr: false, qsa: false, tiny: true, head: true, mtp: true });
        let g = ChainFlags::parse(env(&[("LELEKA_CHAIN_AB", "1")]));
        assert_eq!(
            g,
            ChainFlags { glue: false, ab: true, gr: false, qsa: false, tiny: false, head: false, mtp: false }
        );
    }
    // ---- q8_1 division flavour of the SwiGLU + quantize fusion (upstream 7d1016f3). `chain_swiglu_quant_kernel`
    // replaces the pair `swiglu_entries_kernel` + `quantize_q8_1_kernel` of mtp_original_full_head_iq (the window's
    // routed-expert path, moe.rs). A fused producer and the kernels it replaces must divide the same way:
    // `div.rn.f32` (IEEE) against `div.approx.ftz.f32` / `div.full.f32` (`--use_fast_math`) gives a different q8_1
    // code at about one element in 10^6. These tests read the sealed PTX text on the CPU.

    /// The body of the one `.entry` whose mangled or plain name contains `name`.
    fn entry_body<'t>(ptx: &'t str, name: &str) -> &'t str {
        let mut found = None;
        let mut from = 0;
        while let Some(at) = ptx[from..].find(".entry ") {
            let start = from + at;
            let header_end = ptx[start..].find('(').map_or(ptx.len(), |e| start + e);
            let end = ptx[start..]
                .find(
                    "
}
",
                )
                .map_or(ptx.len(), |e| start + e);
            if ptx[start..header_end].contains(name) {
                assert!(found.is_none(), "two entries match {name}");
                found = Some(&ptx[start..end]);
            }
            from = end;
        }
        found.unwrap_or_else(|| panic!("no entry {name}"))
    }

    /// Opcode (with its modifiers) -> count, over the instructions that decide a q8_1 code: float arithmetic,
    /// rounding, conversions, comparisons and warp shuffles. Loads, stores, address arithmetic and branches differ
    /// between a fused and a split producer.
    fn numeric_ops(body: &str) -> std::collections::BTreeMap<String, usize> {
        let mut ops = std::collections::BTreeMap::new();
        for line in body.lines() {
            let line = line.trim();
            let line =
                if line.starts_with('@') { line.split_once(' ').map_or("", |(_, rest)| rest.trim()) } else { line };
            let Some(op) = line.split_whitespace().next() else { continue };
            let op = op.trim_end_matches(';');
            let memory = op.starts_with("ld.") || op.starts_with("st.") || op.starts_with("mov.");
            let numeric = (!memory && op.contains(".f32"))
                || op.starts_with("cvt.rz")
                || op.starts_with("cvt.rn")
                || op.starts_with("shfl.");
            if numeric {
                *ops.entry(op.to_owned()).or_insert(0) += 1;
            }
        }
        ops
    }

    fn sum(
        a: std::collections::BTreeMap<String, usize>,
        b: std::collections::BTreeMap<String, usize>,
    ) -> std::collections::BTreeMap<String, usize> {
        let mut out = a;
        for (k, v) in b {
            *out.entry(k).or_insert(0) += v;
        }
        out
    }

    fn parity_of(chain: &str, reference: &str) {
        let fused = numeric_ops(entry_body(chain, "chain_swiglu_quant_kernel"));
        let swiglu = numeric_ops(entry_body(reference, "swiglu_entries_kernel"));
        let quantize = numeric_ops(entry_body(reference, "quantize_q8_1_kernel"));
        // IEEE division everywhere: swiglu (g / (1 + e^-g)), the block scale (amax / 127), the code (x / d)
        assert_eq!(fused.get("div.rn.f32"), Some(&3), "{fused:?}");
        assert!(fused.keys().all(|k| !k.starts_with("div.") || k == "div.rn.f32"), "{fused:?}");
        assert!(
            fused.keys().all(|k| !k.contains(".ftz") && !k.contains("approx") || k == "ex2.approx.f32"),
            "{fused:?}"
        );
        // the fused kernel executes exactly the numeric instructions of the pair it replaces, flavour for flavour
        assert_eq!(fused, sum(swiglu, quantize));
    }

    #[test]
    fn the_swiglu_quant_fusion_divides_like_the_pair_it_replaces() {
        parity_of(
            include_str!("../chain_window.ptx"),
            &String::from_utf8_lossy(include_bytes!("../mtp_original_full_head_iq.ptx")),
        );
    }

    #[test]
    fn the_swiglu_quant_fusion_divides_like_the_pair_it_replaces_on_the_sm86_seal() {
        parity_of(
            include_str!("../../ptx-sm86/chain_window.ptx"),
            &String::from_utf8_lossy(include_bytes!("../../ptx-sm86/mtp_original_full_head_iq.ptx")),
        );
    }

    #[test]
    fn the_parity_check_flags_a_fast_math_quantizer() {
        // the fast-math quantizer copy (native_head_iq, `--use_fast_math`) is a different flavour: this check must
        // tell them apart
        let fast = numeric_ops(entry_body(
            &String::from_utf8_lossy(include_bytes!("../native_head_iq.ptx")),
            "quantize_q8_1_kernel",
        ));
        assert!(fast.contains_key("div.approx.ftz.f32"), "{fast:?}");
        let precise = numeric_ops(entry_body(
            &String::from_utf8_lossy(include_bytes!("../mtp_original_full_head_iq.ptx")),
            "quantize_q8_1_kernel",
        ));
        assert!(precise.contains_key("div.rn.f32") && !precise.contains_key("div.approx.ftz.f32"));
        assert_ne!(fast, precise);
    }
}
