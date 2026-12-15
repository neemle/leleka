//! Tests of the whole window recorder with a fake WindowOps and weights: the planned launch order for every window
//! size and group, with submodules for the fused GR down, QSA prelude, head chain and combine switches.

use super::super::kernels::{LayoutMap, test_geometry};
use super::super::moe::MoeLayerAddrs;
use super::super::proj::NativeWeight;
use super::super::qsa::fused_prelude::{IndexImage, IndexRope};
use super::super::qsa::{OriginalVerifyQsaKvBinding, QsaWeightAddrs, RopeCorrectionRange};
use super::super::window_plan::WINDOW_LAYERS;
use super::super::window_record::{WindowOps, record_window};
use super::*;

const BASE: u64 = 0x7000_0000_0000;

/// Synthetic weights: every layer's operands get distinct, 256-aligned addresses.
struct Fake {
    formats: OriginalVerifyExpertFormats,
    ple: bool,
    /// ggml type of the sparse-attention K and V weights.
    kv_type: u32,
}
fn w(a: u64) -> NativeWeight {
    NativeWeight { ty: 14, data: a }
}
fn fake_qsa_weights(b: u64) -> QsaWeightAddrs {
    QsaWeightAddrs {
        q_norm: b,
        k_norm: b + 0x1_0000,
        index_q_norm: b + 0x2_0000,
        index_k_proj: b + 0x100_0000,
        index_q_proj: b + 0x200_0000,
    }
}

fn fake_qsa_kv(b: u64) -> OriginalVerifyQsaKvBinding {
    OriginalVerifyQsaKvBinding {
        resident: [b + 0x1000_0000, b + 0x1100_0000, b + 0x1200_0000, b + 0x1210_0000],
        table: b + 0x1300_0000,
        host: [b + 0x2000_0000, b + 0x2100_0000, b + 0x2200_0000, b + 0x2210_0000],
        resolver: [
            b + 0x1300_0000,
            b + 0x1310_0000,
            b + 0x1320_0000,
            b + 0x1330_0000,
            b + 0x1340_0000,
            b + 0x1350_0000,
            b + 0x1360_0000,
        ],
        slots: 8192,
        pooled: b + 0x1400_0000,
        pooled_bytes: 1026 * 512,
        dead: b + 0x1410_0000,
        dead_bytes: 512,
    }
}

/// The retained index image of QSA layer `q` (distinct addresses, analytic RoPE).
fn fake_index_image(q: usize) -> IndexImage {
    let b = 0x70_0000_0000u64 + q as u64 * 0x1000_0000;
    let rope = IndexRope {
        theta_scale: 0.75,
        freq_scale: 1.0,
        corr_low: 0.0,
        corr_high: 0.0,
        ext_factor: 0.0,
        magnitude: 1.0,
    };
    let (tail, dead, pooled, block_pos, gamma) = (b, b + 0x1000, b + 0x2000, b + 0x3000, b + 0x4000);
    IndexImage { tail, dead, pooled, block_pos, gamma, positions: 0, rope }
}

impl WindowWeights for Fake {
    fn gdn_projections(&self, g: usize) -> Result<GdnProjectionAddrs> {
        let b = 0x10_0000_0000u64 + g as u64 * 0x1000_0000;
        Ok(GdnProjectionAddrs {
            qkv: w(b),
            gate: NativeWeight { ty: 8, data: b + 0x100_0000 },
            out: NativeWeight { ty: 12, data: b + 0x200_0000 },
        })
    }
    fn qsa_projections(&self, q: usize) -> Result<QsaProjectionAddrs> {
        let b = 0x20_0000_0000u64 + q as u64 * 0x1000_0000;
        let ty = self.kv_type;
        Ok(QsaProjectionAddrs {
            k: NativeWeight { ty, data: b },
            v: NativeWeight { ty, data: b + 0x100_0000 },
            q: w(b + 0x200_0000),
            out: w(b + 0x300_0000),
        })
    }
    fn hc(&self, layer: usize, half: HcHalf) -> Result<HcAddrs> {
        let b = 0x30_0000_0000u64 + layer as u64 * 0x1_0000_0000 + if half == HcHalf::Ffn { 0x8000_0000 } else { 0 };
        Ok(HcAddrs { norm: b, down: b + 0x100_0000, up: b + 0x200_0000, inject: b + 0x300_0000 })
    }
    fn head(&self) -> Result<HeadAddrs> {
        Ok(HeadAddrs { norm: 0x3f_0000_0000, down: 0x3f_0100_0000, up: 0x3f_0200_0000 })
    }
    fn ple(&self) -> Result<Option<PleAddrs>> {
        Ok(self.ple.then_some(PleAddrs {
            key: gr::PleKey::Bf16(0x40_0000_0000),
            value: 0x40_1000_0000,
            norm_key: 0x40_2000_0000,
            norm_query: 0x40_2100_0000,
            norm_conv: 0x40_2200_0000,
            conv1d: 0x40_2300_0000,
            scratch: 0x40_3000_0000,
            history: 0x40_4000_0000,
        }))
    }
    fn qsa(&self, q: usize) -> Result<QsaLayerAddrs> {
        let b = 0x50_0000_0000u64 + q as u64 * 0x1_0000_0000;
        Ok(QsaLayerAddrs { weights: fake_qsa_weights(b), kv: fake_qsa_kv(b) })
    }
    fn rope(&self) -> Result<QsaRope> {
        QsaRope::new(0.7498942, 1.0, RopeCorrectionRange { low: 0.0, high: 0.0 }, 0.0, 1.0)
    }
    fn moe(&self, layer: usize) -> Result<MoeLayerAddrs> {
        let b = 0x60_0000_0000u64 + layer as u64 * 0x1_0000_0000;
        Ok(MoeLayerAddrs {
            router: b,
            gate_inp_shexp: b + 0x100_0000,
            gate_shexp: NativeWeight { ty: 8, data: b + 0x200_0000 },
            up_shexp: NativeWeight { ty: 8, data: b + 0x300_0000 },
            down_shexp: NativeWeight { ty: 8, data: b + 0x400_0000 },
        })
    }
    fn expert_formats(&self) -> Result<&OriginalVerifyExpertFormats> {
        Ok(&self.formats)
    }
}

/// Readable name of a launched kernel: the entry, or for a mangled Original kernel its base name.
fn kernel(l: &Launch) -> String {
    const BASES: [&str; 14] = [
        "mmvf_multi_kernel",
        "mmvf_kernel",
        "to_bf16_kernel",
        "native_swiglu_kernel",
        "scalar_gate_kernel",
        "native_scalar_sigmoid_multi_kernel",
        "native_scalar_sigmoid_kernel",
        "scale_rows_kernel",
        "moe_combine_kernel",
        "swiglu_entries_kernel",
        "quantize_q8_1_kernel",
        "add_hits_kernel",
        "router_top10_kernel",
        "block_scores_kernel",
    ];
    if !l.entry.starts_with("_ZN") {
        return l.entry.to_string();
    }
    BASES.iter().find(|b| l.entry.contains(*b)).map(|b| b.to_string()).unwrap_or_else(|| l.entry.to_string())
}

/// The recorder driven through the planners with no driver: every producer logs the kernels it would
/// launch (journal-owned producers log a marker). `fail` makes the named producer error.
struct PlanOps<'p> {
    planner: Planner<'p>,
    log: Vec<String>,
    t: usize,
}
impl PlanOps<'_> {
    fn plan(&mut self, name: &str, r: Result<Vec<Launch>>) -> Result<()> {
        let launches = r?;
        self.log.push(format!("<{name}"));
        for l in &launches {
            self.log.push(kernel(l));
        }
        self.log.push(format!("{name}>"));
        Ok(())
    }
    fn mark(&mut self, s: String) -> Result<()> {
        self.log.push(s);
        Ok(())
    }
}
impl WindowOps for PlanOps<'_> {
    fn embed(&mut self) -> Result<()> {
        self.mark("embed".into())
    }
    fn layers(&self) -> usize {
        self.planner.geo.layers
    }
    fn stamp(&mut self, l: usize, s: usize) -> Result<()> {
        self.mark(format!("stamp {l}.{s}"))
    }
    fn ple_layer1(&mut self, rows: Rows) -> Result<()> {
        let per = self.planner.ple_layer1(rows)?;
        for (row, launches) in per {
            self.log.push(format!("<ple row{row}"));
            self.log.extend(launches.iter().map(kernel));
            self.log.push(format!("snapshot row{row}"));
        }
        Ok(())
    }
    fn hc_read(&mut self, l: usize, h: HcHalf, a: bool, r: Rows) -> Result<()> {
        let x = self.planner.hc_read(l, h, a, r);
        self.plan(&format!("hc {h:?} apply={a}"), x)
    }
    fn quantize_q8_1(&mut self, _: usize, s: QuantSource, r: Rows) -> Result<()> {
        let x = self.planner.quantize_q8_1(s, r);
        self.plan(&format!("quant {s:?}"), x)
    }
    fn mmvq(&mut self, l: usize, p: Projection, r: Rows) -> Result<()> {
        let x = self.planner.mmvq(l, p, r);
        self.plan(&format!("mmvq {p:?}"), x)
    }
    fn gdn_conv(&mut self, g: usize, r: Rows) -> Result<()> {
        self.mark(format!("gdn_conv g{g} {}..{}", r.begin, r.end))
    }
    fn gdn_alpha_beta(&mut self, g: usize, _: Rows) -> Result<()> {
        self.mark(format!("gdn_ab g{g}"))
    }
    fn gdn_recurrence(&mut self, g: usize, _: Rows) -> Result<()> {
        self.mark(format!("gdn_rec g{g}"))
    }
    fn qsa_index_k(&mut self, q: usize, r: Rows, b: bool) -> Result<()> {
        let x = self.planner.qsa_index_k(q, r, b);
        self.plan("index_k", x)
    }
    fn qsa_k_norm_rope(&mut self, q: usize, r: Rows, b: bool) -> Result<()> {
        let x = self.planner.qsa_k_norm_rope(q, r, b);
        self.plan("k_norm_rope", x)
    }
    fn qsa_tail_snapshot(&mut self, q: usize) -> Result<()> {
        if self.planner.policy.qsa.fused_prelude {
            return Ok(()); // the first step of the fused indexer launch
        }
        self.mark(format!("tail q{q}"))
    }
    fn qsa_kv_append(&mut self, q: usize, r: Rows) -> Result<()> {
        let x = self.planner.qsa_kv_append(q, r);
        self.plan("kv_append", x)
    }
    fn qsa_indexer_append(&mut self, q: usize, r: Rows) -> Result<()> {
        if self.planner.policy.qsa.fused_prelude {
            let x = self.planner.qsa_index_rows(q, r, &fake_index_image(q));
            return self.plan("index_rows", x);
        }
        self.mark(format!("indexer_append q{q}"))
    }
    fn qsa_q_path(&mut self, q: usize, r: Rows, b: bool) -> Result<()> {
        let x = self.planner.qsa_q_path(q, r, b);
        self.plan("q_path", x)
    }
    fn qsa_index_q_path(&mut self, q: usize, r: Rows, b: bool) -> Result<()> {
        let x = self.planner.qsa_index_q_path(q, r, b);
        self.plan("index_q_path", x)
    }
    fn qsa_block_scores_topk(&mut self, q: usize, r: Rows) -> Result<()> {
        let x = self.planner.qsa_block_scores_topk(q, r);
        self.plan("scores_topk", x)
    }
    fn qsa_kv_resolve(&mut self, q: usize, r: Rows) -> Result<()> {
        let x = self.planner.qsa_kv_resolve(q, r);
        self.plan("kv_resolve", x)
    }
    fn qsa_decode_attention(&mut self, q: usize, r: Rows) -> Result<()> {
        let x = self.planner.qsa_decode_attention(q, r);
        self.plan("attention", x)
    }
    fn qsa_gate(&mut self, q: usize, r: Rows, b: bool) -> Result<()> {
        let x = self.planner.qsa_gate(q, r, b);
        self.plan("gate", x)
    }
    fn router(&mut self, l: usize, r: Rows, b: bool) -> Result<()> {
        let x = self.planner.router(l, r, b);
        self.plan("router", x)
    }
    fn doorbell(&mut self, _: Rows) -> Result<()> {
        self.mark("doorbell".into())
    }
    fn shared_expert(&mut self, l: usize, r: Rows, b: bool) -> Result<()> {
        let x = self.planner.shared_expert(l, r, b);
        self.plan("shared", x)
    }
    fn quantize_expert_input(&mut self, _: usize, r: Rows) -> Result<()> {
        let x = self.planner.quantize_expert_input(r);
        self.plan("xq", x)
    }
    fn wait_plan(&mut self, ring: u32, _: Rows) -> Result<()> {
        self.mark(format!("waitA {ring}"))
    }
    fn expert_groups(&mut self, l: usize, r: Rows, t: ExpertTier) -> Result<()> {
        let x = self.planner.expert_groups(l, r, t);
        self.plan(&format!("experts {t:?}"), x)
    }
    fn wait_copies(&mut self, ring: u32) -> Result<()> {
        self.mark(format!("waitB {ring}"))
    }
    fn pcie_stage(&mut self, _: usize, _: Rows) -> Result<()> {
        self.mark("pcie_stage".into())
    }
    fn wait_cpu(&mut self, ring: u32) -> Result<()> {
        self.mark(format!("waitM {ring}"))
    }
    fn copy_cpu_rows(&mut self, _: Rows, _: bool) -> Result<()> {
        self.mark("cpu_rows".into())
    }
    fn hit_add(&mut self, r: Rows) -> Result<()> {
        let x = self.planner.hit_add(r);
        self.plan("hit_add", x)
    }
    fn combine(&mut self, _: usize, r: Rows, b: bool) -> Result<()> {
        let x = self.planner.combine(r, b);
        self.plan("combine", x)
    }
    fn final_write(&mut self, r: Rows) -> Result<()> {
        let x = self.planner.final_write(r);
        self.plan("final_write", x)
    }
    fn head(&mut self, rows: usize) -> Result<()> {
        assert_eq!(rows, self.t);
        let x = self.planner.head_mix(0x7f_0000_0000, rows);
        self.plan("head_mix", x)?;
        self.mark("head_tail".into())
    }
}

fn geometry_and_fake(ple: bool) -> (LayoutMap, Fake) {
    let m = LayoutMap::new(BASE, test_geometry());
    let formats = OriginalVerifyExpertFormats::new([(16, 20); WINDOW_LAYERS], 2560, 640).unwrap();
    (m, Fake { formats, ple, kv_type: 12 })
}
fn sm120() -> GrConfig {
    GrConfig::from_device(
        gr::OriginalHcShape::of(crate::FLASH_NEXT.geometry.dims()).unwrap(),
        gr::GrVariant::Staged,
        true,
        gr::GrDeviceAttributes { cc_major: 12, cc_minor: 0, optin: 99 * 1024, per_block: 48 * 1024 },
    )
}
fn record(t: usize, groups: usize, ple: bool) -> Vec<String> {
    let (m, fake) = geometry_and_fake(ple);
    let planner = Planner::new(&m, test_geometry(), WindowPolicy::mode17(), sm120(), &fake);
    let mut ops = PlanOps { planner, log: Vec::new(), t };
    record_window(&mut ops, &WindowPolicy::mode17(), t, groups, ple).unwrap();
    ops.log
}
fn section<'a>(log: &'a [String], from: &str, to: &str) -> &'a [String] {
    let a = log.iter().position(|s| s == from).unwrap_or_else(|| panic!("{from} missing"));
    let b = a + log[a..].iter().position(|s| s == to).unwrap_or_else(|| panic!("{to} missing"));
    &log[a..=b]
}
fn names(log: &[String]) -> Vec<&str> {
    log.iter().map(String::as_str).collect()
}

mod combine_head_switches;
mod every_window_size_and_group;
mod fused_gr_down;
mod fused_qsa_prelude;
mod head_chain_batch;
mod qwen4_decode_step;
