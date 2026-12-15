//! Recording of all verify window graphs (T = 1..max_t) and the commit graph by OriginalVerifier, with the
//! per-recording resolution of cluster top-k and sm_120 switches, PCIe role bytes, and graph out-of-memory naming.

use super::{
    Error, OriginalVerifier, OriginalVerifyGraphResources, OriginalVerifyWindowOps, OriginalVerifyWindowResources,
    Result, WindowPolicy, combine_head, ffn, gdn_fused, gr, qsa, record_window, sm120,
};

impl<'ctx> OriginalVerifier<'ctx, OriginalVerifyWindowResources<'ctx>> {
    /// Record the T-token window graph for `t` (split windows use two groups).
    /// `resources` is this graph's own aggregate (its head rows hold `t` rows).
    pub fn record_literal_window(
        &mut self,
        t: usize,
        mut resources: OriginalVerifyWindowResources<'ctx>,
        mut policy: WindowPolicy,
    ) -> Result<()> {
        policy.validate_selected()?;
        if resources.rows() != t {
            return Err(Error::InvalidQwenShape);
        }
        resolve_window_policy(&resources, &mut policy)?;
        let ple = resources.verifier_journal().has_ple();
        self.set_pcie_roles_and_residency(&resources, &policy)?;
        // Sealed modules load before capture begins (cuModuleLoadData is not a capturable call).
        resources.prepare(&policy)?;
        let journal = resources.verifier_journal();
        let (gdn, combine_head) = (gdn_fused::prepare(journal)?, combine_head::prepare(journal)?);
        // SIDE_MIXER: this recording's capture creates the two side streams (a split window just leaves them unused)
        crate::original_gpu_schedule::set_side_streams_wanted(policy.side.any());
        let recorded = self.record_window(t, resources, |capture, resources, groups| {
            // The recorder re-validates the shape; the groups come from `set_split`.
            let mut ops =
                OriginalVerifyWindowOps { capture, resources, t, groups, policy, gdn, combine_head, wait_m_ring: None };
            record_window(&mut ops, &policy, t, groups, ple)
        });
        crate::original_gpu_schedule::set_side_streams_wanted(false);
        recorded
    }
    /// The PCIe role bytes and the resident-only flag of this recording, set on the verifier before capture.
    fn set_pcie_roles_and_residency(
        &mut self,
        resources: &OriginalVerifyWindowResources<'ctx>,
        policy: &WindowPolicy,
    ) -> Result<()> {
        let roles = pcie_role_bytes(resources, policy.pcie_mode)?;
        self.set_pcie_mode(policy.pcie_mode, roles)?;
        self.set_resident_only(policy.resident_only)
    }
    /// Record every T = 1..=max_t window graph and the real accepted-prefix commit
    /// graph, in Original's order, BEFORE the first `run`. `window(t)` supplies each
    /// graph's aggregate. All-or-nothing: the first unbound producer or admission
    /// failure returns its error and `run` stays refused (`commit` is absent).
    pub fn record_all(
        &mut self,
        policy: WindowPolicy,
        mut window: impl FnMut(usize) -> Result<OriginalVerifyWindowResources<'ctx>>,
        commit: OriginalVerifyWindowResources<'ctx>,
    ) -> Result<()> {
        policy.validate_selected()?;
        let max_t = self.bank()?.geometry().max_t;
        for t in 1..=max_t {
            self.record_literal_window(t, window(t)?, policy).map_err(|e| graph_oom_at(e, t))?;
        }
        // The K/V half of a verifier commit is host publication of the mapped journal; the commit
        // graph itself is GDN layer replay + QSA tail restore + re-append (+ PLE history).
        self.record_commit(commit, |_, _, _| Ok(())).map_err(|e| graph_oom_at(e, 0))
    }
}

/// The policy of one recording: the caller's policy with the card's and the environment's switches resolved over it. An
/// FFN switch from the environment rewrites the CPU leg that a resident-only window leaves out, so such a window is
/// recorded whole.
fn resolve_window_policy(resources: &OriginalVerifyWindowResources<'_>, policy: &mut WindowPolicy) -> Result<()> {
    resolve_cluster_topk(resources, policy)?;
    resolve_sm120_switches(resources, policy)?;
    policy.resident_only &= !(policy.ffn.wait_m_rows || policy.ffn.hits_in_combine);
    Ok(())
}

/// The cluster top-k needs sm_90+ and a sealed module; anything else keeps the Original's qsa_topk_ref.
fn resolve_cluster_topk(resources: &OriginalVerifyWindowResources<'_>, policy: &mut WindowPolicy) -> Result<()> {
    if policy.qsa.cluster_topk {
        let cc = resources.verifier_journal().window_device_attribute(gr::ATTR_COMPUTE_CAPABILITY_MAJOR)?;
        policy.qsa.cluster_topk = cc >= 9 && qsa::CLUSTER.sealed().is_ok();
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            eprintln!(
                "leleka-serve qsa decode top-k: {} (compute capability {cc})",
                if policy.qsa.cluster_topk { "thread-block cluster" } else { "qsa_topk_ref (cluster refused)" }
            )
        });
    }
    Ok(())
}

/// The sm_120 decode switches (original_verify_window_sm120.rs): resolved from the card and the environment, once per
/// recording.
fn resolve_sm120_switches(resources: &OriginalVerifyWindowResources<'_>, policy: &mut WindowPolicy) -> Result<()> {
    let major = resources.verifier_journal().window_device_attribute(gr::ATTR_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = resources.verifier_journal().window_device_attribute(gr::ATTR_COMPUTE_CAPABILITY_MINOR)?;
    let want = sm120::Sm120Switches::from_env(major, minor);
    policy.qsa.attn_daily = (policy.qsa.attn_daily || want.attn_daily) && sm120::ATTN_DAILY.sealed().is_ok();
    policy.gu_swiglu = (policy.gu_swiglu || want.gu_swiglu) && sm120::GU_SWIGLU.sealed().is_ok();
    policy.side = policy.side.union(want.side_branches());
    policy.ffn = policy.ffn.or(ffn::FfnSwitches::from(&want));
    // ACCEPT_ON_DEVICE: marks the head rows of THIS graph (each T has its own); `OriginalVerifyWindowOps::head` records
    // the finite scan after the pick and the post-drain check reads its verdict word instead of scanning
    resources.base.head.set_finite_verdict_in_graph(want.accept_on_device);
    policy.qsa.fused_prelude = qsa::fused_prelude::resolve(policy.qsa.fused_prelude || want.fused_qsa_prelude);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        eprintln!(
            "leleka-serve sm120 switches: attn_daily={} gu_swiglu={} side={:?} \
             (compute capability {major}.{minor}, requested {want:?})",
            policy.qsa.attn_daily, policy.gu_swiglu, policy.side
        )
    });
    Ok(())
}

/// The per-layer gate/up/down role bytes of the experts for the copy-kernel pcie mode 2, else none.
fn pcie_role_bytes(
    resources: &OriginalVerifyWindowResources<'_>,
    pcie_mode: u8,
) -> Result<Option<Vec<[usize; 3]>>> {
    if pcie_mode != 2 {
        return Ok(None);
    }
    let layers = resources.base.journal.geometry().layers;
    (0..layers).map(|layer| resources.experts.role_bytes(layer)).collect::<Result<Vec<_>>>().map(Some)
}

/// A graph instantiate that ran out of device memory, named by the graph that did not fit (`window` = its T, 0 = the
/// commit graph). Any other error, and an out-of-memory that came with a cleanup failure (`Multiple`), stays as it
/// is.
pub(crate) fn graph_oom_at(error: Error, window: usize) -> Error {
    if crate::original_gpu_schedule::is_graph_out_of_memory(&error) {
        Error::GraphOutOfMemory { window }
    } else {
        error
    }
}
