//! The uninitialised, correctly sized weights of the synthetic verifier (every allocation is a preflight step).
use super::*;

/// One allocation, reported as the other preflight steps are.
fn alloc<'ctx>(context: &'ctx Context<'ctx>, name: impl std::fmt::Display, bytes: usize) -> Option<DeviceBuffer<'ctx>> {
    step!(name, context.allocate(bytes))
}
fn size(kind: u32, n_in: usize, n_out: usize) -> Result<usize> {
    native_head_row_bytes(kind, n_in).map(|r| r * n_out)
}
/// The hyper-connection weights of one half layer.
pub(super) struct Hc<'ctx> {
    pub(super) norm: DeviceBuffer<'ctx>,
    pub(super) down: DeviceBuffer<'ctx>,
    pub(super) up: DeviceBuffer<'ctx>,
    pub(super) inject: DeviceBuffer<'ctx>,
}
pub(super) struct Ple<'ctx> {
    pub(super) key: DeviceBuffer<'ctx>,
    pub(super) value: DeviceBuffer<'ctx>,
    pub(super) norm_key: DeviceBuffer<'ctx>,
    pub(super) norm_query: DeviceBuffer<'ctx>,
    pub(super) norm_conv: DeviceBuffer<'ctx>,
    pub(super) conv1d: DeviceBuffer<'ctx>,
    pub(super) scratch: DeviceBuffer<'ctx>,
    pub(super) history: DeviceBuffer<'ctx>,
}
/// The router and the shared experts.
pub(super) struct Moe<'ctx> {
    pub(super) router: DeviceBuffer<'ctx>,
    pub(super) gate_inp: DeviceBuffer<'ctx>,
    pub(super) gate: DeviceBuffer<'ctx>,
    pub(super) up: DeviceBuffer<'ctx>,
    pub(super) down: DeviceBuffer<'ctx>,
}
/// The GDN weights that are not matrices.
pub(super) struct Gdn<'ctx> {
    pub(super) conv: DeviceBuffer<'ctx>,
    pub(super) alpha: DeviceBuffer<'ctx>,
    pub(super) beta: DeviceBuffer<'ctx>,
    pub(super) dt: DeviceBuffer<'ctx>,
    pub(super) a: DeviceBuffer<'ctx>,
    pub(super) norm: DeviceBuffer<'ctx>,
}
pub(super) struct Weights<'ctx> {
    pub(super) proj: Vec<DeviceBuffer<'ctx>>,
    pub(super) hc: Hc<'ctx>,
    pub(super) ple: Ple<'ctx>,
    /// QSA norms and indexer projections: pairwise disjoint per layer.
    pub(super) qsa: Vec<Vec<DeviceBuffer<'ctx>>>,
    pub(super) gamma: Vec<DeviceBuffer<'ctx>>,
    pub(super) moe: Moe<'ctx>,
    pub(super) gdn: Gdn<'ctx>,
}
fn projections<'ctx>(context: &'ctx Context<'ctx>, proj: &[u32]) -> Option<Vec<DeviceBuffer<'ctx>>> {
    let mats: Vec<(usize, usize)> =
        vec![(2560, 10240), (2560, 6144), (6144, 2560), (2560, 512), (2560, 512), (2560, 12288), (6144, 2560)];
    let mut proj_bufs = Vec::new();
    for (i, (&(n_in, n_out), &k)) in mats.iter().zip(proj).enumerate() {
        let bytes = step!("projection bytes", size(k, n_in, n_out))?;
        proj_bufs.push(alloc(context, format!("alloc projection[{i}] kind {k} ({} MiB)", bytes >> 20), bytes)?);
    }
    Some(proj_bufs)
}
fn hyper_connection<'ctx>(context: &'ctx Context<'ctx>) -> Option<Hc<'ctx>> {
    Some(Hc {
        norm: alloc(context, "alloc hc_norm", 10240 * 4)?,
        down: alloc(context, "alloc hc_down", 320 * 10240 * 2)?,
        up: alloc(context, "alloc hc_up", 10240 * 320 * 2)?,
        inject: alloc(context, "alloc hc_inject", 4 * 10240 * 2)?,
    })
}
fn ple<'ctx>(context: &'ctx Context<'ctx>) -> Option<Ple<'ctx>> {
    Some(Ple {
        key: alloc(context, "alloc ple_key", 10240 * 2560 * 2)?,
        value: alloc(context, "alloc ple_value", 2560 * 2560 * 2)?,
        norm_key: alloc(context, "alloc ple_norm_key", 10240 * 4)?,
        norm_query: alloc(context, "alloc ple_norm_query", 10240 * 4)?,
        norm_conv: alloc(context, "alloc ple_norm_conv", 10240 * 4)?,
        conv1d: alloc(context, "alloc ple_conv1d", 4 * 10240 * 2)?,
        scratch: alloc(context, "alloc ple_scratch", PLE_SCRATCH_BYTES)?,
        history: alloc(context, "alloc ple_history", 9 * 10240 * 4)?,
    })
}
fn qsa_norms<'ctx>(context: &'ctx Context<'ctx>) -> Option<Vec<Vec<DeviceBuffer<'ctx>>>> {
    let mut qsa_bufs = Vec::new();
    for layer in 0..12 {
        let mut five = Vec::new();
        for bytes in [256 * 4, 256 * 4, 128 * 4, 128 * 2560 * 2, 4 * 128 * 2560 * 2] {
            five.push(alloc(context, format!("alloc qsa[{layer}] {bytes}"), bytes)?);
        }
        qsa_bufs.push(five);
    }
    Some(qsa_bufs)
}
fn gammas<'ctx>(context: &'ctx Context<'ctx>) -> Option<Vec<DeviceBuffer<'ctx>>> {
    let mut gamma_bufs = Vec::new();
    for i in 0..12 {
        gamma_bufs.push(alloc(context, format!("alloc gamma[{i}]"), 512)?);
    }
    Some(gamma_bufs)
}
fn moe<'ctx>(context: &'ctx Context<'ctx>, shared: &[u32]) -> Option<Moe<'ctx>> {
    let router = alloc(context, "alloc router", 512 * 2560 * 2)?;
    let gate_inp = alloc(context, "alloc gate_inp_shexp", 2560 * 2)?;
    let gate_bytes = step!("shared gate bytes", size(shared[0], 2560, 640))?;
    let gate = alloc(context, "alloc shared gate", gate_bytes)?;
    let up_bytes = step!("shared up bytes", size(shared[1], 2560, 640))?;
    let up = alloc(context, "alloc shared up", up_bytes)?;
    let down_bytes = step!("shared down bytes", size(shared[2], 640, 2560))?;
    let down = alloc(context, "alloc shared down", down_bytes)?;
    Some(Moe { router, gate_inp, gate, up, down })
}
fn gdn<'ctx>(context: &'ctx Context<'ctx>) -> Option<Gdn<'ctx>> {
    Some(Gdn {
        conv: alloc(context, "alloc gdn conv", 10240 * 4 * 4)?,
        alpha: alloc(context, "alloc gdn alpha", 48 * 2560 * 2)?,
        beta: alloc(context, "alloc gdn beta", 48 * 2560 * 2)?,
        dt: alloc(context, "alloc gdn dt", 48 * 4)?,
        a: alloc(context, "alloc gdn a", 48 * 4)?,
        norm: alloc(context, "alloc gdn norm", 128 * 4)?,
    })
}
impl<'ctx> Weights<'ctx> {
    /// Weights shared across layers where the binding allows it.
    pub(super) fn allocate(context: &'ctx Context<'ctx>, proj: &[u32], shared: &[u32]) -> Option<Weights<'ctx>> {
        let weights = Weights {
            proj: projections(context, proj)?,
            hc: hyper_connection(context)?,
            ple: ple(context)?,
            qsa: qsa_norms(context)?,
            gamma: gammas(context)?,
            moe: moe(context, shared)?,
            gdn: gdn(context)?,
        };
        eprintln!("PREFLIGHT synthetic verifier weights allocated={}MiB", context.allocated_bytes() >> 20);
        Some(weights)
    }
}
