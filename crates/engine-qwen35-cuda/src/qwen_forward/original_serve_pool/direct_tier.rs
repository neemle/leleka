//! DirectTier: the direct CPU path's expert admission, i.e. opening a layer group's experts under one source fence,
//! checking their gate/up/down spans and caching them so later groups pay nothing; and the pool constructors.
//! Eager admission at stack open takes the first-use cost out of the first decode.

use super::{
    ComputeSample, CpuExpertPool, CpuMissWorkspace, CrosscheckCounts, DirectCpuPool, DirectTier, EXPERTS, Error,
    LayerLayout, ModelBinding, MoeExpertWeights, MoeMatrixRole, MoeRoutedSourceScope, Opened, OriginalGpuStream,
    OriginalServePool, OriginalVerifyCpuRows, OriginalVerifyCpuSink, PoolPath, ResidentExpertBankSpan, Result,
    RouterLookahead, admit_job, binding_error, native_cpu_error, native_cpu_shape, open_job, runtime_error, same_spans,
};

impl DirectTier {
    /// Admit every routed expert of every layer now (stack open), through the same `open_group` admission the decode
    /// runs at an
    /// expert's first CPU or PCIe use (source scope, descriptor checks, the full FP16-scale scan of `mapped_span`):
    /// the checks are
    /// unchanged, they only stop costing the decode its first use of each expert (~50 us each on the 5090 host, 1.3 ms
    /// per round
    /// in the first request of a fresh process). Returns how many were admitted. `LELEKA_CPU_ADMIT_EAGER=off`: first
    /// use, as before.
    pub(super) fn admit_all(&mut self, binding: &ModelBinding) -> Result<usize> {
        let all: Vec<u32> = (0..EXPERTS as u32).collect();
        let mut admitted = 0usize;
        for layer in 0..48u32 {
            for chunk in all.chunks(64) {
                admitted += self
                    .open_group(binding, layer, chunk, |_, _| Ok(()))?
                    .iter()
                    .filter(|(_, _, ready)| !*ready)
                    .count();
            }
        }
        Ok(admitted)
    }

    pub(super) fn start_lookahead(&mut self, binding: &ModelBinding) -> Result<RouterLookahead> {
        let mut routers: Vec<Box<[u16]>> = Vec::new();
        let mut layouts: Vec<LayerLayout> = Vec::new();
        for layer in 0..48u32 {
            let weights = binding.moe_route_weights(layer).map_err(binding_error)?;
            let block = binding.moe_route_matrix_block(&weights, 0, EXPERTS as usize).map_err(binding_error)?;
            routers.push(block.bytes().as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes([b[0], b[1]])).collect());
            layouts.push(self.layer_layout(binding, layer)?);
        }
        RouterLookahead::start(routers, layouts).ok_or(Error::InputAllocation)
    }
    /// Where `layer`'s routed experts live in the mapped bank, read through one source scope.
    fn layer_layout(&mut self, binding: &ModelBinding, layer: u32) -> Result<LayerLayout> {
        let at = Self::index(layer, 0)?;
        if self.routes[at].is_none() {
            self.routes[at] = Some(binding.moe_expert_weights_first(layer).map_err(binding_error)?);
        }
        let members = [(self.routes[at].as_ref().ok_or(Error::IdentityMismatch)?, 0)];
        binding.with_moe_routed_source(&members, binding_error, |source| {
            let spans = [
                source.bank_span(0, MoeMatrixRole::Gate).map_err(binding_error),
                source.bank_span(0, MoeMatrixRole::Up).map_err(binding_error),
                source.bank_span(0, MoeMatrixRole::Down).map_err(binding_error),
            ];
            let finish = source.finish().map_err(binding_error);
            let mut layout: LayerLayout = [(0, 0); 3];
            for (slot, span) in layout.iter_mut().zip(spans) {
                let span = span?;
                *slot = ((span.bytes().as_ptr() as usize).wrapping_sub(span.offset()), span.bytes().len());
            }
            finish.map(|()| layout)
        })
    }

    pub(super) fn index(layer: u32, expert: u32) -> Result<usize> {
        if layer >= 48 || expert >= EXPERTS as u32 {
            return Err(Error::InvalidExpert);
        }
        Ok(layer as usize * EXPERTS as usize + expert as usize)
    }

    /// Open every expert of one layer group (under one source fence, or one per job), let `between`
    /// see the opened spans (the mapped source's prefetch), then admit the first-use experts. The
    /// result keeps the order of `experts`.
    pub(super) fn open_group(
        &mut self,
        binding: &ModelBinding,
        layer: u32,
        experts: &[u32],
        between: impl FnOnce(&mut DirectCpuPool, &[Opened]) -> Result<()>,
    ) -> Result<Vec<Opened>> {
        if let Some(opened) = self.cached_group(layer, experts)? {
            between(&mut self.pool, &opened)?;
            return Ok(opened);
        }
        self.ensure_routes(binding, layer, experts)?;
        let DirectTier { pool, held, routes, group_fence, .. } = self;
        let members = group_members(routes, layer, experts)?;
        let mut opened: Vec<Opened> = Vec::new();
        opened.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
        if members.is_empty() {
            return Ok(opened);
        }
        let group = GroupCtx { binding, layer, experts };
        let fence = *group_fence;
        open_members(&group, &members, (TierParts { pool, held }, fence), (&mut opened, between))?;
        self.remember_opened(layer, experts, &opened)?;
        Ok(opened)
    }
    /// The opened spans of a group whose experts are all in the open cache.
    fn cached_group(&self, layer: u32, experts: &[u32]) -> Result<Option<Vec<Opened>>> {
        if !(self.open_cache_on && !experts.is_empty()) || !self.all_cached(layer, experts)? {
            return Ok(None);
        }
        let mut opened: Vec<Opened> = Vec::new();
        opened.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
        for &expert in experts {
            let (spans, format) =
                self.opened_cache[Self::index(layer, expert)?].as_ref().ok_or(Error::IdentityMismatch)?;
            opened.push((spans.clone(), *format, true));
        }
        Ok(Some(opened))
    }
    fn all_cached(&self, layer: u32, experts: &[u32]) -> Result<bool> {
        let mut all = true;
        for &expert in experts {
            all &= self.opened_cache[Self::index(layer, expert)?].is_some();
        }
        Ok(all)
    }
    fn ensure_routes(&mut self, binding: &ModelBinding, layer: u32, experts: &[u32]) -> Result<()> {
        for &expert in experts {
            let at = Self::index(layer, expert)?;
            if self.routes[at].is_none() {
                // A route that selects `expert` in slot 0 (cache_original_prompt.rs `original_expert_spans`).
                self.routes[at] = Some(binding.moe_expert_weights_leading(layer, expert).map_err(binding_error)?);
            }
        }
        Ok(())
    }
    fn remember_opened(&mut self, layer: u32, experts: &[u32], opened: &[Opened]) -> Result<()> {
        if !self.open_cache_on {
            return Ok(());
        }
        for (i, &expert) in experts.iter().enumerate() {
            let at = Self::index(layer, expert)?;
            // admitted now (first use) or before: both leave `held` equal to the opened spans
            if self.held[at].as_ref().is_some_and(|h| same_spans(h, &opened[i].0)) && self.opened_cache[at].is_none() {
                self.opened_cache[at] = Some((opened[i].0.clone(), opened[i].1));
            }
        }
        Ok(())
    }
}
/// The group being opened: the binding, its layer and the experts, in call order.
struct GroupCtx<'a> {
    binding: &'a ModelBinding,
    layer: u32,
    experts: &'a [u32],
}
/// The tier pieces a group open mutates beside the route table.
struct TierParts<'a> {
    pool: &'a mut DirectCpuPool,
    held: &'a mut [Option<[ResidentExpertBankSpan; 3]>],
}
type GroupMembers<'a> = Vec<[(&'a MoeExpertWeights, usize); 1]>;

fn group_members<'a>(routes: &'a [Option<MoeExpertWeights>], layer: u32, experts: &[u32]) -> Result<GroupMembers<'a>> {
    let mut members: GroupMembers<'a> = Vec::new();
    members.try_reserve_exact(experts.len()).map_err(|_| Error::InputAllocation)?;
    for &expert in experts {
        members.push([(routes[DirectTier::index(layer, expert)?].as_ref().ok_or(Error::IdentityMismatch)?, 0)]);
    }
    Ok(members)
}
fn none_table<T>(n: usize) -> Result<Vec<Option<T>>> {
    let mut table = Vec::new();
    table.try_reserve_exact(n).map_err(|_| Error::InputAllocation)?;
    table.resize_with(n, || None);
    Ok(table)
}
/// Opens (and admits) the group under one source fence or one per job, with `between` run on the opened spans.
fn open_members(
    group: &GroupCtx<'_>,
    members: &[[(&MoeExpertWeights, usize); 1]],
    (parts, fence): (TierParts<'_>, bool),
    (opened, between): (&mut Vec<Opened>, impl FnOnce(&mut DirectCpuPool, &[Opened]) -> Result<()>),
) -> Result<()> {
    if fence {
        open_fenced(group, members, parts, (opened, between))
    } else {
        open_per_job(group, members, parts, (opened, between))
    }
}
fn open_fenced(
    group: &GroupCtx<'_>,
    members: &[[(&MoeExpertWeights, usize); 1]],
    parts: TierParts<'_>,
    (opened, between): (&mut Vec<Opened>, impl FnOnce(&mut DirectCpuPool, &[Opened]) -> Result<()>),
) -> Result<()> {
    let binding = group.binding;
    let TierParts { pool, held } = parts;
    binding.with_moe_routed_group_source(members, binding_error, |source| {
        open_fenced_jobs(source, group, members, (&*held, &mut *opened))?;
        between(pool, opened)?;
        admit_fenced_jobs(source, group, members, (&mut *held, &*opened))?;
        source.finish().map_err(binding_error)
    })
}
fn open_fenced_jobs<'g>(
    source: &mut MoeRoutedSourceScope<'_, 'g>,
    group: &GroupCtx<'_>,
    members: &'g [[(&'g MoeExpertWeights, usize); 1]],
    (held, opened): (&[Option<[ResidentExpertBankSpan; 3]>], &mut Vec<Opened>),
) -> Result<()> {
    let GroupCtx { binding, layer, experts } = *group;
    for (i, &expert) in experts.iter().enumerate() {
        if i > 0 {
            source.retarget(&members[i][..]).map_err(binding_error)?;
        }
        opened.push(open_job(source, binding, layer, expert, &held[DirectTier::index(layer, expert)?])?);
    }
    Ok(())
}
fn admit_fenced_jobs<'g>(
    source: &mut MoeRoutedSourceScope<'_, 'g>,
    group: &GroupCtx<'_>,
    members: &'g [[(&'g MoeExpertWeights, usize); 1]],
    (held, opened): (&mut [Option<[ResidentExpertBankSpan; 3]>], &[Opened]),
) -> Result<()> {
    let GroupCtx { layer, experts, .. } = *group;
    for (i, &expert) in experts.iter().enumerate() {
        if !opened[i].2 {
            let _admit = super::super::original_serve_profile::span("cpu.admit");
            source.retarget(&members[i][..]).map_err(binding_error)?;
            admit_job(source, &mut held[DirectTier::index(layer, expert)?], &opened[i].0)?;
        }
    }
    Ok(())
}
fn open_per_job(
    group: &GroupCtx<'_>,
    members: &[[(&MoeExpertWeights, usize); 1]],
    TierParts { pool, held }: TierParts<'_>,
    (opened, between): (&mut Vec<Opened>, impl FnOnce(&mut DirectCpuPool, &[Opened]) -> Result<()>),
) -> Result<()> {
    let GroupCtx { binding, layer, experts } = *group;
    for (i, &expert) in experts.iter().enumerate() {
        let at = DirectTier::index(layer, expert)?;
        let job = binding.with_moe_routed_source(&members[i], binding_error, |source| {
            let job = open_job(source, binding, layer, expert, &held[at]);
            let finish = source.finish().map_err(binding_error);
            job.and_then(|job| finish.map(|()| job))
        })?;
        opened.push(job);
    }
    between(pool, opened)?;
    for (i, &expert) in experts.iter().enumerate() {
        if !opened[i].2 {
            let _admit = super::super::original_serve_profile::span("cpu.admit");
            let at = DirectTier::index(layer, expert)?;
            binding.with_moe_routed_source(&members[i], binding_error, |source| {
                let admitted = admit_job(source, &mut held[at], &opened[i].0);
                let finish = source.finish().map_err(binding_error);
                admitted.and_then(|()| finish)
            })?;
        }
    }
    Ok(())
}
impl DirectTier {
    /// The tier of a direct-path pool: the worker pool, the admission tables and, unless
    /// `LELEKA_CPU_ADMIT_EAGER=off`, every routed expert admitted now.
    fn open(binding: &ModelBinding, workers: i32) -> Result<Self> {
        let pool = DirectCpuPool::new(workers).map_err(|e| runtime_error(native_cpu_error(e)))?;
        let table = 48 * EXPERTS as usize;
        let held = none_table(table)?;
        let routes = none_table(table)?;
        let mut tier = Self::assemble(pool, held, routes, &binding.settings().memory.pool)?;
        if binding.settings().memory.pool.admit_eager {
            let started = std::time::Instant::now();
            let n = tier.admit_all(binding)?;
            eprintln!(
                "leleka-serve cpu expert pool: {n} routed experts admitted at open in {:.2} s \
                 (LELEKA_CPU_ADMIT_EAGER=off admits at first use)",
                started.elapsed().as_secs_f64()
            );
        }
        Ok(tier)
    }
    fn assemble(
        pool: DirectCpuPool,
        held: Vec<Option<[ResidentExpertBankSpan; 3]>>,
        routes: Vec<Option<MoeExpertWeights>>,
        pool_settings: &crate::settings::CpuPoolSettings,
    ) -> Result<Self> {
        let group_fence = pool_settings.group_fence;
        if !group_fence {
            eprintln!("leleka-serve cpu expert pool: one source fence per job (LELEKA_CPU_POOL_FENCE=job)");
        }
        // Opt-in, like the Original's: on the 8-core laptop with a warm page cache it measured no gain, and
        // its router GEMVs (~0.7 ms per layer) compete with the workers for the cores.
        let lookahead_enabled = pool_settings.lookahead;
        let opened_cache = none_table(held.len())?;
        let prefetch_mode =
            super::super::prefetch_policy::Mode::from_value(pool_settings.prefetch.as_deref(), cfg!(windows));
        Ok(DirectTier {
            pool,
            held,
            routes,
            group_fence,
            lookahead_enabled,
            lookahead: None,
            next_resident: vec![false; EXPERTS as usize],
            opened_cache,
            open_cache_on: pool_settings.open_cache,
            prefetch: super::super::prefetch_policy::PrefetchPolicy::new(prefetch_mode),
        })
    }
}
impl<'a> CpuExpertPool<'a> {
    pub(in crate::qwen_forward) fn new(binding: &'a ModelBinding, workers: i32) -> Result<Self> {
        Self::with_path(binding, workers, PoolPath::from_settings(binding.settings()))
    }
    pub(in crate::qwen_forward) fn with_path(binding: &'a ModelBinding, workers: i32, path: PoolPath) -> Result<Self> {
        let shape = binding.routed_shape();
        if binding.expert_count() as usize != shape.experts || binding.expert_used_count() as usize != shape.selected {
            return Err(Error::IdentityMismatch);
        }
        if !native_cpu_shape(shape) {
            return Ok(Self::without_native_kernels(binding));
        }
        let direct = match path {
            PoolPath::Legacy => None,
            PoolPath::Direct | PoolPath::Crosscheck => Some(DirectTier::open(binding, workers)?),
        };
        let legacy = match path {
            PoolPath::Direct => None,
            PoolPath::Legacy | PoolPath::Crosscheck => {
                Some(CpuMissWorkspace::new(binding, workers).map_err(runtime_error)?)
            }
        };
        if path != PoolPath::Direct {
            eprintln!("leleka-serve cpu expert pool: {path:?} path (LELEKA_CPU_POOL)");
        }
        let (crosscheck, last_group) = (CrosscheckCounts::default(), ComputeSample::default());
        Ok(Self { binding, shape, direct, legacy, crosscheck, last_group })
    }
    /// The pool of a model the native CPU expert kernels do not exist for: no worker pool, no admission tables.
    fn without_native_kernels(binding: &'a ModelBinding) -> Self {
        let shape = binding.routed_shape();
        eprintln!(
            "leleka-serve cpu expert pool: no native CPU expert kernels for {} layers of {} experts at width {}/{}; \
             the VRAM and PCIe tiers compute every routed expert",
            shape.layers, shape.experts, shape.n, shape.ff
        );
        let (crosscheck, last_group) = (CrosscheckCounts::default(), ComputeSample::default());
        Self { binding, shape, direct: None, legacy: None, crosscheck, last_group }
    }
}
impl<'ctx> OriginalServePool<'ctx> for CpuExpertPool<'_> {
    fn run_group(
        &mut self,
        rows: OriginalVerifyCpuRows<'_>,
        sink: &mut OriginalVerifyCpuSink<'_, 'ctx>,
        _copy: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        self.run_entries(rows, sink, None)
    }
}
