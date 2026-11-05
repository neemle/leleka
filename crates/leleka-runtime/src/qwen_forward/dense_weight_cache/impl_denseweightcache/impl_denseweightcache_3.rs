//! Moved out of the parent module by STRA-338: impl DenseWeightCache (3).

#[allow(unused_imports)]
use super::*;


impl<'ctx> DenseWeightCache<'ctx> {
    pub(in super::super) fn new_with_selected(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        selected: bool,
    ) -> Result<Self> {
        let n = usize::try_from(binding.layer_count()).map_err(|_| Error::Overflow)?;
        if n != 48 {
            return Err(Error::InvalidDimension);
        }
        let mut result = Self {
            modules: None,
            binding: binding.identity(),
            owner: Rc::new(()),
            context,
            buffers: Vec::new(),
            slabs: Some(SlabAllocator::new(context, dense_slab_policy()).map_err(driver_error)?),
            gdn: Vec::new(),
            gdn_mirrors: Vec::new(),
            mirror_failed: Rc::new(Cell::new(false)),
            gdn_four_borrow: false,
            gdn_input: None,
            gdn_qk_workspace: None,
            qsa_attention_workspace: None,
            gdn_verification: None,
            gdn_guards: RefCell::new(Vec::new()),
            gdn_scratch: RefCell::new(Vec::new()),
            gr_scratch: None,
            qsa_input: None,
            qsa_keys: None,
            qsa_selected: None,
            router_scratch: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            gr_batch_workspace: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            ple_queue: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_prompt_capacity: 64,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_batch_workspace: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            ple_batch_queue: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            gdn_batch_resources: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            qsa_native_workspace: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_qsa: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native_gdn_fused: None,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            gr_batch_completed: Cell::new(0),
            qsa: Vec::new(),
            gr: Vec::new(),
            router: Vec::new(),
            ple: None,
            counters: Cell::new(DenseCacheCounters::default()),
        };
        result.modules = Some(super::super::super::chunk_modules::ChunkModules::new(
            context,
            result.mirror_failed.clone(),
        ));
        let loaded = (|| -> Result<()> {
            // Optional fixed byte workspace is eagerly charged before lazy MoE growth.
            if selected {
                result.qsa_selected = Some(RefCell::new(QsaSelectedCache::new(
                    result.binding.clone(),
                    context,
                    result.mirror_failed.clone(),
                )?));
            }
            result.qsa_keys = Some(RefCell::new(QsaIndexKeyCache::new(
                result.binding.clone(),
                context,
                result.mirror_failed.clone(),
            )?));
            result.qsa_input = Some(RefCell::new(QsaInputScratch::new(
                result.binding.clone(),
                context,
                result.mirror_failed.clone(),
            )?));
            // Fixed activation scratch is charged before any lazy MoE growth.
            result.gdn_input = Some(RefCell::new(GdnInputScratch::new(
                result.binding.clone(),
                context,
                result.mirror_failed.clone(),
            )?));
            result.gr_scratch = Some(RefCell::new(GrScratch::new(
                binding,
                context,
                result.mirror_failed.clone(),
            )?));
            result
                .gdn
                .try_reserve_exact(n)
                .map_err(|_| Error::InputAllocation)?;
            result
                .gdn_mirrors
                .try_reserve_exact(n)
                .map_err(|_| Error::InputAllocation)?;
            result
                .qsa
                .try_reserve_exact(n)
                .map_err(|_| Error::InputAllocation)?;
            result
                .gr
                .try_reserve_exact(n * 2 + 1)
                .map_err(|_| Error::InputAllocation)?;
            result
                .router
                .try_reserve_exact(n)
                .map_err(|_| Error::InputAllocation)?;
            for layer in binding.ordered_layers() {
                let id = layer.index();
                let gdn = if layer.kind() == BoundLayerKind::Gdn {
                    let weights = Rc::new(binding.gdn_weights(id).map_err(binding_error)?);
                    let mut matrices = [(0, GdnMatrixKind::Bf16); 5];
                    for (i, role) in [
                        GdnMatrixRole::Qkv,
                        GdnMatrixRole::Z,
                        GdnMatrixRole::Alpha,
                        GdnMatrixRole::Beta,
                        GdnMatrixRole::Out,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let block = binding
                            .gdn_matrix_block(&weights, role, 0, weights.shape(role).1)
                            .map_err(binding_error)?;
                        matrices[i] = (
                            result.add(
                                block.bytes(),
                                weights.source_bytes(role).map_err(binding_error)?,
                            )?,
                            block.kind(),
                        );
                    }
                    let aux = [
                        result.add_f32(weights.conv())?,
                        result.add_f32(weights.dt())?,
                        result.add_f32(weights.a())?,
                        result.add_f32(weights.norm())?,
                    ];
                    Some(GdnResident {
                        owner: result.owner.clone(),
                        weights,
                        matrices,
                        aux,
                    })
                } else {
                    None
                };
                let qsa = if layer.kind() == BoundLayerKind::Qsa {
                    let weights = Rc::new(binding.qsa_weights(id).map_err(binding_error)?);
                    let mut matrices = [(0, QsaMatrixKind::Bf16); 6];
                    for (i, role) in [
                        QsaMatrixRole::Q,
                        QsaMatrixRole::K,
                        QsaMatrixRole::V,
                        QsaMatrixRole::IndexQ,
                        QsaMatrixRole::IndexK,
                        QsaMatrixRole::Out,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let block = binding
                            .qsa_matrix_block(&weights, role, 0, weights.shape(role).1)
                            .map_err(binding_error)?;
                        matrices[i] = (
                            result.add(
                                block.bytes(),
                                weights.source_bytes(role).map_err(binding_error)?,
                            )?,
                            block.kind(),
                        );
                    }
                    let norms = [
                        result.add_f32(weights.q_norm())?,
                        result.add_f32(weights.k_norm())?,
                        result.add_f32(weights.index_q_norm())?,
                        result.add_f32(weights.index_k_norm())?,
                    ];
                    Some(QsaResident {
                        owner: result.owner.clone(),
                        weights,
                        matrices,
                        norms,
                    })
                } else {
                    None
                };
                let mirror = gdn
                    .as_ref()
                    .map(|_| {
                        GdnStateMirror::new(
                            result.binding.clone(),
                            id,
                            context,
                            result.mirror_failed.clone(),
                        )
                    })
                    .transpose()?
                    .map(RefCell::new);
                result.gdn.push(gdn);
                result.gdn_mirrors.push(mirror);
                result.qsa.push(qsa);
                for role in [GrRole::Attention(id), GrRole::Ffn(id)] {
                    result.add_gr(binding, role)?;
                }
                let weights = binding.moe_route_weights(id).map_err(binding_error)?;
                let block = binding
                    .moe_route_matrix_block(&weights, 0, 512)
                    .map_err(binding_error)?;
                let index = result.add(block.bytes(), block.bytes().len())?;
                result.router.push(index);
            }
            result.add_gr(binding, GrRole::Final)?;
            result.add_ple(binding)?;
            let mirror_count = result
                .gdn_mirrors
                .iter()
                .filter(|entry| entry.is_some())
                .count();
            if mirror_count.checked_mul(786432 * 4) != Some(ALL_MIRROR_BYTES) {
                return Err(Error::InvalidDimension);
            }
            result.validate(binding)?;
            Ok(())
        })();
        match loaded {
            Ok(()) => Ok(result),
            Err(primary) => {
                // A failed eager load publishes no cache. Explicitly attempt
                // every owned release, preserving the original load refusal.
                let _ = result.close();
                Err(primary)
            }
        }
    }
}
