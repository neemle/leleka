//! Moved out of the parent module by STRA-338: impl DenseWeightCache (3).

#[allow(unused_imports)]
use super::*;

fn reserve_table<T>(table: &mut Vec<T>, count: usize) -> Result<()> {
    table.try_reserve_exact(count).map_err(|_| Error::InputAllocation)
}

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
        let slabs = SlabAllocator::new(context, dense_slab_policy()).map_err(driver_error)?;
        let mut result = Self::unloaded(binding, context, slabs);
        result.modules =
            Some(super::super::super::chunk_modules::ChunkModules::new(context, result.mirror_failed.clone()));
        match result.load_eager(binding, selected, n) {
            Ok(()) => Ok(result),
            Err(primary) => {
                // A failed eager load publishes no cache. Explicitly attempt
                // every owned release, preserving the original load refusal.
                let _ = result.close();
                Err(primary)
            }
        }
    }
    fn unloaded(binding: &ModelBinding, context: &'ctx Context<'ctx>, slabs: SlabAllocator<'ctx>) -> Self {
        Self {
            modules: None,
            binding: binding.identity(),
            owner: Rc::new(()),
            context,
            buffers: Vec::new(),
            slabs: Some(slabs),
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
        }
    }
    fn load_eager(&mut self, binding: &ModelBinding, selected: bool, n: usize) -> Result<()> {
        self.add_scratch_owners(binding, selected)?;
        self.reserve_layer_tables(n)?;
        for layer in binding.ordered_layers() {
            self.add_layer(binding, layer.index(), layer.kind())?;
        }
        self.add_gr(binding, GrRole::Final)?;
        self.add_ple(binding)?;
        self.check_mirror_bytes()?;
        self.validate(binding)?;
        Ok(())
    }
    fn reserve_layer_tables(&mut self, n: usize) -> Result<()> {
        reserve_table(&mut self.gdn, n)?;
        reserve_table(&mut self.gdn_mirrors, n)?;
        reserve_table(&mut self.qsa, n)?;
        reserve_table(&mut self.gr, n * 2 + 1)?;
        reserve_table(&mut self.router, n)
    }
    fn check_mirror_bytes(&self) -> Result<()> {
        let mirror_count = self.gdn_mirrors.iter().filter(|entry| entry.is_some()).count();
        if mirror_count.checked_mul(786432 * 4) != Some(ALL_MIRROR_BYTES) {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn add_scratch_owners(&mut self, binding: &ModelBinding, selected: bool) -> Result<()> {
        let context = self.context;
        // Optional fixed byte workspace is eagerly charged before lazy MoE growth.
        if selected {
            self.qsa_selected =
                Some(RefCell::new(QsaSelectedCache::new(self.binding.clone(), context, self.mirror_failed.clone())?));
        }
        self.qsa_keys =
            Some(RefCell::new(QsaIndexKeyCache::new(self.binding.clone(), context, self.mirror_failed.clone())?));
        self.qsa_input =
            Some(RefCell::new(QsaInputScratch::new(self.binding.clone(), context, self.mirror_failed.clone())?));
        // Fixed activation scratch is charged before any lazy MoE growth.
        self.gdn_input =
            Some(RefCell::new(GdnInputScratch::new(self.binding.clone(), context, self.mirror_failed.clone())?));
        self.gr_scratch = Some(RefCell::new(GrScratch::new(binding, context, self.mirror_failed.clone())?));
        Ok(())
    }
    fn add_layer(&mut self, binding: &ModelBinding, id: u32, kind: BoundLayerKind) -> Result<()> {
        let gdn = if kind == BoundLayerKind::Gdn { Some(self.add_gdn_layer(binding, id)?) } else { None };
        let qsa = if kind == BoundLayerKind::Qsa { Some(self.add_qsa_layer(binding, id)?) } else { None };
        let mirror = gdn
            .as_ref()
            .map(|_| GdnStateMirror::new(self.binding.clone(), id, self.context, self.mirror_failed.clone()))
            .transpose()?
            .map(RefCell::new);
        self.gdn.push(gdn);
        self.gdn_mirrors.push(mirror);
        self.qsa.push(qsa);
        for role in [GrRole::Attention(id), GrRole::Ffn(id)] {
            self.add_gr(binding, role)?;
        }
        self.add_router_layer(binding, id)
    }
    fn add_router_layer(&mut self, binding: &ModelBinding, id: u32) -> Result<()> {
        let weights = binding.moe_route_weights(id).map_err(binding_error)?;
        let block = binding.moe_route_matrix_block(&weights, 0, 512).map_err(binding_error)?;
        let index = self.add(block.bytes(), block.bytes().len())?;
        self.router.push(index);
        Ok(())
    }
    fn add_gdn_layer(&mut self, binding: &ModelBinding, id: u32) -> Result<GdnResident> {
        let weights = Rc::new(binding.gdn_weights(id).map_err(binding_error)?);
        let mut matrices = [(0, GdnMatrixKind::Bf16); 5];
        for (i, role) in
            [GdnMatrixRole::Qkv, GdnMatrixRole::Z, GdnMatrixRole::Alpha, GdnMatrixRole::Beta, GdnMatrixRole::Out]
                .into_iter()
                .enumerate()
        {
            let block = binding.gdn_matrix_block(&weights, role, 0, weights.shape(role).1).map_err(binding_error)?;
            matrices[i] = (self.add(block.bytes(), weights.source_bytes(role).map_err(binding_error)?)?, block.kind());
        }
        let aux = [
            self.add_f32(weights.conv())?,
            self.add_f32(weights.dt())?,
            self.add_f32(weights.a())?,
            self.add_f32(weights.norm())?,
        ];
        Ok(GdnResident { owner: self.owner.clone(), weights, matrices, aux })
    }
    fn add_qsa_layer(&mut self, binding: &ModelBinding, id: u32) -> Result<QsaResident> {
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
            let block = binding.qsa_matrix_block(&weights, role, 0, weights.shape(role).1).map_err(binding_error)?;
            matrices[i] = (self.add(block.bytes(), weights.source_bytes(role).map_err(binding_error)?)?, block.kind());
        }
        let norms = [
            self.add_f32(weights.q_norm())?,
            self.add_f32(weights.k_norm())?,
            self.add_f32(weights.index_q_norm())?,
            self.add_f32(weights.index_k_norm())?,
        ];
        Ok(QsaResident { owner: self.owner.clone(), weights, matrices, norms })
    }
}
