//! Moved out of the parent module by STRA-338: impl MoeRoutedSourceScope, impl ModelBinding, impl ModelBinding.

#[allow(unused_imports)]
use super::*;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'group> MoeRoutedSourceScope<'_, 'group> {
    /// Inside a group scope (`with_moe_routed_group_source`): make `members` (one job's route, all
    /// selecting one expert of this layer) the scope's members, with exactly the member checks a new
    /// `with_moe_routed_source` scope applies, without a new source observation. Every descriptor,
    /// span and admission request afterwards is validated as in a per-expert scope.
    pub(crate) fn retarget(&mut self, members: &'group [(&'group MoeExpertWeights, usize)]) -> InputResult<()> {
        let (first, first_slot) = *members.first().ok_or(E::Range)?;
        if members.len() > 64 || !first.matches(&self.binding.identity(), self.layer) {
            return Err(E::Metadata);
        }
        let expert = *first.selected.get(first_slot).ok_or(E::Range)?;
        if expert >= EXPERTS as u32 {
            return Err(E::Range);
        }
        for (weights, slot) in members {
            if !weights.matches(&self.binding.identity(), self.layer) {
                return Err(E::Metadata);
            }
            if weights.selected.get(*slot) != Some(&expert) {
                return Err(E::Metadata);
            }
        }
        let source = self.source.as_mut().ok_or(E::Read)?;
        // Preserve the first Gate geometry check of a fresh scope.
        let tensor = source.tensor(routed_source_role(MoeMatrixRole::Gate)).map_err(|_| E::Geometry)?;
        routed_source_descriptor(&self.binding.identity(), first, first_slot, MoeMatrixRole::Gate, tensor)?;
        source.retarget(expert).map_err(|_| E::Range)?;
        self.members = members;
        self.expert = expert;
        Ok(())
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ModelBinding {
    /// One source fence for a whole layer group (generate.cpp reads a group's experts under one
    /// source): `jobs` holds one route per job, all of one layer. The callback starts on `jobs[0]`
    /// and moves to every other job with `retarget`, which applies the same member checks; every
    /// descriptor/span request is validated per job exactly as in `with_moe_routed_source`. Same
    /// finish discipline: the callback must finish, and a callback error still observes the source.
    pub(crate) fn with_moe_routed_group_source<'g, T, F>(
        &'g self,
        jobs: &'g [[(&'g MoeExpertWeights, usize); 1]],
        map_source_error: impl Fn(E) -> F,
        execute: impl FnOnce(&mut MoeRoutedSourceScope<'_, 'g>) -> std::result::Result<T, F>,
    ) -> std::result::Result<T, F> {
        let members: &'g [(&'g MoeExpertWeights, usize)] = jobs.first().ok_or(E::Range).map_err(&map_source_error)?;
        let (first, first_slot) = members[0];
        if !first.matches(&self.identity(), first.layer) {
            return Err(map_source_error(E::Metadata));
        }
        if jobs.iter().any(|job| !job[0].0.matches(&self.identity(), first.layer)) {
            return Err(map_source_error(E::Metadata));
        }
        let expert = *first.selected.get(first_slot).ok_or(E::Range).map_err(&map_source_error)?;
        if expert >= EXPERTS as u32 {
            return Err(map_source_error(E::Range));
        }
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| map_source_error(E::Busy))?;
        let first_role = first
            .matrix(MoeExpertSelection::Routed { slot: first_slot }, MoeMatrixRole::Gate)
            .map_err(&map_source_error)?
            .role;
        routed_source_descriptor(
            &self.identity(),
            first,
            first_slot,
            MoeMatrixRole::Gate,
            artifact.tensor(first_role).map_err(|_| map_source_error(E::Geometry))?,
        )
        .map_err(&map_source_error)?;
        let source = artifact.begin_routed_moe_source(first.layer, expert).map_err(|_| map_source_error(E::Read))?;
        let mut scope = MoeRoutedSourceScope {
            binding: self,
            members,
            expert,
            layer: first.layer,
            source: Some(source),
            finished: false,
        };
        let result = execute(&mut scope);
        let explicitly_finished = scope.finished;
        let cleanup = if scope.source.is_some() {
            scope.finish()
        } else if scope.finished {
            Ok(())
        } else {
            Err(E::Read)
        };
        match result {
            Err(primary) => Err(primary),
            Ok(value) if explicitly_finished => cleanup.map(|()| value).map_err(&map_source_error),
            Ok(_) => {
                cleanup.map_err(&map_source_error)?;
                Err(map_source_error(E::Read))
            }
        }
    }
}

// Direct bound shared descriptors. No selected route is created for preload.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ModelBinding {
    pub(crate) fn moe_shared_preload_descriptors(&self, layer: u32) -> InputResult<[MoeWeightDescriptor; 4]> {
        if layer >= self.layer_count() {
            return Err(E::Range);
        }
        let layer_index = u8::try_from(layer).map_err(|_| E::Range)?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let t = artifact.topology();
        if self.layer_count() != 48
            || t.embedding_length() != N as u32
            || t.expert_count() != EXPERTS as u32
            || t.expert_used_count() != SELECTED as u32
            || t.expert_feed_forward_length() != FF as u32
            || t.expert_shared_feed_forward_length() != FF as u32
        {
            return Err(E::Metadata);
        }
        let roles =
            [LayerRole::FfnGateShared, LayerRole::FfnUpShared, LayerRole::FfnDownShared, LayerRole::FfnGateInpShared];
        let mut keys =
            [MoeWeightDescriptor { layer, expert: None, role: 0, raw_kind: 0, columns: 0, rows: 0, bytes: 0 }; 4];
        for (index, role) in roles.into_iter().enumerate() {
            let role = TensorRole::Layer { layer: layer_index, role };
            let tensor = artifact.tensor(role).map_err(|_| E::Geometry)?;
            if tensor.shard() != 0 {
                return Err(E::Geometry);
            }
            let (columns, rows, bytes) = if index == 3 {
                if tensor.kind() != 30 || tensor.dimensions() != [N as u64] || tensor.byte_length() != (N * 2) as u64 {
                    return Err(E::Geometry);
                }
                (N, 1, N * 2)
            } else {
                let (_, row_bytes) =
                    descriptor(tensor.kind(), tensor.dimensions(), tensor.byte_length(), false, index == 2)?;
                let (columns, rows) = if index == 2 { (FF, N) } else { (N, FF) };
                (columns, rows, rows.checked_mul(row_bytes).ok_or(E::Geometry)?)
            };
            keys[index] = MoeWeightDescriptor {
                layer,
                expert: None,
                role: index as u8,
                raw_kind: tensor.kind(),
                columns,
                rows,
                bytes,
            };
            artifact.validate_tensor_source(role).map_err(|_| E::Read)?;
        }
        Ok(keys)
    }
    pub(crate) fn moe_shared_preload_block(&self, key: MoeWeightDescriptor) -> InputResult<Box<[u8]>> {
        if key.expert.is_some() || key.role >= 4 {
            return Err(E::Range);
        }
        if self.moe_shared_preload_descriptors(key.layer)?[usize::from(key.role)] != key {
            return Err(E::Geometry);
        }
        let role = TensorRole::Layer {
            layer: u8::try_from(key.layer).map_err(|_| E::Range)?,
            role: match key.role {
                0 => LayerRole::FfnGateShared,
                1 => LayerRole::FfnUpShared,
                2 => LayerRole::FfnDownShared,
                3 => LayerRole::FfnGateInpShared,
                _ => return Err(E::Range),
            },
        };
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(key.bytes).map_err(|_| E::Allocation)?;
        let mut artifact = self.artifact.try_borrow_mut().map_err(|_| E::Busy)?;
        let consume = |chunk: &[u8]| {
            if bytes.len().checked_add(chunk.len()).is_none_or(|n| n > key.bytes) {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            bytes.extend_from_slice(chunk);
            Ok(())
        };
        if key.role == 3 {
            artifact.stream_row(role, 0, consume)
        } else {
            artifact.stream_rows(role, 0, key.rows as u64, consume)
        }
        .map_err(|_| E::Read)?;
        if bytes.len() != key.bytes {
            return Err(E::Read);
        }
        if key.role == 3 {
            if bytes.as_chunks::<2>().0.iter().any(|word| u16::from_le_bytes(*word) & 0x7f80 == 0x7f80) {
                return Err(E::NonFinite);
            }
        } else {
            let row_bytes = key.bytes.checked_div(key.rows).ok_or(E::Geometry)?;
            // SAME original shared decoder admission, including every output.
            for row in bytes.chunks_exact(row_bytes) {
                let _finite = super::super::decode::row(key.raw_kind, row, key.columns)?;
            }
        }
        Ok(bytes.into_boxed_slice())
    }
}
