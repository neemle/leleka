//! Moved out of the parent module by STRA-338: impl ResetReplaySnapshot, impl QwenSession.

#[allow(unused_imports)]
use super::*;


#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ResetReplaySnapshot {
    pub(crate) fn has_prefix(&self, next_position: u64, predecessors: [i32; 2]) -> bool {
        self.next_position == next_position && self.predecessors == predecessors
    }

    pub(crate) fn numeric_eq(&self, other: &Self) -> bool {
        let ple_equal = match (&self.ple, &other.ple) {
            (None, None) => true,
            (Some(a), Some(b)) => a.test_reset_replay_numeric_eq(b),
            _ => false,
        };
        self.binding.matches(&other.binding)
            && self.predecessors == other.predecessors
            && self.next_position == other.next_position
            && self.layer_count == other.layer_count
            && self.ple_required == other.ple_required
            && self.gdn_layers == other.gdn_layers
            && self.qsa_layers == other.qsa_layers
            && ple_equal
            && self
                .gdn
                .iter()
                .zip(other.gdn.iter())
                .all(|(a, b)| match (a, b) {
                    (None, None) => true,
                    (Some(a), Some(b)) => a.test_reset_replay_numeric_eq(b),
                    _ => false,
                })
            && self
                .qsa
                .iter()
                .zip(other.qsa.iter())
                .all(|(a, b)| match (a, b) {
                    (None, None) => true,
                    (Some(a), Some(b)) => a.test_reset_replay_numeric_eq(b),
                    _ => false,
                })
    }

    // Charge complete arrays even where immutable pages are physically shared.
    pub(crate) fn retained_bytes(&self) -> Option<usize> {
        let mut bytes = std::mem::size_of::<Self>();
        if let Some(ple) = &self.ple {
            bytes = bytes.checked_add(ple.test_reset_replay_payload_bytes()?)?;
        }
        for state in self.gdn.iter().flatten() {
            bytes = bytes.checked_add(state.test_reset_replay_payload_bytes()?)?;
        }
        for state in self.qsa.iter().flatten() {
            bytes = bytes.checked_add(state.test_reset_replay_payload_bytes()?)?;
        }
        Some(bytes)
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl QwenSession<'_> {
    pub(in super::super) fn oracle_capture_committed(
        &self,
        binding: &ModelBinding,
        position: u64,
    ) -> Result<()> {
        let s = self.test_reset_replay_snapshot(binding)?;
        let prior = if position == 0 { [-1, 0] } else { [0, 1] };
        if position > 1
            || !s.has_prefix(position + 1, prior)
            || s.layer_count != 48
            || !s.ple_required
        {
            return Err(Error::IdentityMismatch);
        }
        let mut gdn = Vec::new();
        gdn.try_reserve_exact(36 * (786432 + 30720))
            .map_err(|_| Error::InputAllocation)?;
        let mut tails = Vec::new();
        let mut dead = Vec::new();
        let mut blocks = Vec::new();
        let mut gc = 0;
        let mut qc = 0;
        for index in 0..48 {
            if index % 4 != 3 {
                if !s.gdn_layers[index] || s.qsa_layers[index] {
                    return Err(Error::IdentityMismatch);
                }
                let state = s.gdn[index].as_ref().ok_or(Error::IdentityMismatch)?;
                if state.values().len() != 786432 || state.history().len() != 30720 {
                    return Err(Error::InvalidDimension);
                }
                gdn.extend_from_slice(state.values());
                gdn.extend_from_slice(state.history());
                gc += 1;
            } else {
                if !s.qsa_layers[index] || s.gdn_layers[index] {
                    return Err(Error::IdentityMismatch);
                }
                let state = s.qsa[index].as_ref().ok_or(Error::IdentityMismatch)?;
                let (k, v, pooled, tail, d) = state.oracle_capture_parts()?;
                super::super::oracle_capture::file_bytes(&format!("layer{index}.k.f16"), &k)?;
                super::super::oracle_capture::file_bytes(&format!("layer{index}.v.f16"), &v)?;
                super::super::oracle_capture::file_f32(&format!("layer{index}.pooled.f32"), &pooled)?;
                tails.extend_from_slice(&tail);
                dead.extend_from_slice(&d);
                // Original native append changes initialized -1 only upon completed block (pos 3).
                // Fixed prefixes 1/2 have no independent candidate block-pos storage; normalize metadata only.
                blocks.push((-1i32).to_le_bytes());
                qc += 1;
            }
        }
        if gc != 36 || qc != 12 {
            return Err(Error::InvalidDimension);
        }
        super::super::oracle_capture::file_f32("gdn_recurrence_conv.f32", &gdn)?;
        super::super::oracle_capture::file_f32(
            "ple_history.f32",
            s.ple
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .oracle_history(),
        )?;
        super::super::oracle_capture::file_f32("qsa_tail.f32", &tails)?;
        super::super::oracle_capture::file_f32("qsa_dead.f32", &dead)?;
        super::super::oracle_capture::file_bytes("qsa_block_pos.i32", &blocks.concat())?;
        super::super::oracle_capture::file_bytes("next_position.i64", &s.next_position.to_le_bytes())?;
        let tokens: [i32; 2] = [0, 1];
        super::super::oracle_capture::file_bytes(
            "tokens.i32",
            &tokens[..(position + 1) as usize]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        super::super::oracle_capture::file_bytes(
            "ple_prev.i32",
            &s.predecessors
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        Ok(())
    }
    pub(crate) fn test_reset_replay_snapshot(
        &self,
        binding: &ModelBinding,
    ) -> Result<ResetReplaySnapshot> {
        if self.owner_thread != std::thread::current().id()
            || !self.binding.matches(&binding.identity())
            || self.layer_count != binding.layer_count()
        {
            return Err(Error::IdentityMismatch);
        }
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        let position = Position::new(
            self.next_position,
            Dimension::new(u64::from(binding.input_constants().context_length()))?,
        )?;
        let layers = Dimension::new(u64::from(self.layer_count))?;
        match &self.ple_state {
            Some(state) if self.ple_required && self.next_position > 0 => {
                state.validate(&self.binding, &self.ple_owner, position)?;
            }
            None if self.next_position == 0 || !self.ple_required => {}
            _ => return Err(Error::IdentityMismatch),
        }
        for index in 0..STATE_CAPACITY {
            match &self.gdn_states[index] {
                Some(state) if self.gdn_layers[index] && self.next_position > 0 => {
                    state.validate(
                        &self.binding,
                        &self.gdn_owner,
                        LayerId::new(index as u64, layers)?,
                        position,
                    )?;
                }
                None if self.next_position == 0 || !self.gdn_layers[index] => {}
                _ => return Err(Error::IdentityMismatch),
            }
            match &self.qsa_states[index] {
                Some(state) if self.qsa_layers[index] && self.next_position > 0 => {
                    state.validate(
                        &self.binding,
                        &self.qsa_owner,
                        LayerId::new(index as u64, layers)?,
                        position,
                    )?;
                }
                None if self.next_position == 0 || !self.qsa_layers[index] => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        Ok(ResetReplaySnapshot {
            binding: self.binding.clone(),
            predecessors: self.predecessors,
            next_position: self.next_position,
            layer_count: self.layer_count,
            ple_required: self.ple_required,
            ple: self.ple_state.clone(),
            gdn_layers: self.gdn_layers,
            gdn: self.gdn_states.clone(),
            qsa_layers: self.qsa_layers,
            qsa: self.qsa_states.clone(),
        })
    }
}
