//! Explicit admission on an unpublished selected binding. Raw source bytes only.
use super::{InputBindingError, InputResult, LayerRole, ModelBinding};
use crate::ple_source::gguf_ple_admitted;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use leleka_cuda_driver::MmqWorkspace;
use leleka_model_format::qwen4exp::{ResidentExpertSourceError, ResidentExpertSourceReport};

impl ModelBinding {
    /// A binding without a KAR archive (PLE rows from the GGUF shard, `qwen4exp-native-mtp-v1`) may take the expert
    /// bank too where the shard is an admitted PLE source (`gguf_ple_admitted`); otherwise a binding needs both
    /// providers.
    fn has_ple_source(&self) -> bool {
        self.kar_ple.is_some() || gguf_ple_admitted(&self.settings, self.serving().kernel_set)
    }

    /// Root invokes this on its fresh mutable selected binding after actual
    /// KAR/MTP admission, before Driver, preload, sessions or Ready publication.
    /// The mutable loan excludes binding/source loans; fresh session placement
    /// remains the selected caller contract (sessions retain an identity Rc).
    pub(crate) fn load_resident_expert_source(&mut self) -> InputResult<ResidentExpertSourceReport> {
        if !self.has_ple_source() || self.mtp.is_none() {
            return Err(InputBindingError::Metadata);
        }
        self.mtp_weights()?;
        self.artifact.get_mut().load_resident_expert_source().map_err(|error| match error {
            ResidentExpertSourceError::Geometry => InputBindingError::Geometry,
            ResidentExpertSourceError::AlreadyEnabled => InputBindingError::Metadata,
            ResidentExpertSourceError::Allocation | ResidentExpertSourceError::MemoryAdmission => {
                InputBindingError::Allocation
            }
            ResidentExpertSourceError::Read(_) => InputBindingError::Read,
        })
    }
    /// The low-RAM form of `load_resident_expert_source`: the same banks as read-only shared mappings of shard 0
    /// (the Original's `--mmap-experts`, GGUF in place). Same preconditions; no RAM is committed for the experts.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub(crate) fn load_mapped_expert_source(&mut self) -> InputResult<ResidentExpertSourceReport> {
        if !self.has_ple_source() || self.mtp.is_none() {
            return Err(InputBindingError::Metadata);
        }
        self.mtp_weights()?;
        self.artifact.get_mut().load_mapped_expert_source().map_err(|error| match error {
            ResidentExpertSourceError::Geometry => InputBindingError::Geometry,
            ResidentExpertSourceError::AlreadyEnabled => InputBindingError::Metadata,
            ResidentExpertSourceError::Allocation | ResidentExpertSourceError::MemoryAdmission => {
                InputBindingError::Allocation
            }
            ResidentExpertSourceError::Read(_) => InputBindingError::Read,
        })
    }
    pub(crate) fn resident_expert_source_report(&self) -> InputResult<Option<ResidentExpertSourceReport>> {
        let artifact = self.artifact.try_borrow().map_err(|_| InputBindingError::Busy)?;
        Ok(artifact.resident_expert_source_report())
    }
}

impl ModelBinding {
    /// Consume the opaque same-FD digest capture only at the original selected
    /// post-KAR/MTP/profile bank boundary, on a fresh unpublished binding.
    pub(crate) fn adopt_resident_expert_capture(
        &mut self,
        capture: leleka_model_format::qwen4exp::ProvisionalExpertSource,
    ) -> InputResult<ResidentExpertSourceReport> {
        if !self.has_ple_source() || self.mtp.is_none() {
            return Err(InputBindingError::Metadata);
        }
        self.mtp_weights()?;
        self.artifact.get_mut().adopt_resident_expert_capture(capture).map_err(|error| match error {
            ResidentExpertSourceError::Geometry => InputBindingError::Geometry,
            ResidentExpertSourceError::AlreadyEnabled => InputBindingError::Metadata,
            ResidentExpertSourceError::Allocation | ResidentExpertSourceError::MemoryAdmission => {
                InputBindingError::Allocation
            }
            ResidentExpertSourceError::Read(_) => InputBindingError::Read,
        })
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl ModelBinding {
    /// Tells `workspace`, before its group bank is enabled, the form the routed experts of weight files are served
    /// in: formats it serves only when told to.
    pub(crate) fn select_routed_expert_formats(&self, workspace: &mut MmqWorkspace<'_>) -> InputResult<()> {
        let artifact = self.artifact.try_borrow().map_err(|_| InputBindingError::Busy)?;
        if let Some(form) = artifact.served_expert_form() {
            workspace.serve_weight_file_experts(form);
        }
        Ok(())
    }

    pub(crate) fn retained_expert_bank_members(&self) -> InputResult<RetainedExpertBankMembers> {
        let artifact = self.artifact.try_borrow().map_err(|_| InputBindingError::Busy)?;
        let lease = artifact.resident_expert_bank_lease().map_err(|_| InputBindingError::Read)?;
        let mut members = Vec::new();
        let layers = u8::try_from(self.layer_count()).map_err(|_| InputBindingError::Geometry)?;
        members.try_reserve_exact(3 * layers as usize).map_err(|_| InputBindingError::Allocation)?;
        for layer in 0..layers {
            for role in [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts] {
                members.push(
                    artifact.resident_expert_bank_member(&lease, layer, role).map_err(|_| InputBindingError::Read)?,
                );
            }
        }
        Ok((lease, members))
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type RetainedExpertBankMembers = (
    leleka_model_format::qwen4exp::ResidentExpertBankLease,
    Vec<leleka_model_format::qwen4exp::ResidentExpertBankMember>,
);
