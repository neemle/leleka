//! Moved out of the parent module by STRA-338: impl Qwen4ExpArtifact, impl ResidentExpertBankSpan, impl ResidentExpertBank.

#[allow(unused_imports)]
use super::*;

impl Qwen4ExpArtifact {
    /// Short actual artifact borrow; result owns all144 existing allocations.
    pub fn resident_expert_bank_lease(&self) -> Result<ResidentExpertBankLease, BindingError> {
        let bank = self
            .resident_experts
            .as_ref()
            .ok_or(BindingError::Role("resident_expert_source_absent"))?;
        if bank.banks.len() != BANKS
            || bank.report.bank_count != BANKS as u32
            || bank.report.charged_bytes > SOURCE_CAP
        {
            return Err(BindingError::Geometry("resident_expert_directory"));
        }
        for (number, member) in bank.banks.iter().enumerate() {
            let tensor = self
                .roles
                .get(&member.descriptor.role)
                .ok_or(BindingError::Geometry("resident_expert_descriptor"))?;
            if slot(member.descriptor.role)? != number {
                return Err(BindingError::Geometry("resident_expert_directory"));
            }
            bank.tensor(member.descriptor.role, tensor)?;
            self.shards[0]
                .validate_retained_tensor(&member.tensor)
                .map_err(BindingError::Io)?;
        }
        Ok(ResidentExpertBankLease {
            banks: Rc::clone(&bank.banks),
            report: bank.report(),
        })
    }
    /// Rechecks real catalog membership/current sameFD before releasing borrow.
    pub fn resident_expert_bank_member(
        &self,
        lease: &ResidentExpertBankLease,
        layer: u8,
        role: LayerRole,
    ) -> Result<ResidentExpertBankMember, BindingError> {
        let bank = self
            .resident_experts
            .as_ref()
            .ok_or(BindingError::Role("resident_expert_source_absent"))?;
        if !Rc::ptr_eq(&bank.banks, &lease.banks) || lease.banks.len() != BANKS {
            return Err(BindingError::Geometry("resident_expert_directory"));
        }
        let role = TensorRole::Layer { layer, role };
        let number = slot(role)?;
        let resolved = self
            .roles
            .get(&role)
            .ok_or(BindingError::Geometry("resident_expert_descriptor"))?;
        bank.tensor(role, resolved)?;
        let member = &lease.banks[number];
        self.shards[0]
            .validate_retained_tensor(&member.tensor)
            .map_err(BindingError::Io)?;
        Ok(ResidentExpertBankMember {
            descriptor: member.descriptor,
            tensor: Rc::clone(&member.tensor),
        })
    }
}
impl ResidentExpertBankSpan {
    pub fn bytes(&self) -> &[u8] {
        &self.member.bytes()[self.offset..self.offset + self.length]
    }
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn expert(&self) -> u32 {
        self.expert
    }
    pub fn role(&self) -> TensorRole {
        self.member.role()
    }
    pub fn raw_kind(&self) -> u32 {
        self.member.raw_kind()
    }
    /// The bytes are a read-only shared mapping of the verified shard (the low-RAM source), so a read
    /// may fault the page in from the file.
    pub fn file_mapped(&self) -> bool {
        self.member.file_mapped()
    }
    pub fn belongs_to(&self, member: &ResidentExpertBankMember) -> bool {
        self.member.descriptor == member.descriptor
            && Rc::ptr_eq(&self.member.tensor, &member.tensor)
    }
}
impl ResidentExpertBank {
    pub(in super::super) fn span(
        &self,
        role: TensorRole,
        tensor: &ResolvedTensor,
        expert: u32,
    ) -> Result<ResidentExpertBankSpan, BindingError> {
        if expert >= 512 {
            return Err(BindingError::Range("resident_expert"));
        }
        self.tensor(role, tensor)?;
        let rows = if matches!(
            role,
            TensorRole::Layer {
                role: LayerRole::FfnDownExperts,
                ..
            }
        ) {
            2560
        } else {
            640
        };
        let (offset, length) = plan_stream_rows(tensor, role, 0, rows, Some(u64::from(expert)))?;
        let offset = usize::try_from(offset).map_err(|_| BindingError::Range("resident_expert"))?;
        let length = usize::try_from(length).map_err(|_| BindingError::Range("resident_expert"))?;
        let bank = &self.banks[slot(role)?];
        if offset
            .checked_add(length)
            .is_none_or(|end| end > bank.tensor.retained_bytes().len())
        {
            return Err(BindingError::Range("resident_expert"));
        }
        Ok(ResidentExpertBankSpan {
            member: ResidentExpertBankMember {
                descriptor: bank.descriptor,
                tensor: Rc::clone(&bank.tensor),
            },
            expert,
            offset,
            length,
        })
    }
}
