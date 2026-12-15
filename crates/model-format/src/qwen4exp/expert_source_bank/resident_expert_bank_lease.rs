//! Read-only lease on the resident expert banks: Qwen4ExpArtifact hands out a ResidentExpertBankLease or member
//! after rechecking the catalog and source, and ResidentExpertBankSpan exposes one expert's bytes and role.

use super::{
    BindingError, LayerRole, Qwen4ExpArtifact, Rc, ResidentExpertBank, ResidentExpertBankLease,
    ResidentExpertBankMember, ResidentExpertBankSpan, ResolvedTensor, SOURCE_CAP, TensorRole, plan_stream_rows, slot,
};

impl Qwen4ExpArtifact {
    /// Short actual artifact borrow; result owns all existing allocations.
    pub fn resident_expert_bank_lease(&self) -> Result<ResidentExpertBankLease, BindingError> {
        let bank = self.resident_experts.as_ref().ok_or(BindingError::Role("resident_expert_source_absent"))?;
        if !bank_directory_ok(bank) {
            return Err(BindingError::Geometry("resident_expert_directory"));
        }
        for (number, member) in bank.banks.iter().enumerate() {
            let tensor =
                self.roles.get(&member.descriptor.role).ok_or(BindingError::Geometry("resident_expert_descriptor"))?;
            if slot(member.descriptor.role)? != number {
                return Err(BindingError::Geometry("resident_expert_directory"));
            }
            bank.tensor(member.descriptor.role, tensor)?;
            self.expert_file().validate_retained_tensor(&member.tensor).map_err(BindingError::Io)?;
        }
        Ok(ResidentExpertBankLease { banks: Rc::clone(&bank.banks), report: bank.report() })
    }
    /// Rechecks real catalog membership/current sameFD before releasing borrow.
    pub fn resident_expert_bank_member(
        &self,
        lease: &ResidentExpertBankLease,
        layer: u8,
        role: LayerRole,
    ) -> Result<ResidentExpertBankMember, BindingError> {
        let bank = self.resident_experts.as_ref().ok_or(BindingError::Role("resident_expert_source_absent"))?;
        if !Rc::ptr_eq(&bank.banks, &lease.banks) || lease.banks.len() != bank.report.bank_count as usize {
            return Err(BindingError::Geometry("resident_expert_directory"));
        }
        let role = TensorRole::Layer { layer, role };
        let number = slot(role)?;
        let resolved = self.roles.get(&role).ok_or(BindingError::Geometry("resident_expert_descriptor"))?;
        bank.tensor(role, resolved)?;
        let member = &lease.banks[number];
        self.expert_file().validate_retained_tensor(&member.tensor).map_err(BindingError::Io)?;
        Ok(ResidentExpertBankMember { descriptor: member.descriptor, tensor: Rc::clone(&member.tensor) })
    }
}
/// The bank holds every member it reported and charged no more than the source cap.
fn bank_directory_ok(bank: &ResidentExpertBank) -> bool {
    bank.banks.len() == bank.report.bank_count as usize && bank.report.charged_bytes <= SOURCE_CAP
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
        self.member.descriptor == member.descriptor && Rc::ptr_eq(&self.member.tensor, &member.tensor)
    }
}
impl ResidentExpertBank {
    pub(in super::super) fn span(
        &self,
        role: TensorRole,
        tensor: &ResolvedTensor,
        expert: u32,
    ) -> Result<ResidentExpertBankSpan, BindingError> {
        self.tensor(role, tensor)?;
        let rows = match tensor.dimensions.as_slice() {
            &[_, rows, experts] if u64::from(expert) < experts => rows,
            _ => return Err(BindingError::Range("resident_expert")),
        };
        let (offset, length) = plan_stream_rows(tensor, role, 0, rows, Some(u64::from(expert)))?;
        let offset = usize::try_from(offset).map_err(|_| BindingError::Range("resident_expert"))?;
        let length = usize::try_from(length).map_err(|_| BindingError::Range("resident_expert"))?;
        let bank = &self.banks[slot(role)?];
        if offset.checked_add(length).is_none_or(|end| end > bank.tensor.retained_bytes().len()) {
            return Err(BindingError::Range("resident_expert"));
        }
        Ok(ResidentExpertBankSpan {
            member: ResidentExpertBankMember { descriptor: bank.descriptor, tensor: Rc::clone(&bank.tensor) },
            expert,
            offset,
            length,
        })
    }
}
