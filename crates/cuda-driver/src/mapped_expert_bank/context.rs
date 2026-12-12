//! Opening a MappedExpertBank on a Context: checks the lease and member banks, plans page ranges and the budget
//! charge, loads the mapped driver ABI and registers each bank for a device alias; also the aligned-copy A/B switch.

use super::{
    BANKS, Context, Error, LayerRole, MappedExpertBank, RegisteredBank, ResidentExpertBankLease,
    ResidentExpertBankMember, Result, SOURCE_CAP, TensorRole, api, combine, size_of,
};

impl Context<'_> {
    pub fn mapped_expert_bank<'ctx>(
        &'ctx self,
        lease: ResidentExpertBankLease,
        members: Vec<ResidentExpertBankMember>,
    ) -> Result<MappedExpertBank<'ctx>> {
        let (page, pageable) = Self::check_bank_inputs(&lease, &members)?;
        let (ranges, extra) = Self::bank_ranges(&lease, &members, page)?;
        let mut banks = Self::reserve_banks(&lease, (members.capacity(), ranges.capacity()), extra)?;
        for member in members {
            banks.push(RegisteredBank { member, alias: 0, registered: false });
        }
        let owner = MappedExpertBank {
            context: self,
            lease,
            banks,
            api: None,
            page_charge: extra,
            closed: false,
            pageable,
            resident: std::cell::RefCell::new(Vec::new()),
        };
        owner.opened()
    }

    /// (page size, whether the banks are pageable file mappings) once the lease and the members agree.
    fn check_bank_inputs(
        lease: &ResidentExpertBankLease,
        members: &[ResidentExpertBankMember],
    ) -> Result<(usize, bool)> {
        if lease.bank_count() == 0
            || lease.bank_count() % 3 != 0
            || lease.bank_count() > BANKS
            || members.len() != lease.bank_count()
        {
            return Err(Error::InvalidSize);
        }
        let page = api::page_size()?;
        let pageable = lease.file_mapped();
        if members.iter().any(|m| m.file_mapped() != pageable) {
            return Err(Error::InvalidSize);
        }
        Ok((page, pageable))
    }

    /// The page-rounded address range of every member, and the extra bytes the rounding adds.
    fn bank_ranges(
        lease: &ResidentExpertBankLease,
        members: &[ResidentExpertBankMember],
        page: usize,
    ) -> Result<(Vec<(usize, usize)>, usize)> {
        let mut ranges = Vec::new();
        ranges.try_reserve_exact(members.len()).map_err(|_| Error::HostAllocation)?;
        let mut extra = 0usize;
        for (n, member) in members.iter().enumerate() {
            let (range, added) = Self::member_range(lease, member, n, (page, &ranges))?;
            extra = extra.checked_add(added).ok_or(Error::BudgetExceeded)?;
            ranges.push(range);
        }
        Ok((ranges, extra))
    }

    fn bank_role(n: usize) -> TensorRole {
        let role = match n % 3 {
            0 => LayerRole::FfnGateExperts,
            1 => LayerRole::FfnUpExperts,
            _ => LayerRole::FfnDownExperts,
        };
        TensorRole::Layer { layer: (n / 3) as u8, role }
    }

    /// The member holds one or more whole experts, each a multiple of 16 bytes.
    fn whole_experts(member: &ResidentExpertBankMember) -> bool {
        member.experts() > 0 && !member.bytes().is_empty() && member.bytes().len().is_multiple_of(member.experts() * 16)
    }

    /// The page-rounded range of member `n` and the bytes the rounding adds; it may not overlap a prior range.
    fn member_range(
        lease: &ResidentExpertBankLease,
        member: &ResidentExpertBankMember,
        n: usize,
        (page, ranges): (usize, &[(usize, usize)]),
    ) -> Result<((usize, usize), usize)> {
        if !member.belongs_to_lease(lease)
            || member.role() != Self::bank_role(n)
            || !Self::whole_experts(member)
        {
            return Err(Error::InvalidSize);
        }
        let start = member.bytes().as_ptr() as usize;
        if !start.is_multiple_of(16) {
            return Err(Error::InvalidSize);
        }
        let end = start.checked_add(member.bytes().len()).ok_or(Error::InvalidSize)?;
        let rounded_start = start & !(page - 1);
        let rounded_end = end.checked_add(page - 1).ok_or(Error::InvalidSize)? & !(page - 1);
        if ranges.iter().any(|&(a, b)| rounded_start < b && a < rounded_end) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(((rounded_start, rounded_end), rounded_end - rounded_start - member.bytes().len()))
    }

    /// Registered exact ptr/len only; rounded pages are accounted and checked
    /// for overlap, never exposed as owned bytes or a broader device range.
    fn reserve_banks(
        lease: &ResidentExpertBankLease,
        (member_capacity, ranges_capacity): (usize, usize),
        extra: usize,
    ) -> Result<Vec<RegisteredBank>> {
        let mut banks = Vec::new();
        banks.try_reserve_exact(lease.bank_count()).map_err(|_| Error::HostAllocation)?;
        let metadata = member_capacity
            .checked_mul(size_of::<ResidentExpertBankMember>())
            .and_then(|n| n.checked_add(banks.capacity() * size_of::<RegisteredBank>()))
            .and_then(|n| n.checked_add(ranges_capacity * size_of::<(usize, usize)>()))
            .and_then(|n| n.checked_add(size_of::<MappedExpertBank<'_>>() + 2 * size_of::<usize>()))
            .ok_or(Error::BudgetExceeded)?;
        if metadata > 16 * 1024 * 1024
            || usize::try_from(lease.charged_source_bytes())
                .ok()
                .and_then(|n| n.checked_add(extra))
                .and_then(|n| n.checked_add(metadata))
                .is_none_or(|n| n > SOURCE_CAP)
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(banks)
    }
}

impl MappedExpertBank<'_> {
    /// Load the ABI with the context current; a failure unwinds the partly opened bank.
    fn opened(mut self) -> Result<Self> {
        let guard = self.context.enter()?;
        let operation = self.load_banks();
        if matches!(&operation, Err(Error::Driver { .. })) {
            self.context.poisoned.set(true);
        }
        match combine(operation, guard.finish()) {
            Ok(()) => Ok(self),
            Err(primary) => combine(Err(primary), self.close_inner()),
        }
    }

    /// Load the mapped ABI and, for page-locked sources, register every bank and record its device alias.
    fn load_banks(&mut self) -> Result<()> {
        self.api = Some(api::MappedApi::load()?);
        if self.pageable {
            return Ok(());
        }
        for bank in &mut self.banks {
            self.api.as_ref().expect("actual loaded ABI").register_bank(bank.member.bytes())?;
            bank.registered = true;
            bank.alias = self.api.as_ref().expect("actual loaded ABI").bank_alias(bank.member.bytes())?;
        }
        Ok(())
    }
}
/// `LELEKA_PREFILL_ALIGNED_COPY=0` turns the page-aligned expert copies off (the A/B switch; default on).
pub(crate) fn aligned_copy_enabled() -> bool {
    crate::settings::PREFILL_ALIGNED_COPY.get()
}
