//! Moved out of the parent module by STRA-338: impl Context, fn aligned_copy_enabled.

#[allow(unused_imports)]
use super::*;

impl Context<'_> {
    pub fn mapped_expert_bank<'ctx>(
        &'ctx self,
        lease: ResidentExpertBankLease,
        members: Vec<ResidentExpertBankMember>,
    ) -> Result<MappedExpertBank<'ctx>> {
        if lease.bank_count() != BANKS || members.len() != BANKS {
            return Err(Error::InvalidSize);
        }
        let page = api::page_size()?;
        let pageable = lease.file_mapped();
        if members.iter().any(|m| m.file_mapped() != pageable) {
            return Err(Error::InvalidSize);
        }
        let mut ranges = Vec::new();
        ranges
            .try_reserve_exact(BANKS)
            .map_err(|_| Error::HostAllocation)?;
        let mut extra = 0usize;
        for (n, member) in members.iter().enumerate() {
            let role = match n % 3 {
                0 => LayerRole::FfnGateExperts,
                1 => LayerRole::FfnUpExperts,
                _ => LayerRole::FfnDownExperts,
            };
            if !member.belongs_to_lease(&lease)
                || member.role()
                    != (TensorRole::Layer {
                        layer: (n / 3) as u8,
                        role,
                    })
                || member.bytes().is_empty()
                || !member.bytes().len().is_multiple_of(512 * 16)
            {
                return Err(Error::InvalidSize);
            }
            let start = member.bytes().as_ptr() as usize;
            if !start.is_multiple_of(16) {
                return Err(Error::InvalidSize);
            }
            let end = start
                .checked_add(member.bytes().len())
                .ok_or(Error::InvalidSize)?;
            let rounded_start = start & !(page - 1);
            let rounded_end = end.checked_add(page - 1).ok_or(Error::InvalidSize)? & !(page - 1);
            if ranges
                .iter()
                .any(|&(a, b)| rounded_start < b && a < rounded_end)
            {
                return Err(Error::OutputAliasesInput);
            }
            extra = extra
                .checked_add(rounded_end - rounded_start - member.bytes().len())
                .ok_or(Error::BudgetExceeded)?;
            ranges.push((rounded_start, rounded_end));
        }
        // Registered exact ptr/len only; rounded pages are accounted and checked
        // for overlap, never exposed as owned bytes or a broader device range.
        let member_capacity = members.capacity();
        let mut banks = Vec::new();
        banks
            .try_reserve_exact(BANKS)
            .map_err(|_| Error::HostAllocation)?;
        let metadata = member_capacity
            .checked_mul(size_of::<ResidentExpertBankMember>())
            .and_then(|n| n.checked_add(banks.capacity() * size_of::<RegisteredBank>()))
            .and_then(|n| n.checked_add(ranges.capacity() * size_of::<(usize, usize)>()))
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
        for member in members {
            banks.push(RegisteredBank {
                member,
                alias: 0,
                registered: false,
            });
        }
        let mut owner = MappedExpertBank {
            context: self,
            lease,
            banks,
            api: None,
            page_charge: extra,
            closed: false,
            pageable,
            resident: std::cell::RefCell::new(Vec::new()),
        };
        let guard = self.enter()?;
        let operation = (|| {
            owner.api = Some(api::MappedApi::load()?);
            if owner.pageable {
                return Ok(());
            }
            for bank in &mut owner.banks {
                owner
                    .api
                    .as_ref()
                    .expect("actual loaded ABI")
                    .register_bank(bank.member.bytes())?;
                bank.registered = true;
                bank.alias = owner
                    .api
                    .as_ref()
                    .expect("actual loaded ABI")
                    .bank_alias(bank.member.bytes())?;
            }
            Ok(())
        })();
        if matches!(&operation, Err(Error::Driver { .. })) {
            self.poisoned.set(true);
        }
        let result = combine(operation, guard.finish());
        match result {
            Ok(()) => Ok(owner),
            Err(primary) => combine(Err(primary), owner.close_inner()),
        }
    }
}
/// `LELEKA_PREFILL_ALIGNED_COPY=0` turns the page-aligned expert copies off (the A/B switch; default on).
pub(crate) fn aligned_copy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_PREFILL_ALIGNED_COPY").map_or(true, |v| v != "0"))
}
