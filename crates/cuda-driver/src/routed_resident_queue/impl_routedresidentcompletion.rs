//! Moved out of the parent module by STRA-338: impl RoutedResidentCompletion, impl Context.

#[allow(unused_imports)]
use super::*;

impl<'loan, 'buffer, 'ctx> RoutedResidentCompletion<'loan, 'buffer, 'ctx> {
    pub fn numerical_refusal(&self) -> Option<RoutedResidentRefusal> {
        [
            RoutedResidentRefusal::Gate,
            RoutedResidentRefusal::Up,
            RoutedResidentRefusal::Hidden,
            RoutedResidentRefusal::DownQuant,
            RoutedResidentRefusal::Down,
        ]
        .into_iter()
        .zip(self.flags)
        .find_map(|(stage, flag)| (flag != 0).then_some(stage))
    }
    pub fn completed_hidden(&self) -> Option<&DeviceBuffer<'buffer>> {
        (!self.owner.is_failed() && self.flags[..3] == [0; 3]).then_some(self.hidden)
    }
    pub fn completed_down(&self) -> Option<&DeviceBuffer<'buffer>> {
        (!self.owner.is_failed() && self.numerical_refusal().is_none()).then_some(self.down)
    }
}
impl<'ctx> Context<'ctx> {
    pub fn routed_resident_queue(&'ctx self) -> Result<RoutedResidentQueue<'ctx>> {
        if self.is_poisoned() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if self
            .allocated
            .get()
            .checked_add(CHARGE)
            .is_none_or(|v| v > self.budget)
            || self.memory_info()?.0 < CHARGE + RESERVE
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = RoutedResidentQueue {
            context: self,
            table: None,
            q8: None,
            status: None,
            module: None,
            finite: None,
            failed: false,
        };
        let operation = (|| {
            owner.table = Some(self.allocate(TABLE)?);
            owner.q8 = Some(self.allocate(Q8)?);
            owner.status = Some(self.allocate(STATUS)?);
            let guard = self.enter()?;
            let load = (|| {
                // Original modules are actor-owned/cached. Warm them before lazy fills.
                for operation in [
                    FixedOperation::GroupedIq3,
                    FixedOperation::GroupedIq2,
                    FixedOperation::GroupedIq3S,
                    FixedOperation::GroupedIq3SNc4,
                    FixedOperation::GroupedIq4Xs,
                    FixedOperation::GroupedIq4XsNc4,
                    FixedOperation::GroupedSwiglu,
                    FixedOperation::CommonQuantize,
                    FixedOperation::GroupedDownIq4,
                    FixedOperation::GroupedDownQ2,
                ] {
                    self.fixed_kernel(operation)?;
                }
                let module = self.driver.api.load_mmq_resident()?;
                owner.module = Some(module);
                owner.finite = Some([
                    self.driver.api.mmq_resident_function(module, 0)?,
                    self.driver.api.mmq_resident_function(module, 1)?,
                ]);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                self.poisoned.set(true);
            }
            combine(load, pop)?;
            owner.handles()?;
            if self.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        match operation {
            Ok(()) => Ok(owner),
            Err(primary) => combine(Err(primary), owner.close()),
        }
    }
}
