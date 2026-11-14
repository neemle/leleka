//! Completion view of a routed resident queue run (which stage refused, the usable hidden and down products)
//! and bring-up of the queue: budget check, buffer allocation and warming of the grouped and finite kernels.

use super::{
    CHARGE, Context, DeviceBuffer, Error, FixedOperation, Q8, RESERVE, Result, RoutedResidentCompletion,
    RoutedResidentQueue, RoutedResidentRefusal, STATUS, TABLE, combine,
};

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
        if self.allocated.get().checked_add(CHARGE).is_none_or(|v| v > self.budget)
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
        match owner.init_resources() {
            Ok(()) => Ok(owner),
            Err(primary) => combine(Err(primary), owner.close()),
        }
    }
}
impl<'ctx> RoutedResidentQueue<'ctx> {
    /// Allocates the table, Q8 and status buffers, warms the kernels under the context guard and re-checks memory.
    fn init_resources(&mut self) -> Result<()> {
        let context = self.context;
        self.table = Some(context.allocate(TABLE)?);
        self.q8 = Some(context.allocate(Q8)?);
        self.status = Some(context.allocate(STATUS)?);
        let guard = context.enter()?;
        let load = self.load_kernels();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        combine(load, pop)?;
        self.handles()?;
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn load_kernels(&mut self) -> Result<()> {
        let context = self.context;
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
            context.fixed_kernel(operation)?;
        }
        let module = context.driver.api.load_mmq_resident()?;
        self.module = Some(module);
        self.finite = Some([
            context.driver.api.mmq_resident_function(module, 0)?,
            context.driver.api.mmq_resident_function(module, 1)?,
        ]);
        Ok(())
    }
}
