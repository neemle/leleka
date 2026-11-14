//! Exact whole-output owners for the private adaptive resident producer.
//! Storage and successful callback counts are not row or finite certificates.
use crate::model_binding::weight_binding::BindingIdentity;
use crate::qwen_forward::contract::{Error, Result};
use crate::qwen_forward::qsa_index::driver_error;
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::cell::{Cell, RefCell};

pub(in crate::qwen_forward) const ROUTED_OUTPUT_BANK_BYTES: usize = 37_273_600;
const RESERVE: usize = 128 * 1024 * 1024;
const METADATA_LIMIT: usize = 64 * 1024;
const MAX_COLUMNS: usize = 64;
const ROLES: usize = 4;
const ROLE_BYTES: [usize; ROLES] = [2560, 2560, 2560, 10240];

pub(in crate::qwen_forward) struct RoutedOutputBank<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    // Fixed initialized metadata: no growth or fallible heap during a loan.
    slots: RefCell<[Option<DeviceBuffer<'ctx>>; MAX_COLUMNS * ROLES]>,
    failed: Cell<bool>,
    completed: Cell<u64>,
}

impl<'ctx> RoutedOutputBank<'ctx> {
    pub(in crate::qwen_forward) fn new(binding: BindingIdentity, context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::admit(context)?;
        let mut bank = Self {
            binding,
            context,
            slots: RefCell::new(std::array::from_fn(|_| None)),
            failed: Cell::new(false),
            completed: Cell::new(0),
        };
        bank.allocate_all()?;
        Ok(bank)
    }

    fn admit(context: &Context<'_>) -> Result<()> {
        if context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if Self::metadata_extent() > METADATA_LIMIT {
            return Err(Error::InputAllocation);
        }
        let needed = ROUTED_OUTPUT_BANK_BYTES.checked_add(RESERVE).ok_or(Error::Overflow)?;
        if context.allocated_bytes().checked_add(needed).is_none_or(|n| n > context.budget_bytes()) {
            return Err(Error::InputAllocation);
        }
        let (free, _) = context.memory_info().map_err(driver_error)?;
        if free < needed {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }

    fn allocate_all(&mut self) -> Result<()> {
        let mut actual = 0usize;
        for columns in 1..=MAX_COLUMNS {
            for (role, per_column) in ROLE_BYTES.into_iter().enumerate() {
                let bytes = per_column * columns;
                match self.context.allocate(bytes) {
                    Ok(buffer) => {
                        self.slots.get_mut()[(columns - 1) * ROLES + role] = Some(buffer);
                        actual += bytes;
                    }
                    Err(error) => {
                        let primary = driver_error(error);
                        // drain attempts every partial owner; its error never
                        // replaces the allocation that prevented publication.
                        let _ = self.drain();
                        return Err(primary);
                    }
                }
            }
        }
        if actual != ROUTED_OUTPUT_BANK_BYTES {
            let _ = self.drain();
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    fn metadata_extent() -> usize {
        // Includes the fixed slots and a possible enclosing Rc's two counters.
        // BindingIdentity's existing shared allocation is not duplicated here.
        std::mem::size_of::<Self>() + 2 * std::mem::size_of::<usize>()
    }

    pub(in crate::qwen_forward) fn metadata_bytes(&self) -> usize {
        Self::metadata_extent()
    }

    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        ROUTED_OUTPUT_BANK_BYTES
    }

    pub(in crate::qwen_forward) fn is_failed(&self) -> bool {
        self.failed.get() || self.context.is_poisoned()
    }

    pub(in crate::qwen_forward) fn validate(&self, binding: &BindingIdentity, context: &Context<'_>) -> Result<()> {
        if !self.binding.matches(binding) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if self.is_failed() {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }

    /// The internal producer must retain these exact owners, fully overwrite
    /// each whole extent, and drain/copy/finish/current-row-check before return.
    /// Driver admission validates actual buffer Contexts before commands. No
    /// callback may replace, release, or publish a buffer outside this loan.
    pub(in crate::qwen_forward) fn with_outputs<R>(
        &self,
        context: &Context<'_>,
        columns: usize,
        execute: impl FnOnce([&mut DeviceBuffer<'ctx>; ROLES]) -> Result<R>,
    ) -> Result<R> {
        let next = self.admit_loan(context, columns)?;
        let mut loan = self.slots.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        let start = (columns - 1) * ROLES;
        let roles: &mut [Option<DeviceBuffer<'ctx>>; ROLES] =
            (&mut loan[start..start + ROLES]).try_into().map_err(|_| Error::IdentityMismatch)?;
        self.check_role_extents(roles, columns)?;
        let [gate, up, hidden, down] = roles;
        let result = execute([
            gate.as_mut().ok_or(Error::IdentityMismatch)?,
            up.as_mut().ok_or(Error::IdentityMismatch)?,
            hidden.as_mut().ok_or(Error::IdentityMismatch)?,
            down.as_mut().ok_or(Error::IdentityMismatch)?,
        ]);
        self.settle_loan(context, result, next)
    }

    fn admit_loan(&self, context: &Context<'_>, columns: usize) -> Result<u64> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if self.is_failed() {
            return Err(Error::CudaExecution);
        }
        if !(1..=MAX_COLUMNS).contains(&columns) {
            return Err(Error::InvalidDimension);
        }
        self.completed.get().checked_add(1).ok_or(Error::Overflow)
    }

    fn check_role_extents(&self, roles: &[Option<DeviceBuffer<'ctx>>; ROLES], columns: usize) -> Result<()> {
        for (slot, per_column) in roles.iter().zip(ROLE_BYTES) {
            if slot.as_ref().is_none_or(|buffer| buffer.len() != per_column * columns) {
                self.failed.set(true);
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }

    fn settle_loan<R>(&self, context: &Context<'_>, result: Result<R>, next: u64) -> Result<R> {
        if context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        // Numeric refusal on a healthy, genuinely drained Context remains
        // reusable; neither refusal nor storage grants packet coverage.
        if result.is_ok() {
            if self.is_failed() {
                return Err(Error::CudaExecution);
            }
            self.completed.set(next);
        }
        result
    }

    #[cfg(test)]
    pub(in crate::qwen_forward) fn completed_callbacks(&self) -> u64 {
        self.completed.get()
    }

    fn drain(&mut self) -> Result<()> {
        let mut primary = if self.is_failed() { Some(Error::CudaExecution) } else { None };
        for slot in self.slots.get_mut() {
            if let Some(buffer) = slot.take()
                && let Err(error) = buffer.release()
            {
                self.failed.set(true);
                if primary.is_none() {
                    primary = Some(driver_error(error));
                }
            }
        }
        // The driver retains uncertain/free-failed device charges until actual
        // Context destruction. Taking an owner is never credited as a free.
        primary.map_or(Ok(()), Err)
    }

    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.drain()
    }
}

impl Drop for RoutedOutputBank<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}
