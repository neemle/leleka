//! Moved out of the parent file by STRA-338 (same module path as before).

use super::*;
use std::cell::RefCell;

const MOE_OPERATIONS: [Operation; 4] = [
    Operation::MoeSwiglu,
    Operation::MoeSharedScalar,
    Operation::MoeSharedScale,
    Operation::MoeCombine,
];

#[derive(Default)]
struct Mock {
    trace: RefCell<Vec<&'static str>>,
    faults: Vec<&'static str>,
    poison: Cell<bool>,
    retained: Cell<usize>,
}
impl Mock {
    fn fault(faults: &[&'static str]) -> Self {
        Self {
            faults: faults.to_vec(),
            ..Self::default()
        }
    }
    fn call(&self, operation: &'static str) -> Result<()> {
        self.trace.borrow_mut().push(operation);
        if self.faults.contains(&operation) {
            Err(Error::Driver {
                operation,
                code: 71,
            })
        } else {
            Ok(())
        }
    }
}
impl Backend for Mock {
    fn poisoned(&self) -> bool {
        self.poison.get()
    }
    fn poison(&self) {
        self.poison.set(true);
    }
    fn retain_driver(&self) {
        self.retained.set(self.retained.get() + 1);
    }
    fn push(&self) -> Result<()> {
        self.call("push")
    }
    fn restore(&self) -> Result<()> {
        self.call("restore")
    }
    fn load(&self, _: &Asset) -> Result<ffi::ModuleHandle> {
        self.call("load")?;
        ffi::ModuleHandle::qwen_success(if self.faults.contains(&"null_module") {
            0
        } else {
            11
        })
    }
    fn resolve(
        &self,
        _: ffi::ModuleHandle,
        operation: Operation,
    ) -> Result<ffi::FunctionHandle> {
        self.call("lookup")?;
        if operation == Operation::MtpDenseMerge && self.faults.contains(&"lookup_merge") {
            return Err(error("lookup_merge"));
        }
        ffi::FunctionHandle::qwen_success(if self.faults.contains(&"null_function") {
            0
        } else {
            22
        })
    }
    fn unload(&self, _: ffi::ModuleHandle) -> Result<()> {
        self.call("unload")
    }
    fn launch(&self, _: ffi::FunctionHandle, _: Operation, _: &mut Arguments) -> Result<()> {
        self.call("launch")
    }
    fn synchronize(&self) -> Result<()> {
        self.call("sync")
    }
}
fn arguments(op: Operation) -> Arguments {
    Arguments::new(
        op,
        [
            0x1000000, 0x2000000, 0x3000000, 0x4000000, 0x5000000, 0x6000000, 0x7000000,
            0x8000000, 0x9000000,
        ]
        .map(ffi::BufferHandle::synthetic),
        1e-6,
    )
}
fn ready(cache: &Cache) -> usize {
    cache.slots.iter().filter(|s| s.get().is_some()).count()
}
fn error(operation: &'static str) -> Error {
    Error::Driver {
        operation,
        code: 71,
    }
}
fn nested(primary: Error, secondary: Error) -> Error {
    Error::Multiple {
        primary: Box::new(primary),
        secondary: Box::new(secondary),
    }
}

#[path = "tests/full_s2_bank_extent.rs"]
mod full_s2_bank_extent;
#[path = "tests/qsa_new_slots_keep_atomic.rs"]
mod qsa_new_slots_keep_atomic;
#[path = "tests/moe_new_preflight_requires_exact.rs"]
mod moe_new_preflight_requires_exact;
#[path = "tests/qwen_attempted_launch_always_syncs.rs"]
mod qwen_attempted_launch_always_syncs;
#[path = "tests/qwen_actual_owner_poison_missing.rs"]
mod qwen_actual_owner_poison_missing;
