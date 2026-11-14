//! Fixed full-vocabulary integer comparison. This is not a model-state capability.
use super::{Context, DeviceBuffer, Error, Rc, Result, combine, ffi};
#[cfg(test)]
use super::Driver;

const WORDS: usize = 248_320;
const SOURCE_BYTES: usize = WORDS * 4;
const GROUP_BYTES: usize = 970 * 12;
const RESULT_BYTES: usize = 12;
pub const HEAD_GREEDY_WORKSPACE_BYTES: usize = GROUP_BYTES + RESULT_BYTES;

pub(crate) fn asset() -> Result<&'static [u8]> {
    let bytes = concat!(include_str!("head_greedy.ptx"), "\0").as_bytes();
    if !bytes[..bytes.len() - 1].is_ascii()
        || bytes[..bytes.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&bytes[..bytes.len() - 1]) != ASSET_SHA
    {
        return Err(Error::InvalidDriverValue("fixed head greedy asset"));
    }
    Ok(bytes)
}

/// Minted only after both full-coverage kernels and completed result transfer.
/// Callers must separately authenticate their model, input and session identity.
pub struct HeadGreedySelection {
    index: u32,
    key: u32,
}
impl HeadGreedySelection {
    pub fn vocabulary_index(&self) -> u32 {
        self.index
    }
    /// Integer comparison key; +/-zero share one key. No logit values are changed.
    pub fn ordered_key(&self) -> u32 {
        self.key
    }
}

/// Exclusive whole-buffer workspace, reserved before pinned/lazy expert fill.
/// Module/shared storage is implicit Driver memory covered by the caller reserve.
pub struct HeadGreedyWorkspace<'ctx> {
    context: &'ctx Context<'ctx>,
    buffers: [Option<DeviceBuffer<'ctx>>; 2],
    module: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; 2]>,
    failed: bool,
}
impl Context<'_> {
    pub fn head_greedy_workspace(&self) -> Result<HeadGreedyWorkspace<'_>> {
        HeadGreedyWorkspace::new(self)
    }
}
impl<'ctx> HeadGreedyWorkspace<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(HEAD_GREEDY_WORKSPACE_BYTES).is_none_or(|bytes| bytes > context.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self { context, buffers: [None, None], module: None, functions: None, failed: false };
        if let Err(primary) = owner.init_resources() {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    fn init_resources(&mut self) -> Result<()> {
        let context = self.context;
        self.buffers[0] = Some(context.allocate(GROUP_BYTES)?);
        self.buffers[1] = Some(context.allocate(RESULT_BYTES)?);
        let guard = context.enter()?;
        let load = self.load_functions();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        combine(load, pop)
    }
    fn load_functions(&mut self) -> Result<()> {
        let api = &self.context.driver.api;
        let module = api.load_head_greedy()?;
        self.module = Some(module);
        self.functions = Some([api.head_greedy_function(module, false)?, api.head_greedy_function(module, true)?]);
        Ok(())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(|buffer| buffer.bytes).sum()
    }
    /// `None` means a completed whole-vocabulary NaN/Inf refusal. No partial
    /// winner escapes. Every group and result is overwritten, including flags.
    pub fn select(&mut self, source: &DeviceBuffer<'_>) -> Result<Option<HeadGreedySelection>> {
        let (functions, [source_handle, group_handle, result_handle]) = self.validate_select(source)?;
        // All stable argument owners and bounded host staging precede commands.
        let mut first = ffi::HeadGreedyArguments::new(source_handle, group_handle);
        let mut second = ffi::HeadGreedyArguments::new(group_handle, result_handle);
        let mut staging = Vec::new();
        staging.try_reserve_exact(RESULT_BYTES).map_err(|_| Error::HostAllocation)?;
        staging.resize(RESULT_BYTES, 0);
        let guard = self.context.enter()?;
        let operation = self.launch_selection(functions, result_handle, (&mut first, &mut second), &mut staging);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        match self.settle_selection((operation, sync, pop), (first, second, staging))? {
            Some(staging) => self.decode_selection(&staging),
            None => Ok(None),
        }
    }
    fn validate_select(&self, source: &DeviceBuffer<'_>) -> Result<([ffi::FunctionHandle; 2], [ffi::BufferHandle; 3])> {
        let functions = self.check_ready(source)?;
        let source_handle = source.handle.ok_or(Error::ContextPoisoned)?;
        source_handle.validate_projection_extent(SOURCE_BYTES, 4)?;
        let (group_handle, result_handle) = self.workspace_handles()?;
        if source_handle.overlaps(SOURCE_BYTES, group_handle, GROUP_BYTES)
            || source_handle.overlaps(SOURCE_BYTES, result_handle, RESULT_BYTES)
            || group_handle.overlaps(GROUP_BYTES, result_handle, RESULT_BYTES)
        {
            return Err(Error::OutputAliasesInput);
        }
        Ok((functions, [source_handle, group_handle, result_handle]))
    }
    fn check_ready(&self, source: &DeviceBuffer<'_>) -> Result<[ffi::FunctionHandle; 2]> {
        if self.failed || self.context.is_poisoned() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let functions = self.functions.ok_or(Error::ContextPoisoned)?;
        if self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self.context, source.context) {
            return Err(Error::ContextMismatch);
        }
        if source.bytes != SOURCE_BYTES {
            return Err(Error::InvalidQwenShape);
        }
        Ok(functions)
    }
    fn workspace_buffers(&self) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        let groups = self.buffers[0].as_ref().ok_or(Error::ContextPoisoned)?;
        let result = self.buffers[1].as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, groups.context) || !std::ptr::eq(self.context, result.context) {
            return Err(Error::ContextMismatch);
        }
        if groups.bytes != GROUP_BYTES || result.bytes != RESULT_BYTES {
            return Err(Error::InvalidQwenShape);
        }
        Ok((groups, result))
    }
    fn workspace_handles(&self) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let (groups, result) = self.workspace_buffers()?;
        let group_handle = groups.handle.ok_or(Error::ContextPoisoned)?;
        let result_handle = result.handle.ok_or(Error::ContextPoisoned)?;
        group_handle.validate_projection_extent(GROUP_BYTES, 8)?;
        result_handle.validate_projection_extent(RESULT_BYTES, 8)?;
        Ok((group_handle, result_handle))
    }
    fn launch_selection(
        &self,
        functions: [ffi::FunctionHandle; 2],
        result_handle: ffi::BufferHandle,
        (first, second): (&mut ffi::HeadGreedyArguments, &mut ffi::HeadGreedyArguments),
        staging: &mut Vec<u8>,
    ) -> Result<()> {
        let api = &self.context.driver.api;
        api.launch_head_greedy(functions[0], false, first)?;
        api.launch_head_greedy(functions[1], true, second)?;
        api.copy_to(result_handle, staging)
    }
    /// `Some(staging)` only when the launches, the synchronize and the context pop all completed.
    fn settle_selection(
        &mut self,
        (operation, sync, pop): (Result<()>, Result<()>, Result<()>),
        keep: (ffi::HeadGreedyArguments, ffi::HeadGreedyArguments, Vec<u8>),
    ) -> Result<Option<Vec<u8>>> {
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            // Retain actual host ABI/staging and poison all actual source/workspace
            // owners. DeviceBuffer release refuses uncertain Context completion.
            std::mem::forget(keep);
            return combine(combine(operation, sync), pop).map(|()| None);
        }
        combine(combine(operation, sync), pop)?;
        Ok(Some(keep.2))
    }
    fn decode_selection(&mut self, staging: &[u8]) -> Result<Option<HeadGreedySelection>> {
        let status = u32::from_le_bytes(staging[8..12].try_into().expect("fixed status"));
        match status {
            1 => Ok(None),
            0 => {
                let packed = u64::from_le_bytes(staging[..8].try_into().expect("fixed result"));
                let index = !(packed as u32);
                let key = (packed >> 32) as u32;
                let bits = if key & 0x8000_0000 != 0 { key ^ 0x8000_0000 } else { !key };
                if index >= WORDS as u32 || bits & 0x7f80_0000 == 0x7f80_0000 || bits == 0x8000_0000 {
                    self.failed = true;
                    return Err(Error::InvalidDriverValue("fixed head greedy witness"));
                }
                Ok(Some(HeadGreedySelection { index, key }))
            }
            _ => {
                self.failed = true;
                Err(Error::InvalidDriverValue("fixed head finite witness"))
            }
        }
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut result = Ok(());
        for buffer in &mut self.buffers {
            let release = buffer.take().map_or(Ok(()), |buffer| {
                if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                }
            });
            if release.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, release);
        }
        let module = self.module.take().map_or(Ok(()), |module| match self.context.enter() {
            Ok(guard) => combine(self.context.driver.api.unload(module), guard.finish()),
            Err(error) => Err(error),
        });
        if module.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget(Rc::clone(&self.context.driver.api));
        }
        combine(result, module)
    }
}
impl Drop for HeadGreedyWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "head_greedy_gpu.rs"]
mod gpu;

const ASSET_SHA: [u8; 32] = [
    0x78, 0x9f, 0xb7, 0xfc, 0xd5, 0x56, 0x4d, 0xea, 0xac, 0x9e, 0xbd, 0x24, 0x79, 0x7d, 0x3a, 0x15, 0xcd, 0xbb, 0x7c,
    0x45, 0xf3, 0x97, 0xa7, 0x72, 0x05, 0x7a, 0x6c, 0x5e, 0xd3, 0xf5, 0x2e, 0xb1,
];
