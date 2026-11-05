//! Moved out of the parent module by STRA-338: impl NativeParityExpert, impl Drop_for_NativeParityExpert, impl Temporary, impl Drop_for_Temporary, fn read, fn gu_entry ....

#[allow(unused_imports)]
use super::*;

impl<'ctx> NativeParityExpert<'ctx> {
    pub(super) fn diagnostics(&self) -> BenchResult<()> {
        let mut d = self.diagnostic.borrow_mut();
        if !d.is_empty() {
            return if d.len() == 3 {
                Ok(())
            } else {
                Err("partial diagnostic owners".into())
            };
        }
        d.try_reserve_exact(3).map_err(|_| "diagnostic directory")?;
        for n in [H * FF * 4, H * FF * 2, FF * 4] {
            d.push(message(self.state.context.allocate(n))?);
        }
        {
            let mut reverse = Vec::new();
            reverse
                .try_reserve_exact(FF)
                .map_err(|_| "reverse token allocation")?;
            for r in 0..FF {
                reverse.push((FF - 1 - r) as i32);
            }
            self.state.upload(&d[2], &bytes_i32(&reverse)?)
        }
    }
    pub(super) fn release(mut self) -> BenchResult<()> {
        self.release_inner()
    }
    pub(super) fn release_inner(&mut self) -> BenchResult<()> {
        let mut r = self.state.drain();
        for b in self.diagnostic.get_mut().drain(..) {
            r = first(r, message(b.release()));
        }
        for b in self.buffers.drain(..) {
            r = first(r, message(b.release()));
        }
        self.state.active.set(false);
        r
    }
}
impl Drop for NativeParityExpert<'_> {
    fn drop(&mut self) {
        let _ = self.release_inner();
    }
}
impl<'ctx> Temporary<'ctx> {
    pub(super) fn new(state: Rc<State<'ctx>>) -> BenchResult<Self> {
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(4)
            .map_err(|_| "temporary owner directory")?;
        Ok(Self { state, buffers })
    }
    pub(super) fn release(mut self) -> BenchResult<()> {
        self.release_inner()
    }
    pub(super) fn release_inner(&mut self) -> BenchResult<()> {
        let mut r = self.state.drain();
        for b in self.buffers.drain(..) {
            r = first(r, message(b.release()));
        }
        r
    }
}
impl Drop for Temporary<'_> {
    fn drop(&mut self) {
        let _ = self.release_inner();
    }
}
pub(super) fn read(state: &State<'_>, b: &DeviceBuffer<'_>, bytes: usize) -> BenchResult<Vec<u8>> {
    let whole = message(b.handle.ok_or(Error::ContextPoisoned))?;
    let handle = message(whole.checked_subspan(b.len(), 0, bytes))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(bytes)
        .map_err(|_| "readback allocation")?;
    output.resize(bytes, 0);
    let guard = message(b.context.enter())?;
    let copy = message(b.context.driver.api.copy_to(handle, &mut output));
    // The same blocking DtoH copy as cudaMemcpy in the Original benchmark.
    // On a failed copy, drain before host/destination owners can be reclaimed.
    let sync = if copy.is_err() {
        message(b.context.driver.api.synchronize())
    } else {
        Ok(())
    };
    let pop = message(guard.finish());
    if copy.is_err() {
        state.failed.set(true);
    }
    if sync.is_err() || pop.is_err() {
        state.failed.set(true);
        b.context.poison();
        b.context.retain_driver();
        std::mem::forget(output);
        return first(first(copy, sync), pop).map(|()| Vec::new());
    }
    copy?;
    Ok(output)
}
pub(super) fn gu_entry(kind: i32, multi: bool) -> BenchResult<&'static str> {
    match (kind, multi) {
        (16, false) => Ok("parity_gu_16_mono"),
        (16, true) => Ok("parity_gu_16_multi"),
        (17, false) => Ok("parity_gu_17_mono"),
        (17, true) => Ok("parity_gu_17_multi"),
        (18, false) => Ok("parity_gu_18_mono"),
        (18, true) => Ok("parity_gu_18_multi"),
        (21, false) => Ok("parity_gu_21_mono"),
        (21, true) => Ok("parity_gu_21_multi"),
        (22, false) => Ok("parity_gu_22_mono"),
        (22, true) => Ok("parity_gu_22_multi"),
        (23, false) => Ok("parity_gu_23_mono"),
        (23, true) => Ok("parity_gu_23_multi"),
        (29, false) => Ok("parity_gu_29_mono"),
        (29, true) => Ok("parity_gu_29_multi"),
        (42, false) => Ok("parity_gu_42_mono"),
        (42, true) => Ok("parity_gu_42_multi"),
        (12, false) => Ok("parity_gu_12_mono"),
        (13, false) => Ok("parity_gu_13_mono"),
        (8, false) => Ok("parity_gu_8_mono"),
        _ => Err("Original kernel format/split dispatch".into()),
    }
}
pub(super) fn down_entry(kind: i32, multi: bool) -> BenchResult<&'static str> {
    match (kind, multi) {
        (20, false) => Ok("parity_down_20_mono"),
        (20, true) => Ok("parity_down_20_multi"),
        (23, false) => Ok("parity_down_23_mono"),
        (23, true) => Ok("parity_down_23_multi"),
        (42, false) => Ok("parity_down_42_mono"),
        (42, true) => Ok("parity_down_42_multi"),
        (7, false) => Ok("parity_down_7_mono"),
        (8, false) => Ok("parity_down_8_mono"),
        _ => Err("Original kernel format/split dispatch".into()),
    }
}
