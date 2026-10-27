//! Closed finite witness for five immutable real GR intermediate buffers.
use super::*;
const BYTES: [usize; 5] = [40960, 1280, 1280, 40960, 40960];
fn shape(bytes: [usize; 5]) -> Result<()> {
    if bytes != BYTES {
        return Err(Error::InvalidQwenShape);
    }
    Ok(())
}
impl Context<'_> {
    /// Bit i means at least one nonfinite value in original stage i. All
    /// buffers are immutable through completed launch; no float math changes.
    pub fn gr_read_finite_mask(&self, buffers: [&DeviceBuffer<'_>; 5]) -> Result<u32> {
        shape(buffers.map(|b| b.bytes))?;
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        let mut handles = [buffers[0].handle.ok_or(Error::ContextPoisoned)?; 6];
        for (i, b) in buffers.iter().enumerate() {
            if !std::ptr::eq(self, b.context) {
                return Err(Error::ContextMismatch);
            }
            handles[i] = b.handle.ok_or(Error::ContextPoisoned)?;
            handles[i].validate_projection_extent(b.bytes, 4)?;
        }
        for i in 0..5 {
            for j in 0..i {
                if handles[i].overlaps(BYTES[i], handles[j], BYTES[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let mut status = self.allocate(4)?;
        let result = (|| {
            status.copy_from(&[0; 4])?;
            handles[5] = status.handle.ok_or(Error::ContextPoisoned)?;
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
            {
                let guard = self.enter()?;
                let kernel = match self.fixed_kernel(FixedOperation::GrReadFinite) {
                    Ok(kernel) => kernel,
                    Err(error) => return combine(Err(error), guard.finish()),
                };
                let mut arguments = ffi::GrReadGuardArguments::new(handles);
                let launch = self
                    .driver
                    .api
                    .launch_gr_read_guard(kernel.function, &mut arguments);
                let sync = self.driver.api.synchronize();
                if sync.is_err() {
                    self.poisoned.set(true);
                    std::mem::forget(Rc::clone(&self.driver.api));
                }
                let pop = guard.finish();
                if sync.is_err() || pop.is_err() {
                    std::mem::forget(arguments);
                }
                combine(combine(launch, sync), pop)?;
            }
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver")))]
            {
                return Err(Error::UnsupportedPlatform);
            }
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
            {
                let mut bytes = [0; 4];
                status.copy_to(&mut bytes)?;
                let mask = u32::from_le_bytes(bytes);
                if mask & !31 != 0 {
                    return Err(Error::InvalidDriverValue("GR finite witness"));
                }
                Ok(mask)
            }
        })();
        let cleanup = status.release();
        combine(result, cleanup)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gr_read_guard_closed_stage_extents_reject_truncated_and_reordered() {
        assert!(shape(BYTES).is_ok());
        for i in 0..5 {
            let mut b = BYTES;
            b[i] -= 4;
            assert_eq!(shape(b), Err(Error::InvalidQwenShape));
        }
        let mut b = BYTES;
        b.swap(0, 1);
        assert_eq!(shape(b), Err(Error::InvalidQwenShape));
    }
}

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64",
    feature = "cuda-driver"
))]
mod installed_tests {
    use super::*;
    #[test]
    #[ignore = "root-only new installed-driver finite witness gate"]
    fn installed_gr_read_guard_matches_all_stage_bits_and_first_nonfinite() {
        assert_eq!(
            std::env::var("LELEKA_STRA169_RUN_GR_DEVICE_GUARD").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().expect("installed driver");
        let device = driver.device(0).unwrap();
        let context = device.create_context(2 * 1024 * 1024).unwrap();
        let mut buffers: Vec<_> = BYTES
            .into_iter()
            .map(|b| context.allocate(b).unwrap())
            .collect();
        let mut cases = 0;
        for expected in 0u32..32 {
            for (stage, buffer) in buffers.iter_mut().enumerate() {
                let mut values = vec![0u8; BYTES[stage]];
                for (index, word) in values.chunks_exact_mut(4).enumerate() {
                    word.copy_from_slice(
                        &(if index % 2 == 0 { 0.0f32 } else { -0.0f32 }).to_le_bytes(),
                    );
                }
                if expected & (1 << stage) != 0 {
                    let offset = values.len() - 4;
                    values[offset..].copy_from_slice(&f32::NAN.to_le_bytes());
                }
                buffer.copy_from(&values).unwrap();
            }
            let refs: Vec<_> = buffers.iter().collect();
            let actual = context
                .gr_read_finite_mask(
                    refs.try_into()
                        .ok()
                        .expect("exactly five actual stage buffers"),
                )
                .unwrap();
            assert_eq!(actual, expected);
            if actual != 0 {
                assert_eq!(actual.trailing_zeros(), expected.trailing_zeros());
            }
            cases += 1;
        }
        for invalid in [f32::INFINITY, f32::NEG_INFINITY] {
            for (stage, buffer) in buffers.iter_mut().enumerate() {
                let mut bytes = vec![0; BYTES[stage]];
                let offset = bytes.len() - 4;
                bytes[offset..].copy_from_slice(&invalid.to_le_bytes());
                buffer.copy_from(&bytes).unwrap();
            }
            let refs: Vec<_> = buffers.iter().collect();
            assert_eq!(
                context
                    .gr_read_finite_mask(
                        refs.try_into()
                            .ok()
                            .expect("exactly five actual stage buffers")
                    )
                    .unwrap(),
                31
            );
            cases += 1;
        }
        for buffer in buffers {
            buffer.release().unwrap();
        }
        assert_eq!(context.allocated_bytes(), 0);
        context.close().unwrap();
        eprintln!(
            "GR finite witness PASS new_cases={cases} all5_stage_bits=true first_nonfinite=true signed_zero=true allocated0=true"
        );
    }
}
