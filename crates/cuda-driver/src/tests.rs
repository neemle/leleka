//! Moved out of the parent file by STRA-338 (same module path as before).

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[test]
#[ignore = "Root-only original-first owned whole-buffer readback proof"]
fn owned_readback_original_first_preserves_gdn_extents_and_raw_words() {
    let driver = super::Driver::load().unwrap();
    let context = driver
        .device(0)
        .unwrap()
        .create_context(16 * 1024 * 1024)
        .unwrap();
    let mut exact_bytes = 0usize;
    let mut bounds = 0usize;
    // Full real recurrence state, convolution history and readout extents.
    for size in [3_145_728usize, 122_880, 24_576] {
        let mut buffer = context.allocate(size).unwrap();
        for round in 0..2u32 {
            let words = [
                0u32,
                0x8000_0000,
                0x3f80_0000,
                0xbf80_0000,
                0x7f80_0000,
                0xff80_0000,
                0x7fc0_0101,
                1,
            ];
            let mut source = Vec::with_capacity(size);
            for i in 0..size / 4 {
                let word = if i < words.len() {
                    words[i]
                } else {
                    (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(round)
                };
                source.extend_from_slice(&word.to_le_bytes());
            }
            buffer.copy_from(&source).unwrap();
            let mut original = vec![0; size];
            buffer.copy_to(&mut original).unwrap();
            assert_eq!(original, source);
            let owned = buffer.copy_to_owned(size).unwrap();
            assert_eq!(owned, original);
            // The downstream original LE conversion preserves all bits,
            // including signed zero and nonfinite values (later rejected
            // by the unchanged GDN finite guard).
            for (a, b) in original
                .as_chunks::<4>()
                .0
                .iter()
                .zip(owned.as_chunks::<4>().0)
            {
                assert_eq!(
                    f32::from_le_bytes(*a).to_bits(),
                    f32::from_le_bytes(*b).to_bits()
                );
            }
            exact_bytes += size;
            for invalid in [0, size - 1, size + 1] {
                assert!(matches!(buffer.copy_to_owned(invalid),
                    Err(super::Error::ShapeMismatch { expected, actual })
                    if expected == size && actual == invalid));
                bounds += 1;
            }
            assert_eq!(buffer.copy_to_owned(size).unwrap(), original);
            exact_bytes += size;
        }
        buffer.release().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
    }
    assert_eq!(exact_bytes, 13_172_736);
    assert_eq!(bounds, 18);
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
    println!(
        "owned_gdn_readback exact_bytes={exact_bytes} bounds={bounds} original_first=true allocated=0 raw_nonfinite_preserved=true"
    );
}

#[cfg(all(feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[test]
#[ignore = "Root-only installed driver partial-copy guard proof"]
fn checked_subspan_real_copy_preserves_untouched_bytes() {
    let driver = super::Driver::load().unwrap();
    let context = driver.device(0).unwrap().create_context(65536).unwrap();
    let mut buffer = context.allocate(1024).unwrap();
    buffer.copy_from(&[0x5a; 1024]).unwrap();
    buffer.copy_from_range(255, &[0x73; 513]).unwrap();
    let mut out = [0; 1024];
    buffer.copy_to(&mut out).unwrap();
    assert_eq!(&out[..255], &[0x5a; 255]);
    assert_eq!(&out[255..768], &[0x73; 513]);
    assert_eq!(&out[768..], &[0x5a; 256]);
    assert!(buffer.copy_from_range(1023, &[1, 2]).is_err());
    assert!(buffer.copy_from_range(0, &[]).is_err());
    let mut after = [0; 1024];
    buffer.copy_to(&mut after).unwrap();
    assert_eq!(out, after);
    buffer.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
}

use super::*;
#[test]
fn sizes_and_error_composition() {
    assert_eq!(valid_size(0), Err(Error::InvalidSize));
    assert_eq!(valid_size(usize::MAX), Err(Error::InvalidSize));
    assert_eq!(valid_size(1), Ok(()));
    assert_eq!(
        combine::<()>(Err(Error::InvalidSize), Err(Error::UnexpectedContext)),
        Err(Error::Multiple {
            primary: Box::new(Error::InvalidSize),
            secondary: Box::new(Error::UnexpectedContext)
        })
    );
}
#[test]
fn vector_count_geometry_boundaries() {
    for bytes in [0, 1, 3, 5, usize::MAX] {
        assert!(vector_shape(bytes).is_err());
    }
    for n in [1u32, 127, 128, 129, 1025, u32::MAX] {
        let bytes = usize::try_from(u64::from(n) * 4).unwrap();
        assert_eq!(
            vector_shape(bytes),
            Ok((n, u32::try_from(u64::from(n).div_ceil(128)).unwrap()))
        );
    }
    assert!(vector_shape((u32::MAX as usize + 1) * 4).is_err());
}
#[test]
fn matvec_shape_boundaries() {
    for (m, n) in [
        (0, 1),
        (1, 0),
        (usize::MAX, 1),
        (1, usize::MAX),
        (u32::MAX as usize + 1, 1),
        (1, u32::MAX as usize + 1),
        (u32::MAX as usize, u32::MAX as usize),
    ] {
        assert_eq!(matvec_shape(m, n), Err(Error::InvalidMatvecShape));
    }
    for m in [1u32, 127, 128, 129, 1025, u32::MAX] {
        let shape = matvec_shape(m as usize, 1).unwrap();
        assert_eq!(shape.rows, m);
        assert_eq!(shape.matrix_bytes, m as usize * 4);
        assert_eq!(shape.output_bytes, m as usize * 4);
        assert_eq!(shape.grid as u64, u64::from(m).div_ceil(128));
    }
    let shape = matvec_shape(1, u32::MAX as usize).unwrap();
    assert_eq!(shape.columns, u32::MAX);
    assert_eq!(shape.vector_bytes, u32::MAX as usize * 4);
    let largest_columns = (isize::MAX as usize / 4) / u32::MAX as usize;
    assert!(matvec_shape(u32::MAX as usize, largest_columns).is_ok());
    assert_eq!(
        matvec_shape(u32::MAX as usize, largest_columns + 1),
        Err(Error::InvalidMatvecShape)
    );
    // Element count is deliberately not restricted to u32.
    assert!(matvec_shape(65536, 65536).is_ok());
}
#[test]
fn matvec_allocation_identity_and_absent_handles() {
    let shape = matvec_shape(1, 1).unwrap();
    let h = |v| Some(ffi::BufferHandle::synthetic(v));
    for handles in [(h(4), h(8), h(4)), (h(4), h(8), h(8))] {
        assert!(matches!(
            matvec_allocations(handles.0, handles.1, handles.2, &shape),
            Err(Error::OutputAliasesInput)
        ));
    }
    for handles in [(None, h(8), h(12)), (h(4), None, h(12)), (h(4), h(8), None)] {
        assert!(matches!(
            matvec_allocations(handles.0, handles.1, handles.2, &shape),
            Err(Error::ContextPoisoned)
        ));
    }
    for handles in [
        (h(u64::MAX - 3), h(8), h(12)),
        (h(4), h(u64::MAX - 3), h(12)),
        (h(4), h(8), h(u64::MAX - 3)),
    ] {
        assert!(matches!(
            matvec_allocations(handles.0, handles.1, handles.2, &shape),
            Err(Error::InvalidMatvecShape)
        ));
    }
    assert!(matvec_allocations(h(4), h(4), h(12), &shape).is_ok());
}
#[cfg(not(feature = "cuda-driver"))]
#[test]
fn matvec_private_admission_refuses_without_cuda() {
    let driver = Driver {
        api: Rc::new(ffi::Api),
        version: 0,
    };
    let context = Context {
        driver: &driver,
        handle: None,
        ordinal: 0,
        budget: 64,
        allocated: Cell::new(12),
        poisoned: PoisonCell::new(false),
        vector_add_kernel: Cell::new(None),
        matvec_kernel: Cell::new(None),
        q5_k_kernel: Cell::new(None),
        q6_k_kernel: Cell::new(None),
        common_quantizer: Cell::new(None),
        grouped_iq3: Cell::new(None),
        grouped_iq2: Cell::new(None),
        grouped_iq3_s: Cell::new(None),
        grouped_iq4_xs: Cell::new(None),
        grouped_iq3_s_nc4: Cell::new(None),
        grouped_iq4_xs_nc4: Cell::new(None),
        grouped_swiglu: Cell::new(None),
        grouped_down_iq4: Cell::new(None),
        grouped_down_q2: Cell::new(None),
        gr_read_guard_kernel: Cell::new(None),
        projection_kernels: std::array::from_fn(|_| Cell::new(None)),
        qwen_kernels: qwen_dispatch::Cache::new(),
        kar_levels: Cell::new(None),
        experimental: std::array::from_fn(|_| Cell::new(None)),
        window_modules: RefCell::new(Vec::new()),
        deferred_frees: RefCell::new(Vec::new()),
    };
    let make = |handle| DeviceBuffer {
        context: &context,
        handle,
        bytes: 4,
        _thread: PhantomData,
        borrowed: false,
    };
    let matrix = make(Some(ffi::BufferHandle::synthetic(4)));
    let vector = make(Some(ffi::BufferHandle::synthetic(8)));
    let mut output = make(Some(ffi::BufferHandle::synthetic(12)));
    assert_eq!(
        context.matvec_f32(&matrix, &vector, &mut output, 1, 1),
        Err(Error::ContextPoisoned)
    );
    // No native context exists in this test. Pure allocation identity and
    // extent instruments supply the remaining impossible-safe-call cases.
    assert_eq!(context.allocated_bytes(), 12);
    assert!(context.matvec_kernel.get().is_none());
}
#[cfg(not(feature = "cuda-driver"))]
#[test]
fn default_load_rejects_before_driver_use() {
    assert!(matches!(Driver::load(), Err(Error::Disabled)));
}
#[cfg(all(
    feature = "cuda-driver",
    not(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))
))]
#[test]
fn unsupported_load_rejects_before_driver_use() {
    assert!(matches!(Driver::load(), Err(Error::UnsupportedPlatform)));
}
