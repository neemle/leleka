//! Closed optional asynchronous owned-copy ABI. Loaded only by the new API.
//! CUDA Driver 12.8 memory/stream/event ABI: registered host ranges remain owned
//! until a successfully recorded event completes; NOT_READY is not success.
use crate::{Error, Result};

#[derive(Clone, Copy)]
pub(crate) struct Stream(pub(crate) usize);
#[derive(Clone, Copy)]
pub(crate) struct Event(pub(crate) usize);

#[derive(Clone, Copy, Default)]
pub(crate) struct MappedCopyArguments {
    pub(crate) source: u64,
    pub(crate) count: u64,
    pub(crate) destination: u64,
    pub(crate) words: i64,
}

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
mod enabled {
    use super::*;
    use libc::{c_int, c_uint, c_void};
    type Create = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
    type Destroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type Record = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type Query = unsafe extern "C" fn(*mut c_void) -> c_int;
    type Copy = unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int;
    type Register = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int;
    type Unregister = unsafe extern "C" fn(*mut c_void) -> c_int;
    type Zero = unsafe extern "C" fn(u64, u8, usize) -> c_int;
    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: one owned dlopen reference; pending owners retain this API.
            unsafe {
                libc::dlclose(self.0);
            }
        }
    }
    pub(crate) struct AsyncApi {
        _library: Library,
        stream_create: Create,
        stream_destroy: Destroy,
        event_create: Create,
        event_destroy: Destroy,
        event_record: Record,
        event_query: Query,
        event_wait: Query,
        copy: Copy,
        register: Register,
        unregister: Unregister,
        stream_wait: Query,
        zero: Zero,
    }
    fn check(operation: &'static str, code: c_int) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(Error::Driver { operation, code })
        }
    }
    macro_rules! symbol {
        ($library:ident, $name:literal, $ty:ty) => {{
            // SAFETY: fixed C name and live dlopen owner, never caller-selected.
            let address = unsafe { libc::dlsym($library.0, $name.as_ptr()) };
            if address.is_null() {
                return Err(Error::MissingSymbol(
                    $name.to_str().expect("ASCII ABI name"),
                ));
            }
            // SAFETY: exact Linux64 fixed function signature for this symbol.
            unsafe { std::mem::transmute::<*mut c_void, $ty>(address) }
        }};
    }
    impl AsyncApi {
        pub(crate) fn load() -> Result<Self> {
            // SAFETY: fixed library name/flags; a second owned reference leaves
            // the original synchronous loader and its symbol set untouched.
            let handle = unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            };
            if handle.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            let library = Library(handle);
            Ok(Self {
                stream_create: symbol!(library, c"cuStreamCreate", Create),
                stream_destroy: symbol!(library, c"cuStreamDestroy_v2", Destroy),
                event_create: symbol!(library, c"cuEventCreate", Create),
                event_destroy: symbol!(library, c"cuEventDestroy_v2", Destroy),
                event_record: symbol!(library, c"cuEventRecord", Record),
                event_query: symbol!(library, c"cuEventQuery", Query),
                event_wait: symbol!(library, c"cuEventSynchronize", Query),
                copy: symbol!(library, c"cuMemcpyHtoDAsync_v2", Copy),
                register: symbol!(library, c"cuMemHostRegister_v2", Register),
                unregister: symbol!(library, c"cuMemHostUnregister", Unregister),
                stream_wait: symbol!(library, c"cuStreamSynchronize", Query),
                zero: symbol!(library, c"cuMemsetD8_v2", Zero),
                _library: library,
            })
        }
        pub(crate) fn create_stream(&self) -> Result<Stream> {
            let mut handle = std::ptr::null_mut();
            // SAFETY: valid out pointer, NON_BLOCKING=1, current owning Context.
            check("cuStreamCreate", unsafe {
                (self.stream_create)(&mut handle, 1)
            })?;
            if handle.is_null() {
                return Err(Error::InvalidDriverValue("cuStreamCreate"));
            }
            crate::compute_drain::register(handle as usize);
            Ok(Stream(handle as usize))
        }
        pub(crate) fn create_event(&self) -> Result<Event> {
            let mut handle = std::ptr::null_mut();
            // SAFETY: valid out pointer, DISABLE_TIMING=2, current Context.
            check("cuEventCreate", unsafe {
                (self.event_create)(&mut handle, 2)
            })?;
            if handle.is_null() {
                return Err(Error::InvalidDriverValue("cuEventCreate"));
            }
            Ok(Event(handle as usize))
        }
        pub(crate) fn register(&self, bytes: &mut [u8]) -> Result<()> {
            // SAFETY: nonempty whole uniquely owned initialized allocation,
            // no resize/mutation/free until unregister after completion.
            check("cuMemHostRegister_v2", unsafe {
                (self.register)(bytes.as_mut_ptr().cast(), bytes.len(), 0)
            })
        }
        pub(crate) fn unregister(&self, bytes: &mut [u8]) -> Result<()> {
            // SAFETY: identical registered base retained by private owner.
            check("cuMemHostUnregister", unsafe {
                (self.unregister)(bytes.as_mut_ptr().cast())
            })
        }
        pub(crate) fn copy(&self, destination: u64, bytes: &[u8], stream: Stream) -> Result<()> {
            // SAFETY: whole actual admitted allocation, registered source and
            // stream retained until genuine recorded event completion.
            check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.copy)(
                    destination,
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    stream.0 as *mut c_void,
                )
            })
        }
        pub(crate) fn synchronize_stream(&self, stream: Stream) -> Result<()> {
            // SAFETY: the cache owns every source/destination until this fence;
            // Stream(0) is CUDA's actual legacy default stream, not a fake owner.
            check("cuStreamSynchronize", unsafe {
                (self.stream_wait)(stream.0 as *mut c_void)
            })
        }
        pub(crate) fn zero(&self, destination: u64, bytes: usize) -> Result<()> {
            // SAFETY: the caller validates the genuine whole cache allocation.
            check("cuMemsetD8_v2", unsafe {
                (self.zero)(destination, 0, bytes)
            })
        }
        pub(crate) fn record(&self, event: Event, stream: Stream) -> Result<()> {
            // SAFETY: live owned handles in their actual current Context.
            check("cuEventRecord", unsafe {
                (self.event_record)(event.0 as *mut c_void, stream.0 as *mut c_void)
            })
        }
        pub(crate) fn query(&self, event: Event) -> Result<bool> {
            // SAFETY: event was genuinely recorded after the complete batch.
            match unsafe { (self.event_query)(event.0 as *mut c_void) } {
                0 => Ok(true),
                600 => Ok(false), // CUDA_ERROR_NOT_READY, never publication.
                code => Err(Error::Driver {
                    operation: "cuEventQuery",
                    code,
                }),
            }
        }
        pub(crate) fn wait(&self, event: Event) -> Result<()> {
            // SAFETY: event and registered sources remain live for this wait.
            check("cuEventSynchronize", unsafe {
                (self.event_wait)(event.0 as *mut c_void)
            })
        }
        pub(crate) fn destroy_event(&self, event: Event) -> Result<()> {
            // SAFETY: only called before enqueue or after proven completion.
            check("cuEventDestroy_v2", unsafe {
                (self.event_destroy)(event.0 as *mut c_void)
            })
        }
        pub(crate) fn destroy_stream(&self, stream: Stream) -> Result<()> {
            crate::compute_drain::unregister(stream.0);
            // SAFETY: only called before enqueue or after proven completion.
            check("cuStreamDestroy_v2", unsafe {
                (self.stream_destroy)(stream.0 as *mut c_void)
            })
        }
    }
    type Alias = unsafe extern "C" fn(*mut u64, *mut c_void, c_uint) -> c_int;
    type LoadModule = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
    type GetFunction =
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const libc::c_char) -> c_int;
    type Launch = unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;
    pub(crate) struct MappedApi {
        inner: AsyncApi,
        alias: Alias,
        module: *mut c_void,
        function: *mut c_void,
        unload: Destroy,
        launch: Launch,
    }
    impl MappedApi {
        pub(crate) fn load() -> Result<Self> {
            let image = include_bytes!("../kernels/mapped_expert_copy.ptx");
            if image.starts_with(b"UNSEALED") || image.last() != Some(&0) {
                return Err(Error::InvalidDriverValue(
                    "mapped expert copy asset unsealed",
                ));
            }
            let inner = AsyncApi::load()?;
            let library = &inner._library;
            let alias = symbol!(library, c"cuMemHostGetDevicePointer_v2", Alias);
            let load = symbol!(library, c"cuModuleLoadData", LoadModule);
            let get = symbol!(library, c"cuModuleGetFunction", GetFunction);
            let unload = symbol!(library, c"cuModuleUnload", Destroy);
            let launch = symbol!(library, c"cuLaunchKernel", Launch);
            let mut module = std::ptr::null_mut();
            // SAFETY: fixed sealed terminated image; current actual Context.
            check("cuModuleLoadData", unsafe {
                load(&mut module, crate::arch_ptx::image(image).as_ptr().cast())
            })?;
            if module.is_null() {
                return Err(Error::InvalidDriverValue("mapped module"));
            }
            let mut function = std::ptr::null_mut();
            // SAFETY: real owned module and fixed original byte-only symbol.
            let result = check("cuModuleGetFunction", unsafe {
                get(&mut function, module, c"fetch_blobs_kernel".as_ptr())
            });
            if result.is_err() || function.is_null() {
                // SAFETY: no launch occurred; release actual partial module.
                let cleanup = check("cuModuleUnload", unsafe { unload(module) });
                return crate::combine(
                    result.and_then(|()| Err(Error::InvalidDriverValue("mapped function"))),
                    cleanup,
                );
            }
            Ok(Self {
                inner,
                alias,
                module,
                function,
                unload,
                launch,
            })
        }
        pub(crate) fn register_bank(&self, bytes: &[u8]) -> Result<()> {
            // SAFETY: immutable retained actual initialized Box; DEVICEMAP=2.
            check("cuMemHostRegister_v2", unsafe {
                (self.inner.register)(bytes.as_ptr().cast_mut().cast(), bytes.len(), 2)
            })
        }
        pub(crate) fn bank_alias(&self, bytes: &[u8]) -> Result<u64> {
            let mut address = 0u64;
            // SAFETY: identical registered base retained by actual bank owner.
            check("cuMemHostGetDevicePointer_v2", unsafe {
                (self.alias)(&mut address, bytes.as_ptr().cast_mut().cast(), 0)
            })?;
            if address == 0
                || !address.is_multiple_of(16)
                || address.checked_add(bytes.len() as u64).is_none()
            {
                return Err(Error::InvalidDriverValue("mapped alias"));
            }
            Ok(address)
        }
        pub(crate) fn unregister_bank(&self, bytes: &[u8]) -> Result<()> {
            // SAFETY: identical live registered base; all consumers drained.
            check("cuMemHostUnregister", unsafe {
                (self.inner.unregister)(bytes.as_ptr().cast_mut().cast())
            })
        }
        /// Page-lock `len` bytes at page-aligned `start`, inside a read-only file mapping a bank retains
        /// (CU_MEMHOSTREGISTER_READ_ONLY = 8; no device mapping): the pages are read in and stay resident, and
        /// copies from them are DMA instead of staged.
        pub(crate) fn register_read_only(&self, start: usize, len: usize) -> Result<()> {
            // SAFETY: the caller passes a page range inside a live mapping it retains until `unregister_at`.
            check("cuMemHostRegister_v2", unsafe {
                (self.inner.register)(start as *mut c_void, len, 8)
            })
        }
        pub(crate) fn unregister_at(&self, start: usize) -> Result<()> {
            // SAFETY: identical live registered base from `register_read_only`; all consumers drained.
            check("cuMemHostUnregister", unsafe { (self.inner.unregister)(start as *mut c_void) })
        }
        /// Page-lock `len` bytes at page-aligned `start` of a writable host allocation the caller owns (flags 0):
        /// the prompt path's host staging buffers, so their H2D copies are DMA. Released by `unregister_at`.
        pub(crate) fn register_staging(&self, start: usize, len: usize) -> Result<()> {
            // SAFETY: the caller passes a live page-aligned allocation it retains until `unregister_at`.
            check("cuMemHostRegister_v2", unsafe { (self.inner.register)(start as *mut c_void, len, 0) })
        }
        pub(crate) fn copy_kernel(
            &self,
            actual: &mut MappedCopyArguments,
            stream: Stream,
        ) -> Result<()> {
            let mut args = [
                (&mut actual.source as *mut u64).cast(),
                (&mut actual.count as *mut u64).cast(),
                (&mut actual.destination as *mut u64).cast(),
                (&mut actual.words as *mut i64).cast(),
            ];
            // SAFETY: fixed original ABI; parameter storage, sources/module and
            // all whole destinations stay owned until the recorded event drains.
            check("cuLaunchKernel", unsafe {
                (self.launch)(
                    self.function,
                    48 * 8,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream.0 as *mut c_void,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            })
        }
        pub(crate) fn stream(&self) -> Result<Stream> {
            self.inner.create_stream()
        }
        pub(crate) fn event(&self) -> Result<Event> {
            self.inner.create_event()
        }
        pub(crate) fn record(&self, e: Event, s: Stream) -> Result<()> {
            self.inner.record(e, s)
        }
        pub(crate) fn query(&self, e: Event) -> Result<bool> {
            self.inner.query(e)
        }
        pub(crate) fn wait(&self, e: Event) -> Result<()> {
            self.inner.wait(e)
        }
        pub(crate) fn destroy_event(&self, e: Event) -> Result<()> {
            self.inner.destroy_event(e)
        }
        pub(crate) fn destroy_stream(&self, s: Stream) -> Result<()> {
            self.inner.destroy_stream(s)
        }
        pub(crate) fn close(&mut self) -> Result<()> {
            if self.module.is_null() {
                return Ok(());
            }
            // SAFETY: only called after all actual consumers/registrations drain.
            check("cuModuleUnload", unsafe { (self.unload)(self.module) })?;
            self.module = std::ptr::null_mut();
            Ok(())
        }
    }
    pub(crate) fn page_size() -> Result<usize> {
        // SAFETY: read-only process page-size query; no mutation.
        let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let n = usize::try_from(n).map_err(|_| Error::InvalidSize)?;
        if !n.is_power_of_two() {
            return Err(Error::InvalidSize);
        }
        Ok(n)
    }
}
#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use enabled::AsyncApi;

#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct AsyncApi;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl AsyncApi {
    pub(crate) fn load() -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn create_stream(&self) -> Result<Stream> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn create_event(&self) -> Result<Event> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn register(&self, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn unregister(&self, _: &mut [u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy(&self, _: u64, _: &[u8], stream: Stream) -> Result<()> {
        let _ = stream.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn synchronize_stream(&self, _: Stream) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn zero(&self, _: u64, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn record(&self, event: Event, stream: Stream) -> Result<()> {
        let _ = (event.0, stream.0);
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn query(&self, event: Event) -> Result<bool> {
        let _ = event.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn wait(&self, event: Event) -> Result<()> {
        let _ = event.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn destroy_event(&self, event: Event) -> Result<()> {
        let _ = event.0;
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn destroy_stream(&self, stream: Stream) -> Result<()> {
        let _ = stream.0;
        Err(Error::UnsupportedPlatform)
    }
}

#[cfg(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
))]
pub(crate) use enabled::{MappedApi, page_size};
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) struct MappedApi;
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
impl MappedApi {
    pub(crate) fn load() -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn register_bank(&self, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn bank_alias(&self, _: &[u8]) -> Result<u64> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn unregister_bank(&self, _: &[u8]) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn register_read_only(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn unregister_at(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn register_staging(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn copy_kernel(&self, _: &mut MappedCopyArguments, _: Stream) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream(&self) -> Result<Stream> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event(&self) -> Result<Event> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn record(&self, _: Event, _: Stream) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn query(&self, _: Event) -> Result<bool> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn wait(&self, _: Event) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn destroy_event(&self, _: Event) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn destroy_stream(&self, _: Stream) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn close(&mut self) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
#[cfg(not(all(
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_pointer_width = "64"
)))]
pub(crate) fn page_size() -> Result<usize> {
    Err(Error::UnsupportedPlatform)
}
