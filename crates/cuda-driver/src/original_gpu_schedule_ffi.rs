//! Private CUDA Driver ABI, matching Original runtime stream/event/graph calls.
use crate::{Error, Result};
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
mod platform {
    use super::*;
    use std::ffi::{CStr, c_void};
    type Handle = *mut c_void;
    struct Library(Handle);
    impl Drop for Library {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
    }
    fn check(name: &'static str, n: i32) -> Result<()> {
        if n == 0 {
            Ok(())
        } else {
            Err(Error::Driver {
                operation: name,
                code: n,
            })
        }
    }
    type StreamCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
    type StreamCall = unsafe extern "C" fn(Handle) -> i32;
    type StreamPriority = unsafe extern "C" fn(Handle, *mut i32) -> i32;
    type StreamWait = unsafe extern "C" fn(Handle, Handle, u32) -> i32;
    type EventCreate = unsafe extern "C" fn(*mut Handle, u32) -> i32;
    type EventCall = unsafe extern "C" fn(Handle) -> i32;
    type EventRecord = unsafe extern "C" fn(Handle, Handle) -> i32;
    type EventElapsed = unsafe extern "C" fn(*mut f32, Handle, Handle) -> i32;
    type Begin = unsafe extern "C" fn(Handle, u32) -> i32;
    type End = unsafe extern "C" fn(Handle, *mut Handle) -> i32;
    type Nodes = unsafe extern "C" fn(Handle, *mut Handle, *mut usize) -> i32;
    type Instantiate = unsafe extern "C" fn(*mut Handle, Handle, u64) -> i32;
    type GraphCall = unsafe extern "C" fn(Handle) -> i32;
    type GraphStream = unsafe extern "C" fn(Handle, Handle) -> i32;
    pub(crate) struct Api {
        _library: Library,
        create: StreamCreate,
        destroy: StreamCall,
        sync: StreamCall,
        query: StreamCall,
        priority: StreamPriority,
        wait: StreamWait,
        event_create: EventCreate,
        event_destroy: EventCall,
        event_record: EventRecord,
        event_query: EventCall,
        event_sync: EventCall,
        elapsed: EventElapsed,
        begin: Begin,
        end: End,
        nodes: Nodes,
        instantiate: Instantiate,
        graph_destroy: GraphCall,
        exec_destroy: GraphCall,
        upload: GraphStream,
        launch: GraphStream,
    }
    impl Api {
        pub(crate) fn load() -> Result<Self> {
            let l = Library(unsafe {
                libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            });
            if l.0.is_null() {
                return Err(Error::LibraryUnavailable);
            }
            fn symbol(l: &Library, n: &'static CStr) -> Result<Handle> {
                let p = unsafe { libc::dlsym(l.0, n.as_ptr()) };
                if p.is_null() {
                    Err(Error::MissingSymbol(
                        n.to_str().unwrap_or("Original schedule symbol"),
                    ))
                } else {
                    Ok(p)
                }
            }
            macro_rules! sym {
                ($n:literal,$t:ty) => {
                    unsafe { std::mem::transmute::<Handle, $t>(symbol(&l, $n)?) }
                };
            }
            Ok(Self {
                create: sym!(c"cuStreamCreate", StreamCreate),
                destroy: sym!(c"cuStreamDestroy_v2", StreamCall),
                sync: sym!(c"cuStreamSynchronize", StreamCall),
                query: sym!(c"cuStreamQuery", StreamCall),
                priority: sym!(c"cuStreamGetPriority", StreamPriority),
                wait: sym!(c"cuStreamWaitEvent", StreamWait),
                event_create: sym!(c"cuEventCreate", EventCreate),
                event_destroy: sym!(c"cuEventDestroy_v2", EventCall),
                event_record: sym!(c"cuEventRecord", EventRecord),
                event_query: sym!(c"cuEventQuery", EventCall),
                event_sync: sym!(c"cuEventSynchronize", EventCall),
                elapsed: sym!(c"cuEventElapsedTime", EventElapsed),
                begin: sym!(c"cuStreamBeginCapture_v2", Begin),
                end: sym!(c"cuStreamEndCapture", End),
                nodes: sym!(c"cuGraphGetNodes", Nodes),
                instantiate: sym!(c"cuGraphInstantiateWithFlags", Instantiate),
                graph_destroy: sym!(c"cuGraphDestroy", GraphCall),
                exec_destroy: sym!(c"cuGraphExecDestroy", GraphCall),
                upload: sym!(c"cuGraphUpload", GraphStream),
                launch: sym!(c"cuGraphLaunch", GraphStream),
                _library: l,
            })
        }
        pub(crate) fn stream_create(&self, nonblocking: bool) -> Result<usize> {
            let mut s = std::ptr::null_mut();
            check("cuStreamCreate", unsafe {
                (self.create)(&mut s, u32::from(nonblocking))
            })?;
            if s.is_null() {
                return Err(Error::InvalidDriverValue("cuStreamCreate"));
            }
            Ok(s as usize)
        }
        pub(crate) fn stream_destroy(&self, s: usize) -> Result<()> {
            check("cuStreamDestroy_v2", unsafe { (self.destroy)(s as Handle) })
        }
        pub(crate) fn stream_sync(&self, s: usize) -> Result<()> {
            check("cuStreamSynchronize", unsafe { (self.sync)(s as Handle) })
        }
        pub(crate) fn stream_query(&self, s: usize) -> Result<bool> {
            let q = unsafe { (self.query)(s as Handle) };
            if q == 600 {
                Ok(false)
            } else {
                check("cuStreamQuery", q).map(|()| true)
            }
        }
        pub(crate) fn stream_priority(&self, s: usize) -> Result<i32> {
            let mut p = 0;
            check("cuStreamGetPriority", unsafe {
                (self.priority)(s as Handle, &mut p)
            })?;
            Ok(p)
        }
        pub(crate) fn stream_wait(&self, s: usize, e: usize) -> Result<()> {
            check("cuStreamWaitEvent", unsafe {
                (self.wait)(s as Handle, e as Handle, 0)
            })
        }
        pub(crate) fn event_create(&self, timing: bool) -> Result<usize> {
            let mut e = std::ptr::null_mut();
            check("cuEventCreate", unsafe {
                (self.event_create)(&mut e, if timing { 0 } else { 2 })
            })?;
            if e.is_null() {
                return Err(Error::InvalidDriverValue("cuEventCreate"));
            }
            Ok(e as usize)
        }
        pub(crate) fn event_destroy(&self, e: usize) -> Result<()> {
            check("cuEventDestroy_v2", unsafe {
                (self.event_destroy)(e as Handle)
            })
        }
        pub(crate) fn event_record(&self, e: usize, s: usize) -> Result<()> {
            check("cuEventRecord", unsafe {
                (self.event_record)(e as Handle, s as Handle)
            })
        }
        pub(crate) fn event_query(&self, e: usize) -> Result<bool> {
            let q = unsafe { (self.event_query)(e as Handle) };
            if q == 600 {
                Ok(false)
            } else {
                check("cuEventQuery", q).map(|()| true)
            }
        }
        pub(crate) fn event_sync(&self, e: usize) -> Result<()> {
            check("cuEventSynchronize", unsafe {
                (self.event_sync)(e as Handle)
            })
        }
        pub(crate) fn elapsed(&self, a: usize, b: usize) -> Result<f32> {
            let mut ms = 0.;
            check("cuEventElapsedTime", unsafe {
                (self.elapsed)(&mut ms, a as Handle, b as Handle)
            })?;
            if !ms.is_finite() || ms < 0. {
                return Err(Error::InvalidDriverValue("cuEventElapsedTime"));
            }
            Ok(ms)
        }
        pub(crate) fn begin(&self, s: usize) -> Result<()> {
            check("cuStreamBeginCapture_v2", unsafe {
                (self.begin)(s as Handle, 1)
            })
        } // ThreadLocal
        pub(crate) fn end(&self, s: usize) -> Result<usize> {
            let mut g = std::ptr::null_mut();
            check("cuStreamEndCapture", unsafe {
                (self.end)(s as Handle, &mut g)
            })?;
            if g.is_null() {
                return Err(Error::InvalidDriverValue("cuStreamEndCapture"));
            }
            Ok(g as usize)
        }
        pub(crate) fn nodes(&self, g: usize) -> Result<usize> {
            let mut n = 0;
            check("cuGraphGetNodes", unsafe {
                (self.nodes)(g as Handle, std::ptr::null_mut(), &mut n)
            })?;
            Ok(n)
        }
        pub(crate) fn instantiate(&self, g: usize) -> Result<usize> {
            let mut e = std::ptr::null_mut();
            check("cuGraphInstantiateWithFlags", unsafe {
                (self.instantiate)(&mut e, g as Handle, 0)
            })?;
            if e.is_null() {
                return Err(Error::InvalidDriverValue("cuGraphInstantiateWithFlags"));
            }
            Ok(e as usize)
        }
        pub(crate) fn graph_destroy(&self, g: usize) -> Result<()> {
            check("cuGraphDestroy", unsafe {
                (self.graph_destroy)(g as Handle)
            })
        }
        pub(crate) fn exec_destroy(&self, e: usize) -> Result<()> {
            check("cuGraphExecDestroy", unsafe {
                (self.exec_destroy)(e as Handle)
            })
        }
        pub(crate) fn upload(&self, e: usize, s: usize) -> Result<()> {
            check("cuGraphUpload", unsafe {
                (self.upload)(e as Handle, s as Handle)
            })
        }
        pub(crate) fn launch(&self, e: usize, s: usize) -> Result<()> {
            check("cuGraphLaunch", unsafe {
                (self.launch)(e as Handle, s as Handle)
            })
        }
    }
}
#[cfg(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub(crate) use platform::Api;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
pub(crate) struct Api;
#[cfg(not(all(
    feature = "cuda-driver",
    target_os = "linux",
    target_pointer_width = "64"
)))]
impl Api {
    pub(crate) fn load() -> Result<Self> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_create(&self, _: bool) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_sync(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_query(&self, _: usize) -> Result<bool> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_priority(&self, _: usize) -> Result<i32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn stream_wait(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_create(&self, _: bool) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_record(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_query(&self, _: usize) -> Result<bool> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn event_sync(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn elapsed(&self, _: usize, _: usize) -> Result<f32> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn begin(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn end(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn nodes(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn instantiate(&self, _: usize) -> Result<usize> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn graph_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn exec_destroy(&self, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn upload(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
    pub(crate) fn launch(&self, _: usize, _: usize) -> Result<()> {
        Err(Error::UnsupportedPlatform)
    }
}
