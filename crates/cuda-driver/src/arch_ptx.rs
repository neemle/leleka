//! Per-architecture module images (docs/sm86-assets.md).
//!
//! Every PTX asset of this crate is sealed for sm_120 and every pin, length and digest check in the asset
//! admission code is made on those bytes, unchanged. Without the cargo feature `sm86` this module is the identity
//! and the build is exactly the sm_120 one.
//!
//! With `sm86`, the one place that hands an image to `cuModuleLoadData` (`image`, called at every load site) swaps a
//! sealed sm_120 image for its sm_86 companion when the current device is 8.6 <= cc < 12.0. The companion is found by
//! the SHA-256 of the sealed sm_120 body (`sm86_table`, generated and verified by scripts/gpu-bringup/sm86_assets.py)
//! and is itself admitted only through `sealed_ptx::pinned` (exact length, one terminal NUL, digest). An image with no
//! companion, a companion that fails its pin, an unknown device or any driver query error leaves the sealed image in
//! place, so the driver refuses the load; nothing unpinned is ever loaded.

/// Accept the compute-capability major of the scalar-MTP and prefill modules (sm_120 sealed, or an sm_86-class
/// device when the companions are built in).
#[inline]
pub(crate) fn cc_major_ok(major: i32) -> bool {
    major == 12 || (cfg!(feature = "sm86") && (8..12).contains(&major))
}

/// Accept the (major, minor) of the MMQ resident modules (sm_120 exactly, or >= 8.6 below 12.0 with `sm86`).
#[inline]
pub(crate) fn mmq_cc_ok(major: i32, minor: i32) -> bool {
    (major, minor) == (12, 0) || (cfg!(feature = "sm86") && companion_cc(major, minor))
}

/// Devices the sm_86 companions are valid for: PTX built for sm_86 loads on every device with cc >= 8.6, and the
/// sealed sm_120 image keeps the cc 12.x devices.
#[inline]
pub(crate) fn companion_cc(major: i32, minor: i32) -> bool {
    (major, minor) >= (8, 6) && major < 12
}

/// The sealed image can be loaded by the current device: always without `sm86`; with it, on a cc < 12 device only if a
/// pinned companion exists. Needs a current context.
#[cfg(feature = "sm86")]
pub(crate) fn loadable(ptx: &[u8]) -> bool {
    match imp::current_cc() {
        Some((major, minor)) if companion_cc(major, minor) => companion_for(ptx).is_some(),
        Some(_) => true,
        None => false,
    }
}

/// The current device runs the sealed sm_120 images natively (cc >= 12). Needs a current context.
#[cfg(feature = "sm86")]
pub(crate) fn native_sm120() -> bool {
    matches!(imp::current_cc(), Some((major, _)) if major >= 12)
}

#[cfg(not(feature = "sm86"))]
#[inline]
pub(crate) fn image(ptx: &[u8]) -> &[u8] {
    ptx
}

#[cfg(feature = "sm86")]
pub(crate) fn image(ptx: &[u8]) -> &[u8] {
    match imp::current_cc() {
        Some((major, minor)) if companion_cc(major, minor) => companion_for(ptx).unwrap_or_else(|| {
            if std::env::var_os("LELEKA_SM86_TRACE").is_some() {
                let end = ptx.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
                let d = crate::qwen_ffi::sha256(&ptx[..end]);
                eprintln!("sm86: no companion for an image of {end} bytes (sha256 {:02x}{:02x}{:02x}{:02x}..); passed through", d[0], d[1], d[2], d[3]);
            }
            ptx
        }),
        _ => ptx,
    }
}

/// The pinned sm_86 companion of a sealed sm_120 image, if there is one.
#[cfg(feature = "sm86")]
pub(crate) fn companion_for(ptx: &[u8]) -> Option<&'static [u8]> {
    // some assets are stored with their own NUL and then get another from `concat!(.., "\0")`: strip every terminal NUL
    let end = ptx.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    let body = &ptx[..end];
    let key = crate::qwen_ffi::sha256(body);
    let table = crate::sm86_table::COMPANIONS;
    let at = table.binary_search_by(|c| c.key.cmp(&key)).ok()?;
    let c = &table[at];
    let pinned = crate::sealed_ptx::pinned(c.ptx, Some((c.len, c.sha)));
    if pinned.is_some() && std::env::var_os("LELEKA_SM86_TRACE").is_some() {
        eprintln!(
            "sm86: companion {} ({} bytes) replaces the sealed sm_120 image",
            c.name,
            c.len - 1
        );
    }
    pinned
}

#[cfg(all(feature = "sm86", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
mod imp {
    use std::ffi::{c_int, c_void};

    type CtxGetDevice = unsafe extern "C" fn(*mut c_int) -> c_int;
    type DeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;

    /// (major, minor) of the device that is current on this thread, from the already loaded libcuda.so.1.
    pub(super) fn current_cc() -> Option<(i32, i32)> {
        // SAFETY: fixed library name; RTLD_NOLOAD only returns a handle if the caller's own Api already loaded it, and
        // the extra reference is dropped below.
        let handle =
            unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        if handle.is_null() {
            return None;
        }
        let result = (|| {
            // SAFETY: fixed driver symbol names, paired with their documented signatures.
            let get: CtxGetDevice = unsafe { symbol(handle, c"cuCtxGetDevice")? };
            let attr: DeviceGetAttribute = unsafe { symbol(handle, c"cuDeviceGetAttribute")? };
            let mut device = 0;
            let (mut major, mut minor) = (0, 0);
            // SAFETY: valid writable outputs; a current context is the caller's precondition for a module load.
            unsafe {
                if get(&mut device) != 0
                    || attr(&mut major, 75, device) != 0
                    || attr(&mut minor, 76, device) != 0
                {
                    return None;
                }
            }
            Some((major, minor))
        })();
        // SAFETY: the handle returned above, closed exactly once.
        unsafe {
            libc::dlclose(handle);
        }
        result
    }

    /// # Safety
    /// `T` must be the exact `extern "C"` signature of the named driver function.
    unsafe fn symbol<T: Copy>(handle: *mut c_void, name: &std::ffi::CStr) -> Option<T> {
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
        // SAFETY: valid dlopen handle and a static C name.
        let address = unsafe { libc::dlsym(handle, name.as_ptr()) };
        if address.is_null() {
            None
        } else {
            // SAFETY: function pointers and data pointers have the same size on Linux64; signature per the caller.
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) })
        }
    }
}

#[cfg(all(
    feature = "sm86",
    not(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))
))]
mod imp {
    pub(super) fn current_cc() -> Option<(i32, i32)> {
        None
    }
}

#[cfg(all(test, feature = "sm86"))]
mod tests {
    use super::*;
    use crate::sm86_table::COMPANIONS;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn src() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    fn sealed_files() -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        for dir in ["src", "assets", "kernels"] {
            for entry in std::fs::read_dir(src().join(dir)).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().and_then(|e| e.to_str()) == Some("ptx") {
                    let bytes = std::fs::read(&path).unwrap();
                    out.push((
                        path.file_name().unwrap().to_string_lossy().into_owned(),
                        bytes,
                    ));
                }
            }
        }
        out
    }

    fn body(bytes: &[u8]) -> &[u8] {
        bytes.strip_suffix(&[0]).unwrap_or(bytes)
    }

    fn entries(ptx: &[u8]) -> BTreeMap<String, usize> {
        let text = std::str::from_utf8(ptx).unwrap();
        let mut out = BTreeMap::new();
        for (at, _) in text.match_indices(".entry ") {
            let head = &text[..at];
            if !(head.ends_with('\n') || head.ends_with(".visible ")) {
                continue;
            }
            let tail = &text[at + ".entry ".len()..];
            let open = tail.find('(').unwrap();
            let close = tail.find(')').unwrap();
            out.insert(
                tail[..open].to_string(),
                tail[open..close].matches(".param").count(),
            );
        }
        out
    }

    #[test]
    fn table_is_sorted_unique_and_every_companion_passes_its_pin() {
        for pair in COMPANIONS.windows(2) {
            assert!(
                pair[0].key < pair[1].key,
                "{} / {}",
                pair[0].name,
                pair[1].name
            );
        }
        for c in COMPANIONS {
            let pinned = crate::sealed_ptx::pinned(c.ptx, Some((c.len, c.sha)));
            assert!(pinned.is_some(), "{} fails its pin", c.name);
        }
    }

    #[test]
    fn every_companion_is_sm86_and_exports_what_its_sealed_original_exports() {
        let sealed: Vec<_> = sealed_files()
            .into_iter()
            .map(|(name, bytes)| (name, crate::qwen_ffi::sha256(body(&bytes)), bytes))
            .collect();
        for c in COMPANIONS {
            let originals: Vec<_> = sealed.iter().filter(|(_, key, _)| *key == c.key).collect();
            assert!(
                !originals.is_empty(),
                "{}: no sealed sm_120 file has the table key",
                c.name
            );
            let text = std::str::from_utf8(body(c.ptx)).unwrap();
            let targets: Vec<_> = text.lines().filter(|l| l.starts_with(".target")).collect();
            assert_eq!(targets, [".target sm_86"], "{}", c.name);
            assert!(text.lines().any(|l| l == ".address_size 64"), "{}", c.name);
            assert!(!text.contains("UNSEALED"), "{}", c.name);
            for (name, _, original) in originals {
                assert_eq!(
                    entries(body(original)),
                    entries(body(c.ptx)),
                    "{} vs {name}",
                    c.name
                );
            }
        }
    }

    #[test]
    fn every_sealed_sm120_file_has_a_companion_or_a_documented_reason() {
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(src().join("ptx-sm86/MANIFEST.json")).unwrap())
                .unwrap();
        let not_built: Vec<&str> = manifest["not_built"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["name"].as_str().unwrap())
            .collect();
        let portable: Vec<&str> = manifest["portable_no_companion_needed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["path"].as_str().unwrap().rsplit('/').next().unwrap())
            .collect();
        let placeholders: Vec<&str> = manifest["unsealed_sm120_placeholders"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().rsplit('/').next().unwrap())
            .collect();
        for (name, bytes) in sealed_files() {
            let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]).into_owned();
            let is_sm120 = head.lines().any(|l| l == ".target sm_120");
            if !is_sm120 || head.contains("UNSEALED") {
                continue;
            }
            let key = crate::qwen_ffi::sha256(body(&bytes));
            let has = COMPANIONS.binary_search_by(|c| c.key.cmp(&key)).is_ok();
            assert!(
                has || not_built.contains(&name.as_str()) || portable.contains(&name.as_str()),
                "{name}: sealed sm_120 PTX with no companion and no not_built record"
            );
        }
        // the placeholders have no companion by design: they cannot be loaded on any device until sealed
        assert!(
            placeholders
                .iter()
                .all(|p| !COMPANIONS.iter().any(|c| c.name == *p))
        );
    }

    #[test]
    fn lookup_swaps_only_sealed_images_and_only_to_a_pinned_companion() {
        let (name, bytes) = sealed_files()
            .into_iter()
            .find(|(n, _)| n == "device_poison.ptx")
            .expect("device_poison.ptx");
        let mut stored = body(&bytes).to_vec();
        stored.push(0);
        let swapped = companion_for(&stored).unwrap_or_else(|| panic!("{name}: no companion"));
        assert!(swapped.ends_with(&[0]) && swapped != stored.as_slice());
        // with or without the terminal NUL the same key is computed
        assert_eq!(companion_for(body(&bytes)), Some(swapped));
        // anything else, including a one-byte change, is not swapped
        let mut changed = stored.clone();
        changed[8] ^= 1;
        assert!(companion_for(&changed).is_none());
        // an asset stored with a NUL and given a second one by concat!(.., "\0") (qsa_native_batch) maps to the same companion
        let mut doubled = stored.clone();
        doubled.push(0);
        assert_eq!(companion_for(&doubled), Some(swapped));
        assert!(companion_for(b"").is_none());
    }

    #[test]
    fn capability_gates() {
        assert!(
            cc_major_ok(12)
                && cc_major_ok(8)
                && cc_major_ok(9)
                && !cc_major_ok(7)
                && !cc_major_ok(13)
        );
        assert!(
            mmq_cc_ok(12, 0)
                && mmq_cc_ok(8, 6)
                && mmq_cc_ok(8, 9)
                && !mmq_cc_ok(8, 0)
                && !mmq_cc_ok(12, 1)
        );
        assert!(
            companion_cc(8, 6) && companion_cc(9, 0) && !companion_cc(8, 0) && !companion_cc(12, 0)
        );
    }
}
