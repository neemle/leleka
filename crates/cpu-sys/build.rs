//! Builds the C kernels, one translation unit per ISA level, each with its own flags.
//! No CMake: the `cc` crate drives MSVC or a GNU/clang compiler.

fn base() -> cc::Build {
    let mut build = cc::Build::new();
    build.include("csrc").opt_level(2).warnings(true);
    build
}

fn main() {
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(leleka_avxvnni)");

    base()
        .file("csrc/dot_scalar.c")
        .compile("leleka_cpu_scalar");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if arch != "x86_64" {
        return;
    }
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");

    let mut avx2 = base();
    avx2.file("csrc/dot_avx2.c");
    avx2.flag(if msvc { "/arch:AVX2" } else { "-mavx2" });
    avx2.compile("leleka_cpu_avx2");

    // AVX-VNNI needs compiler support (MSVC with /arch:AVX2 provides the intrinsic; GCC 11+ and
    // clang 12+ need -mavxvnni). If the compiler lacks it, the level is simply not built and the
    // Rust side reports it as unsupported.
    let mut vnni = base();
    vnni.file("csrc/dot_avxvnni.c");
    let flags_ok = if msvc {
        vnni.flag("/arch:AVX2");
        true
    } else {
        vnni.flag("-mavx2");
        vnni.is_flag_supported("-mavxvnni").unwrap_or(false) && {
            vnni.flag("-mavxvnni");
            true
        }
    };
    if flags_ok {
        vnni.compile("leleka_cpu_avxvnni");
        println!("cargo:rustc-cfg=leleka_avxvnni");
    } else {
        println!("cargo:warning=compiler lacks -mavxvnni; AVX-VNNI kernels are not built");
    }
}
