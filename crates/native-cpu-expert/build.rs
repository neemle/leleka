//! CPU numerical consumers are Rust; no C++/GGML archives are linked.
fn main() {
    // The remaining extern calls are system libc/libm (affinity, stack admission,
    // and Original's float expf), not model kernels or a C++ runtime.
    println!("cargo:rerun-if-changed=src/rust_codebooks.rs");
}
