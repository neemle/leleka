/* ggml_msvc_stubs.c - link support for MSVC builds.
 *
 * third_party/ggml/ggml-quants.c calls four functions that live in ggml.c, which is not vendored.
 * GNU toolchains drop the unreferenced code (build.rs compiles with -ffunction-sections), so nothing
 * needs them; the MSVC linker keeps the object and reports the four symbols as unresolved. These
 * stubs make that link succeed. They are only reachable from quantizers and validators this crate
 * does not call; if one ever is called it aborts, loudly, instead of returning wrong sizes.
 * Compiled only for MSVC targets (see build.rs). */
#include <stdint.h>
#include <stdlib.h>

void ggml_abort(const char *file, int line, const char *fmt, ...) {
    (void)file;
    (void)line;
    (void)fmt;
    abort();
}

size_t ggml_type_size(int type) {
    (void)type;
    abort();
}

size_t ggml_row_size(int type, int64_t ne) {
    (void)type;
    (void)ne;
    abort();
}

const char *ggml_type_name(int type) {
    (void)type;
    abort();
}
