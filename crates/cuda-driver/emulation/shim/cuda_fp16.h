#pragma once
#include <cstdint>
struct __half { uint16_t bits; };
inline __half __ushort_as_half(unsigned short b) { __half h; h.bits = b; return h; }
inline float __half2float(__half h) { _Float16 f; __builtin_memcpy(&f, &h.bits, 2); return (float)f; }
