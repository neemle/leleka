// Read-only diagnosis: original host powf is runtime libm dependent.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
int main(){volatile float base=10000000.0f;const float x=powf(base,-2.0f/64);uint32_t word;std::memcpy(&word,&x,4);std::printf("original_runtime_host_theta=%08x value=%.9g\n",word,x);}
