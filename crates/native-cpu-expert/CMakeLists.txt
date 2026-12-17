cmake_minimum_required(VERSION 3.20)
project(leleka_native_cpu_expert LANGUAGES C CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  message(FATAL_ERROR "Closed CPU miss port requires Linux x86-64")
endif()
# Root supplies its sealed checkout; never fetch or silently substitute a backend.
set(LELEKA_GGML_SOURCE_DIR "" CACHE PATH "Root-sealed llama.cpp source")
set(LELEKA_GGML_SOURCE_COMMIT "" CACHE STRING "Root-verified source commit")
if(NOT LELEKA_GGML_SOURCE_COMMIT STREQUAL "3cf03257f219afbe7334045ff7c6a06ac68c627d" OR
   NOT EXISTS "${LELEKA_GGML_SOURCE_DIR}/ggml/CMakeLists.txt")
  message(FATAL_ERROR "Pinned ggml source and verified commit are required")
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
foreach(flag GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
  set(${flag} ON CACHE BOOL "" FORCE)
endforeach()
add_subdirectory("${LELEKA_GGML_SOURCE_DIR}/ggml" "${CMAKE_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)
add_library(leleka_native_cpu_expert STATIC
  src/miss_abi.cpp src/native_expert.cpp src/pool.cpp src/expert_layout.cpp
  src/expert.cpp src/q2_avx2.cpp src/iq_avx512.cpp src/iq_avx2.cpp src/kq_avx2.cpp)
target_compile_features(leleka_native_cpu_expert PRIVATE cxx_std_17)
target_compile_definitions(leleka_native_cpu_expert PRIVATE LELEKA_NATIVE_EXPERTS=1)
target_include_directories(leleka_native_cpu_expert PRIVATE include)
# Source-local ISA flags exactly match the imported native CPU target. The
# portable ABI/probe/pool translation units never inherit AVX-512 flags.
set_source_files_properties(src/expert.cpp src/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
  "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
set_source_files_properties(src/q2_avx2.cpp src/iq_avx2.cpp src/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS
  "-mavx2;-mfma;-mf16c")
find_package(Threads REQUIRED)
target_link_libraries(leleka_native_cpu_expert PUBLIC ggml-cpu ggml-base Threads::Threads)
