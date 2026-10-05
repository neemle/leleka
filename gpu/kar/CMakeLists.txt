cmake_minimum_required(VERSION 3.24)
project(strata_kar_gpu_smoke LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The pinned libkar reader uses Linux mmap and requires Linux")
endif()

enable_language(CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "NVIDIA GPU architectures" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(strata_kar_cuda STATIC vendor/libkar.cu)
target_include_directories(strata_kar_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
target_link_libraries(strata_kar_cuda PUBLIC CUDA::cudart)
set_target_properties(strata_kar_cuda PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)

add_library(strata_kar_ple_cache STATIC src/kar_ple_cache.cu)
target_include_directories(strata_kar_ple_cache PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
target_link_libraries(strata_kar_ple_cache PUBLIC CUDA::cudart)
set_target_properties(strata_kar_ple_cache PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)

add_executable(strata-kar-ple-cache-probe src/kar_ple_cache_probe.cpp)
target_compile_features(strata-kar-ple-cache-probe PRIVATE cxx_std_20)
target_link_libraries(strata-kar-ple-cache-probe PRIVATE strata_kar_cuda strata_kar_ple_cache)

add_executable(strata-kar-gpu-smoke src/kar_gpu_smoke.cpp)
target_compile_features(strata-kar-gpu-smoke PRIVATE cxx_std_20)
target_link_libraries(strata-kar-gpu-smoke PRIVATE strata_kar_cuda)

add_executable(strata-kar-sparse-row-smoke src/kar_sparse_row_smoke.cu)
set_target_properties(strata-kar-sparse-row-smoke PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_link_libraries(strata-kar-sparse-row-smoke PRIVATE strata_kar_cuda)

add_executable(strata-kar-row-cache-smoke src/kar_row_cache_smoke.cu)
set_target_properties(strata-kar-row-cache-smoke PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_link_libraries(strata-kar-row-cache-smoke PRIVATE strata_kar_cuda)

add_library(strata_kar_expert STATIC src/kar_expert.cu)
target_include_directories(strata_kar_expert PUBLIC include vendor)
target_link_libraries(strata_kar_expert PUBLIC CUDA::cudart)
set_target_properties(strata_kar_expert PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
add_executable(strata-kar-expert-probe src/kar_expert_probe.cpp)
target_compile_features(strata-kar-expert-probe PRIVATE cxx_std_20)
target_link_libraries(strata-kar-expert-probe PRIVATE strata_kar_cuda strata_kar_expert)

enable_testing()
add_executable(strata-kar-expert-test src/kar_expert_test.cpp)
target_compile_features(strata-kar-expert-test PRIVATE cxx_std_20)
target_link_libraries(strata-kar-expert-test PRIVATE strata_kar_expert)
add_test(NAME kar_expert_component COMMAND strata-kar-expert-test)
set_tests_properties(kar_expert_component PROPERTIES TIMEOUT 60)
add_library(strata_kar_miss STATIC src/kar_expert_miss.cpp)
target_compile_features(strata_kar_miss PRIVATE cxx_std_20)
target_link_libraries(strata_kar_miss PUBLIC strata_kar_expert strata_kar_cuda)
add_executable(strata-kar-expert-miss-test src/kar_expert_miss_test.cpp)
target_compile_features(strata-kar-expert-miss-test PRIVATE cxx_std_20)
target_link_libraries(strata-kar-expert-miss-test PRIVATE strata_kar_miss)
add_test(NAME kar_expert_miss COMMAND strata-kar-expert-miss-test "${CMAKE_BINARY_DIR}/expert-fixture.kar")
set_tests_properties(kar_expert_miss PROPERTIES TIMEOUT 60)
