cmake_minimum_required(VERSION 3.24)
project(leleka_kar_gpu_smoke LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "The pinned libkar reader uses Linux mmap and requires Linux")
endif()

enable_language(CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "NVIDIA GPU architectures" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(leleka_kar_cuda STATIC vendor/libkar.cu)
target_include_directories(leleka_kar_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
target_link_libraries(leleka_kar_cuda PUBLIC CUDA::cudart)
set_target_properties(leleka_kar_cuda PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)

add_library(leleka_kar_ple_cache STATIC src/kar_ple_cache.cu)
target_include_directories(leleka_kar_ple_cache PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
target_link_libraries(leleka_kar_ple_cache PUBLIC CUDA::cudart)
set_target_properties(leleka_kar_ple_cache PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)

add_executable(leleka-kar-ple-cache-probe src/kar_ple_cache_probe.cpp)
target_compile_features(leleka-kar-ple-cache-probe PRIVATE cxx_std_20)
target_link_libraries(leleka-kar-ple-cache-probe PRIVATE leleka_kar_cuda leleka_kar_ple_cache)

add_executable(leleka-kar-gpu-smoke src/kar_gpu_smoke.cpp)
target_compile_features(leleka-kar-gpu-smoke PRIVATE cxx_std_20)
target_link_libraries(leleka-kar-gpu-smoke PRIVATE leleka_kar_cuda)

add_executable(leleka-kar-sparse-row-smoke src/kar_sparse_row_smoke.cu)
set_target_properties(leleka-kar-sparse-row-smoke PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_link_libraries(leleka-kar-sparse-row-smoke PRIVATE leleka_kar_cuda)

add_executable(leleka-kar-row-cache-smoke src/kar_row_cache_smoke.cu)
set_target_properties(leleka-kar-row-cache-smoke PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_link_libraries(leleka-kar-row-cache-smoke PRIVATE leleka_kar_cuda)

add_library(leleka_kar_expert STATIC src/kar_expert.cu)
target_include_directories(leleka_kar_expert PUBLIC include vendor)
target_link_libraries(leleka_kar_expert PUBLIC CUDA::cudart)
set_target_properties(leleka_kar_expert PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
add_executable(leleka-kar-expert-probe src/kar_expert_probe.cpp)
target_compile_features(leleka-kar-expert-probe PRIVATE cxx_std_20)
target_link_libraries(leleka-kar-expert-probe PRIVATE leleka_kar_cuda leleka_kar_expert)

enable_testing()
add_executable(leleka-kar-expert-test src/kar_expert_test.cpp)
target_compile_features(leleka-kar-expert-test PRIVATE cxx_std_20)
target_link_libraries(leleka-kar-expert-test PRIVATE leleka_kar_expert)
add_test(NAME kar_expert_component COMMAND leleka-kar-expert-test)
set_tests_properties(kar_expert_component PROPERTIES TIMEOUT 60)
add_library(leleka_kar_miss STATIC src/kar_expert_miss.cpp)
target_compile_features(leleka_kar_miss PRIVATE cxx_std_20)
target_link_libraries(leleka_kar_miss PUBLIC leleka_kar_expert leleka_kar_cuda)
add_executable(leleka-kar-expert-miss-test src/kar_expert_miss_test.cpp)
target_compile_features(leleka-kar-expert-miss-test PRIVATE cxx_std_20)
target_link_libraries(leleka-kar-expert-miss-test PRIVATE leleka_kar_miss)
add_test(NAME kar_expert_miss COMMAND leleka-kar-expert-miss-test "${CMAKE_BINARY_DIR}/expert-fixture.kar")
set_tests_properties(kar_expert_miss PROPERTIES TIMEOUT 60)
