// Model shape the CUDA kernels are compiled for.  One kernel set per shape, both shipped side by side and picked at run
// time by the model profile:
//   (no define)                  Flash-Next (qwen4exp, 2560 wide) - the sealed assets
//   -DLELEKA_GEOMETRY_Q4_LITE=1  q4_lite (Qwen4-35B-A3B, 2048 wide) - scripts/gpu-bringup/geometry_sets.py
// Values are plain macros: with the default shape a kernel preprocesses to the literals it had before.
// Reference: Strata engine/include/strata/core/geometries/{flash_next,q4_lite}.hpp.
#pragma once

#if defined(LELEKA_GEOMETRY_Q4_LITE)
#define LK_N_EMBD 2048
#define LK_N_HEAD 16
#define LK_SSM_V_HEADS 32
#define LK_HC_LR 256
#define LK_N_EXPERT 256
#define LK_N_EXPERT_USED 8
#define LK_N_FF 512
#else
#define LK_N_EMBD 2560
#define LK_N_HEAD 24
#define LK_SSM_V_HEADS 48
#define LK_HC_LR 320
#define LK_N_EXPERT 512
#define LK_N_EXPERT_USED 10
#define LK_N_FF 640
#endif

// The same in both shapes.
#define LK_N_HEAD_KV 2
#define LK_HEAD_DIM 256
#define LK_HC 4
#define LK_SSM_STATE 128
#define LK_SSM_K_HEADS 16
#define LK_PLE_HEADS 16

// Derived.
#define LK_HEADS_PER_KV (LK_N_HEAD / LK_N_HEAD_KV)
#define LK_SSM_CONV_CHANNELS (2 * LK_SSM_STATE * LK_SSM_K_HEADS + LK_SSM_STATE * LK_SSM_V_HEADS)
#define LK_PLE_ROW_VALUES (LK_N_EMBD / LK_PLE_HEADS)
