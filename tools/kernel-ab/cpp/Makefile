# tools/kernel-ab/cpp/Makefile - STRA-248 (S0.8a): the out-of-tree C++ reference driver `kab`.
#
# WHY A MAKEFILE AND NOT CMAKE (orchestrator decision 2026-10-28, comment 49943e61 on STRA-248): the Linux server has
# no cmake and nothing may be installed there.  The driver build therefore compiles the needed translation units of
# engine/strata/src/kernels/cpu and of the pinned ggml (llama.cpp 3cf03257f) with the system g++ / gcc / make, in a build
# directory OUTSIDE the tree.  The flags below are TRANSCRIBED from engine/strata/CMakeLists.txt (Release, GGML_NATIVE=ON,
# STRATA_PORTABLE=OFF, STRATA_ISA_FLOOR empty, STRATA_NATIVE_EXPERTS=ON, STRATA_ENABLE_CUDA=OFF) and from ggml's own
# CMakeLists at the pinned commit; `make check-pin` greps CMakeLists.txt for every transcribed per-file option string, so a
# drift of the engine's flags is detected rather than silently copied.  engine/strata is read, never edited.
#
# Usage:   make -C tools/kernel-ab/cpp BUILD=<build dir outside the tree>      (builds <BUILD>/kab)
#          make -C tools/kernel-ab/cpp BUILD=<dir> check-pin                    (flag transcription vs CMakeLists.txt)
# Optional: GGML_DIR=<llama.cpp checkout at the pinned commit> (default: fetched into <BUILD>/llama.cpp, one shallow fetch
#          of the pinned commit from github.com/ggml-org/llama.cpp, exactly what FetchContent in CMakeLists.txt does).
#          REPO=<repo root> (default: three levels up).  JOBS via make -j.
SHELL := /bin/bash

REPO    ?= $(abspath $(CURDIR)/../../..)
STRATA  := $(REPO)/engine/strata
ifndef BUILD
$(error BUILD=<build directory outside the tree> is required)
endif
override BUILD := $(abspath $(BUILD))
ifneq ($(filter $(REPO)/%,$(BUILD)/),)
$(error BUILD must be outside the repository tree ($(REPO)))
endif
GGML_PIN := 3cf03257f219afbe7334045ff7c6a06ac68c627d
GGML_URL := https://github.com/ggml-org/llama.cpp.git
GGML_DIR ?= $(BUILD)/llama.cpp
GG       := $(GGML_DIR)/ggml

CC  := gcc
CXX := g++
export TMPDIR := $(BUILD)/tmp

# ---- flags (see the header) -------------------------------------------------------------------------------------------
# CMake Release for GCC: -O3 -DNDEBUG.  Strata: CMAKE_CXX_STANDARD 20, extensions OFF.  ggml (its own CMakeLists): C 11 with
# GNU extensions, C++ 17 without.  Warning flags (-Wall ...) are not codegen and are left out.
STRATA_VERSION := $(shell sed -n 's/^project.strata VERSION \([0-9.]*\).*/\1/p' $(STRATA)/CMakeLists.txt | head -1)
STRATA_CXX_FLAGS := -O3 -DNDEBUG -std=c++20 -DSTRATA_VERSION=\"$(STRATA_VERSION)\" -DSTRATA_NATIVE_EXPERTS=1
STRATA_INC := -I$(STRATA)/include -I$(STRATA)/third_party/ggml -I$(GG)/include
GGML_DEFS := -D_XOPEN_SOURCE=600 -D_GNU_SOURCE -DGGML_SCHED_MAX_COPIES=4
GGML_C_FLAGS   := -O3 -DNDEBUG -std=gnu11 $(GGML_DEFS)
GGML_CXX_FLAGS := -O3 -DNDEBUG -std=c++17 $(GGML_DEFS)
GGML_BASE_INC  := -I$(GG)/src -I$(BUILD)/ggml-gen -I$(GG)/include
GGML_CPU_INC   := -I$(GG) -I$(GG)/src -I$(GG)/src/ggml-cpu -I$(GG)/include
# ggml-cpu with GGML_NATIVE=ON on x86: -march=native; GGML_CPU_REPACK default ON; GGML_LLAMAFILE / OpenMP / HBM off.
GGML_CPU_ARCH  := -march=native -DGGML_USE_CPU_REPACK

# Per-file options of strata_kernels_cpu (CMakeLists.txt: set_source_files_properties), joined with spaces.
OPT_AVX512_EXPERT := -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma
OPT_AVX2          := -mavx2 -mfma -mf16c
OPT_AVX512_IQ     := -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mavx512vpopcntdq -mbmi2 -mf16c -mfma
OPT_TQ512         := -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavx512vbmi -mavx2 -mfma -mf16c
OPT_AVX1          := -mavx
OPT_AVX1_NOAVX2   := -msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c

KDIR := $(STRATA)/src/kernels/cpu
# source -> extra options
KSRC_OPTS_expert        := $(OPT_AVX512_EXPERT)
KSRC_OPTS_q2_avx2       := $(OPT_AVX2)
KSRC_OPTS_iq_avx512     := $(OPT_AVX512_IQ)
KSRC_OPTS_nvfp4_avx512  := $(OPT_AVX512_IQ)
KSRC_OPTS_iq_avx2       := $(OPT_AVX2)
KSRC_OPTS_kq_avx2       := $(OPT_AVX2)
KSRC_OPTS_nvfp4_avx2    := $(OPT_AVX2)
KSRC_OPTS_tq_avx2       := $(OPT_AVX2)
KSRC_OPTS_tq_avx512     := $(OPT_TQ512)
KSRC_OPTS_kq_avx1       := $(OPT_AVX1)
KSRC_OPTS_q2_avx1       := $(OPT_AVX1_NOAVX2)
KSRC_OPTS_iq_avx1       := $(OPT_AVX1_NOAVX2)
KSRCS := expert pool expert_layout q2_avx2 hadamard native_expert iq_avx512 iq_avx2 kq_avx2 kq_avx1 q2_avx1 iq_avx1 \
         nvfp4_avx512 nvfp4_avx2 tq_cpu tq_avx2 tq_avx512
KOBJ := $(addprefix $(BUILD)/strata/,$(addsuffix .o,$(KSRCS)))

GGML_BASE_C   := ggml.c ggml-alloc.c ggml-quants.c
GGML_BASE_CXX := ggml.cpp ggml-backend.cpp ggml-backend-meta.cpp ggml-opt.cpp ggml-threading.cpp gguf.cpp
GGML_CPU_C    := ggml-cpu/ggml-cpu.c ggml-cpu/quants.c ggml-cpu/arch/x86/quants.c
GGML_CPU_CXX  := ggml-cpu/ggml-cpu.cpp ggml-cpu/repack.cpp ggml-cpu/iqp.cpp ggml-cpu/hbm.cpp ggml-cpu/traits.cpp \
                 ggml-cpu/amx/amx.cpp ggml-cpu/amx/mmq.cpp ggml-cpu/binary-ops.cpp ggml-cpu/unary-ops.cpp ggml-cpu/vec.cpp \
                 ggml-cpu/ops.cpp ggml-cpu/arch/x86/repack.cpp
mkobj = $(addprefix $(BUILD)/$(1)/,$(addsuffix .o,$(subst /,__,$(2))))
GB_OBJ := $(call mkobj,ggml-base,$(GGML_BASE_C) $(GGML_BASE_CXX))
GC_OBJ := $(call mkobj,ggml-cpu,$(GGML_CPU_C) $(GGML_CPU_CXX))

# AVX-VNNI intrinsics probe (CMake: check_cxx_source_compiles STRATA_HAVE_AVXVNNI_INTRINSICS), applied to q2_avx2 / iq_avx2.
AVXVNNI := $(shell $(CXX) -x c++ -mavx2 -mfma -mf16c -o /dev/null $(CURDIR)/avxvnni_probe.cpp >/dev/null 2>&1 && echo 1 || echo 0)

.PHONY: all check-pin ggml-src clean
all: $(BUILD)/kab $(BUILD)/build-info.txt

# ---- pinned ggml source --------------------------------------------------------------------------------------------------
$(GG)/include/ggml.h:
	@[ "$(GGML_DIR)" = "$(BUILD)/llama.cpp" ] || { echo "GGML_DIR=$(GGML_DIR) has no ggml/include/ggml.h"; exit 1; }
	mkdir -p "$(GGML_DIR)" && cd "$(GGML_DIR)" && git init -q . && (git remote add origin $(GGML_URL) 2>/dev/null || true) \
	  && git fetch --depth 1 origin $(GGML_PIN) && git checkout -q FETCH_HEAD
ggml-src: $(GG)/include/ggml.h
	@h=$$(git -c safe.directory='*' -C "$(GGML_DIR)" rev-parse HEAD 2>/dev/null || echo unknown); \
	  [ "$$h" = "$(GGML_PIN)" ] || { echo "ggml checkout $(GGML_DIR) is at $$h, the pin is $(GGML_PIN)"; exit 1; }; \
	  echo "ggml checkout verified at $$h"

$(BUILD)/dirs.stamp: | $(BUILD)
	mkdir -p $(BUILD)/strata $(BUILD)/ggml-base $(BUILD)/ggml-cpu $(BUILD)/ggml-gen $(BUILD)/tmp && touch $@
$(BUILD):
	mkdir -p $@

# ggml-version.h (CMake: configure_file ggml-version.h.in; GGML_VERSION from ggml/CMakeLists.txt, GGML_COMMIT = the pin)
$(BUILD)/ggml-gen/ggml-version.h: $(GG)/include/ggml.h $(BUILD)/dirs.stamp
	@v=$$(sed -n 's/^set(GGML_VERSION_\(MAJOR\|MINOR\|PATCH\) \([0-9]*\))/\2/p' $(GG)/CMakeLists.txt | head -3 | paste -sd.); \
	  printf '#pragma once\n\n#define GGML_VERSION "%s"\n#define GGML_COMMIT  "%s"\n' "$$v" "$(GGML_PIN)" > $@

# ---- ggml-base / ggml-cpu ------------------------------------------------------------------------------------------------
define ggml_rule
$$(call mkobj,$(1),$(2)): $(GG)/src/$(2) $$(BUILD)/ggml-gen/ggml-version.h | $$(BUILD)/dirs.stamp
	$$(if $$(filter %.c,$(2)),$$(CC) $$(GGML_C_FLAGS),$$(CXX) $$(GGML_CXX_FLAGS)) $$(if $$(filter ggml-cpu,$(1)),$$(GGML_CPU_INC) $$(GGML_CPU_ARCH),$$(GGML_BASE_INC)) -MMD -MP -w -c $$< -o $$@
endef
$(foreach s,$(GGML_BASE_C) $(GGML_BASE_CXX),$(eval $(call ggml_rule,ggml-base,$(s))))
$(foreach s,$(GGML_CPU_C) $(GGML_CPU_CXX),$(eval $(call ggml_rule,ggml-cpu,$(s))))

$(BUILD)/libggml-base.a: $(GB_OBJ)
	rm -f $@ && ar rcs $@ $^
$(BUILD)/libggml-cpu.a: $(GC_OBJ)
	rm -f $@ && ar rcs $@ $^

# ---- strata_kernels_cpu (the pin's translation units, compiled from the BRANCH worktree's engine/strata) ----------------
$(BUILD)/strata/%.o: $(KDIR)/%.cpp $(GG)/include/ggml.h | $(BUILD)/dirs.stamp
	$(CXX) $(STRATA_CXX_FLAGS) $(STRATA_INC) $(KSRC_OPTS_$*) $(if $(filter q2_avx2 iq_avx2,$*),-DSTRATA_AVXVNNI=$(AVXVNNI)) \
	  -MMD -MP -w -c $< -o $@
$(BUILD)/libstrata_kernels_cpu.a: $(KOBJ)
	rm -f $@ && ar rcs $@ $^

# ---- the driver ----------------------------------------------------------------------------------------------------------
# kab_time.cpp (STRA-317, the `time` sub-command) is #included by kab.cpp: one translation unit
$(BUILD)/kab.o: kab.cpp kab_time.cpp $(GG)/include/ggml.h | $(BUILD)/dirs.stamp
	$(CXX) $(STRATA_CXX_FLAGS) $(STRATA_INC) -MMD -MP -Wall -Wextra -c $< -o $@
$(BUILD)/kab: $(BUILD)/kab.o $(BUILD)/libstrata_kernels_cpu.a $(BUILD)/libggml-cpu.a $(BUILD)/libggml-base.a
	$(CXX) -O3 $< -o $@ -L$(BUILD) -lstrata_kernels_cpu -lggml-cpu -lggml-base -pthread -lm

# ---- the build record (read by kab at run time: key<TAB>value) ------------------------------------------------------------
$(BUILD)/build-info.txt: $(BUILD)/kab Makefile
	@{ printf 'compiler_id\tGNU\n'; \
	   printf 'compiler_version\t%s\n' "$$($(CXX) -dumpfullversion)"; \
	   printf 'compiler_banner\t%s\n' "$$($(CXX) --version | head -1)"; \
	   printf 'target_triple\t%s\n' "$$($(CXX) -dumpmachine)"; \
	   printf 'build_system\tmake (no cmake on the host; flags transcribed from engine/strata/CMakeLists.txt, see make check-pin)\n'; \
	   printf 'CMAKE_BUILD_TYPE\tRelease\n'; \
	   printf 'CMAKE_CXX_FLAGS_RELEASE\t-O3 -DNDEBUG\n'; \
	   printf 'strata_cxx_flags\t%s\n' '$(subst \",",$(STRATA_CXX_FLAGS))'; \
	   printf 'strata_per_file_flags\t%s\n' '$(foreach s,$(KSRCS),$(if $(KSRC_OPTS_$(s)),$(s).cpp: $(KSRC_OPTS_$(s));))'; \
	   printf 'strata_avxvnni_define\tSTRATA_AVXVNNI=%s (q2_avx2.cpp, iq_avx2.cpp)\n' '$(AVXVNNI)'; \
	   printf 'ggml_c_flags\t%s\n' '$(GGML_C_FLAGS)'; \
	   printf 'ggml_cxx_flags\t%s\n' '$(GGML_CXX_FLAGS)'; \
	   printf 'ggml_cpu_arch_flags\t%s\n' '$(GGML_CPU_ARCH)'; \
	   printf 'GGML_NATIVE\tON\n'; printf 'STRATA_PORTABLE\tOFF\n'; printf 'STRATA_ISA_FLOOR\t(empty)\n'; \
	   printf 'STRATA_ENABLE_CUDA\tOFF\n'; printf 'STRATA_NATIVE_EXPERTS\tON\n'; \
	   printf 'ggml_commit\t%s\n' "$$(git -c safe.directory='*' -C '$(GGML_DIR)' rev-parse HEAD 2>/dev/null || echo unknown)"; \
	   printf 'ggml_pin\t%s\n' '$(GGML_PIN)'; \
	   printf 'ggml_source\t%s\n' '$(GGML_URL)'; \
	   printf 'strata_version\t%s\n' '$(STRATA_VERSION)'; \
	   printf 'engine_strata_pin\t%s\n' "$$(grep -o 'Upstream commit SHA | `[0-9a-f]*`' $(REPO)/third_party/strata/UPSTREAM.md | head -1 | grep -o '[0-9a-f]\{40\}')"; \
	   c=$$(git -C '$(REPO)' rev-parse HEAD 2>/dev/null || cat '$(REPO)/.source-commit' 2>/dev/null || echo unknown); \
	   printf 'tools_commit\t%s\n' "$$c"; \
	   d=unknown; if git -C '$(REPO)' rev-parse HEAD >/dev/null 2>&1; then d=$$(git -C '$(REPO)' status --porcelain -- tools/kernel-ab | wc -l); fi; \
	   printf 'tools_dirty_paths\t%s\n' "$$d"; \
	   printf 'built_at_utc\t%s\n' "$$(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
	 } > $@
	@echo "---- build record ($@) ----"; cat $@

# ---- drift check: every transcribed per-file option list must still be present, verbatim, in CMakeLists.txt -------------
check-pin: ggml-src
	@set -e; cm=$(STRATA)/CMakeLists.txt; gm=$(GG)/CMakeLists.txt; gc=$(GG)/src/ggml-cpu/CMakeLists.txt; gs=$(GG)/src/CMakeLists.txt; fail=0; 	 chk() { if grep -qF -- "$$2" "$$1"; then echo "ok   $$2"; else echo "MISSING in $$1: $$2"; fail=1; fi; }; 	 chk $$cm "$(subst $(space),;,$(OPT_AVX512_EXPERT))"; chk $$cm "$(subst $(space),;,$(OPT_AVX2))"; chk $$cm "$(subst $(space),;,$(OPT_AVX512_IQ))"; 	 chk $$cm "$(subst $(space),;,$(OPT_TQ512))"; chk $$cm "$(subst $(space),;,$(OPT_AVX1_NOAVX2))"; chk $$cm '"-mavx")'; 	 chk $$cm 'set(CMAKE_CXX_STANDARD 20)'; chk $$cm 'set(CMAKE_CXX_EXTENSIONS OFF)'; chk $$cm 'set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)'; 	 chk $$cm 'set(GGML_NATIVE ON CACHE BOOL "" FORCE)'; chk $$cm 'GIT_TAG $(GGML_PIN)'; 	 chk $$cm 'src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp'; chk $$cm 'src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp'; 	 chk $$cm 'src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx2.cpp'; chk $$cm 'src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/q2_avx1.cpp src/kernels/cpu/iq_avx1.cpp'; 	 chk $$cm 'src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp'; chk $$cm 'src/kernels/cpu/tq_cpu.cpp src/kernels/cpu/tq_avx2.cpp src/kernels/cpu/tq_avx512.cpp'; 	 chk $$cm 'target_include_directories(strata_kernels_cpu PRIVATE third_party/ggml)'; 	 chk $$cm 'target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)'; 	 chk $$gm 'set(CMAKE_C_STANDARD 11)'; chk $$gm 'set(CMAKE_CXX_STANDARD 17)'; chk $$gm 'option(GGML_CPU_REPACK       "ggml: use runtime weight conversion of Q4_0 to Q4_X_X" ON)'; 	 chk $$gc 'list(APPEND ARCH_FLAGS -march=native)'; chk $$gc 'ggml-cpu/arch/x86/quants.c'; chk $$gc 'target_compile_definitions($${GGML_CPU_NAME} PRIVATE GGML_USE_CPU_REPACK)'; 	 chk $$gs 'add_compile_definitions(GGML_SCHED_MAX_COPIES=$${GGML_SCHED_MAX_COPIES})'; chk $$gs 'add_compile_definitions(_XOPEN_SOURCE=600)'; chk $$gs 'add_compile_definitions(_GNU_SOURCE)'; 	 [ $$fail = 0 ] && echo "check-pin: OK" || { echo "check-pin: FAILED"; exit 1; }
space := $(empty) $(empty)

clean:
	rm -rf $(BUILD)/strata $(BUILD)/ggml-base $(BUILD)/ggml-cpu $(BUILD)/ggml-gen $(BUILD)/*.a $(BUILD)/kab $(BUILD)/kab.* $(BUILD)/build-info.txt $(BUILD)/dirs.stamp

-include $(wildcard $(BUILD)/strata/*.d $(BUILD)/ggml-base/*.d $(BUILD)/ggml-cpu/*.d $(BUILD)/kab.d)
