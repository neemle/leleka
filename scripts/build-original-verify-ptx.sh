#!/usr/bin/env bash
# Produce the fixed CUDA Driver assets consumed by OriginalVerifyBank, direct prompt, and MTP paths.
#
# This is an offline compilation step for the Linux CPU Docker runner.  It does
# not load libcuda, expose a GPU, start a model, or run an inference request.
set -euo pipefail

[[ $# == 1 ]] || {
  echo "Usage: scripts/build-original-verify-ptx.sh PINNED_CUDA_TOOLKIT" >&2
  exit 2
}

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
toolkit="$(cd "$1" && pwd)"
lock="$root/deploy/cuda-toolkit.lock.json"

[[ -f "$toolkit/TOOLKIT-PROVENANCE.json" ]] || {
  echo "missing pinned toolkit provenance" >&2
  exit 2
}
"$toolkit/bin/nvcc" --version | grep -F 'V13.0.88' >/dev/null
python3 - "$toolkit/TOOLKIT-PROVENANCE.json" "$lock" <<'PY'
import json, sys
if json.load(open(sys.argv[1], encoding='utf-8'))['lock'] != json.load(open(sys.argv[2], encoding='utf-8')):
    raise SystemExit('toolkit provenance does not match deploy/cuda-toolkit.lock.json')
PY

stage="$(mktemp -d "$root/crates/cuda-driver/src/.original-verify-ptx.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

compile() {
  local source="$1" output="$2"
  "$toolkit/bin/nvcc" --ptx -std=c++17 -O3 -arch=sm_120 \
    --fmad=true --ftz=false -I"$root/engine/strata/include" -I"$root/engine/strata/third_party/ggml" -I"$root/crates/cuda-driver/src/third_party/llamacpp/ggml-cuda" -I"$root/crates/cuda-driver/src/third_party/llamacpp/ggml-include" -I"$root/crates/cuda-driver/src/third_party/llamacpp/ggml-src" "$source" -o "$output"
}

compile "$root/crates/cuda-driver/src/original_verify.cu" "$stage/original_verify.ptx"
compile "$root/crates/cuda-driver/src/original_verify_qsa.cu" "$stage/original_verify_qsa.ptx"
compile "$root/crates/cuda-driver/src/qsa_prompt_device_gate.cu" "$stage/qsa_prompt_device_gate.ptx"
compile "$root/crates/cuda-driver/src/ple_prompt_device.cu" "$stage/ple_prompt_device.ptx"
compile "$root/crates/cuda-driver/src/gr_prompt_device.cu" "$stage/gr_prompt_device.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_tail.cu" "$stage/mtp_original_tail.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_kv.cu" "$stage/mtp_original_kv.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_prefill.cu" "$stage/mtp_original_prefill.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_prefill_embedding.cu" "$stage/mtp_original_prefill_embedding.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_prefill_quant.cu" "$stage/mtp_original_prefill_quant.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_prefill_mmq.cu" "$stage/mtp_original_prefill_mmq.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_prefill_fixup.cu" "$stage/mtp_original_prefill_fixup.ptx"
# Full MTP forward: every asset is compiled from its matching direct CUDA source.
compile "$root/crates/cuda-driver/src/mtp_original_full_s2.cu" "$stage/mtp_original_full_s2.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_quant80.cu" "$stage/mtp_original_full_quant80.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_shared.cu" "$stage/mtp_original_full_shared.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_router.cu" "$stage/mtp_original_full_router.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_router_legacy.cu" "$stage/mtp_original_full_router_legacy.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_combine.cu" "$stage/mtp_original_full_combine.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_bf16.cu" "$stage/mtp_original_full_bf16.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_gr_norm.cu" "$stage/mtp_original_full_gr_norm.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_gr_post.cu" "$stage/mtp_original_full_gr_post.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_gr_write.cu" "$stage/mtp_original_full_gr_write.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_element.cu" "$stage/mtp_original_full_element.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_qsa_gate.cu" "$stage/mtp_original_full_qsa_gate.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_verify.cu" "$stage/mtp_original_full_verify.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_head_native.cu" "$stage/mtp_original_full_head_native.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_head_iq.cu" "$stage/mtp_original_full_head_iq.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_head_sampler.cu" "$stage/mtp_original_full_head_sampler.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_qnorm.cu" "$stage/mtp_original_full_qnorm.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_fused_gr.cu" "$stage/mtp_original_full_fused_gr.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_checks.cu" "$stage/mtp_original_full_checks.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_attention.cu" "$stage/mtp_original_full_attention.ptx"
compile "$root/crates/cuda-driver/src/mtp_original_full_coupled.cu" "$stage/mtp_original_full_coupled.ptx"

python3 - "$stage/original_verify.ptx" "$stage/original_verify_qsa.ptx" "$stage/qsa_prompt_device_gate.ptx" "$stage/ple_prompt_device.ptx" "$stage/gr_prompt_device.ptx" "$stage/mtp_original_tail.ptx" "$stage/mtp_original_kv.ptx" "$stage/mtp_original_prefill.ptx" "$stage/mtp_original_prefill_embedding.ptx" "$stage/mtp_original_prefill_quant.ptx" "$stage/mtp_original_prefill_mmq.ptx" "$stage/mtp_original_prefill_fixup.ptx" "$stage/mtp_original_full_s2.ptx" "$stage/mtp_original_full_quant80.ptx" "$stage/mtp_original_full_shared.ptx" "$stage/mtp_original_full_router.ptx" "$stage/mtp_original_full_router_legacy.ptx" "$stage/mtp_original_full_combine.ptx" "$stage/mtp_original_full_bf16.ptx" "$stage/mtp_original_full_gr_norm.ptx" "$stage/mtp_original_full_gr_post.ptx" "$stage/mtp_original_full_gr_write.ptx" "$stage/mtp_original_full_element.ptx" "$stage/mtp_original_full_qsa_gate.ptx" "$stage/mtp_original_full_verify.ptx" "$stage/mtp_original_full_head_native.ptx" "$stage/mtp_original_full_head_iq.ptx" "$stage/mtp_original_full_head_sampler.ptx" "$stage/mtp_original_full_qnorm.ptx" "$stage/mtp_original_full_fused_gr.ptx" "$stage/mtp_original_full_checks.ptx" "$stage/mtp_original_full_attention.ptx" "$stage/mtp_original_full_coupled.ptx" <<'PY'
import sys
from pathlib import Path

required = {
    'original_verify.ptx': (
        'verify_gdn_conv_l2_multi_kernel', 'verify_gdn_conv_commit_kernel',
        'verify_gdn_ab_multi_kernel', 'verify_gdn_step_norm_multi_kernel',
        'verify_embedding_gather_dev_kernel', 'verify_broadcast_streams_kernel',
        'verify_copy_indexed_kernel', 'verify_fetch_blobs_kernel',
        'verify_rebase_ptrs_kernel', 'verify_add_streams_broadcast_kernel',
        'verify_ident_hits_kernel', 'verify_gather_rows_16', 'verify_gather_rows_4',
        'verify_gather_rows_1', 'verify_map_ids_kernel', 'verify_row_top_prob_kernel',
        'verify_mtp_select_kernel', 'verify_dense_steps_kernel', 'verify_window_ids_kernel',
        'verify_wait_flag_ge_kernel', 'verify_resident_plan_kernel',
        'verify_wait_flag_ge_or_kernel', 'verify_copy_i32_unless_kernel',
        'verify_copy_or_zero_kernel', 'verify_gpu_stamp_kernel',
        'verify_copy_from_mapped_kernel', 'verify_copy_rows_from_mapped_kernel',
        'verify_doorbell_publish_kernel', 'verify_copy_i32_from_mapped_kernel',
        'verify_clear_status', 'verify_scan_logits',
    ),
    'original_verify_qsa.ptx': (
        'verify_qsa_append_analytic', 'verify_qsa_append_table',
    ),
    'qsa_prompt_device_gate.ptx': (
        'qsa_prompt_device_gate',
    ),
    'ple_prompt_device.ptx': (
        'ple_rms', 'ple_gate', 'ple_broadcast', 'ple_conv', 'ple_history', 'ple_finite',
    ),
    'gr_prompt_device.ptx': (
        'gr_norm_rs_kernel', 'gr_silu_kernel', 'gr_mix_r_kernel', 'gr_write_kernel', 'gr_scan',
        'gr_norm_scan', 'gr_silu_scan', 'gr_product_scan', 'gr_write_norm_rs_kernel',
    ),
    'mtp_original_tail.ptx': (
        'mtp_original_quantize', 'mtp_original_q80_1', 'mtp_original_q80_2', 'mtp_original_q80_3',
        'mtp_original_q80_4', 'mtp_original_q80_5', 'mtp_original_q80_6', 'mtp_original_q80_7',
        'mtp_original_q80_8', 'mtp_original_knorm', 'mtp_original_krope', 'mtp_original_finite', 'mtp_original_q8_guard',
    ),
    'mtp_original_kv.ptx': (
        'mtp_original_append', 'mtp_original_ring_table', 'mtp_original_window_ids', 'mtp_original_encoded_guard',
    ),
    'mtp_original_prefill.ptx': (
        'mtp_prefill_rms', 'mtp_prefill_gr_norm', 'mtp_prefill_gr_silu', 'mtp_prefill_gr_mix',
        'mtp_prefill_broadcast', 'mtp_prefill_embedding', 'mtp_prefill_rope', 'mtp_prefill_append',
        'mtp_prefill_finite', 'mtp_prefill_iota', 'mtp_prefill_encoded', 'mtp_prefill_zero',
        'mtp_prefill_gr_norm_scan', 'mtp_prefill_gr_silu_scan', 'mtp_prefill_bf16_scan',
        'mtp_prefill_gr_product_scan', 'mtp_prefill_q8_scan',
    ),
    'mtp_original_prefill_embedding.ptx': ('mtp_prefill_native_embedding',),
    'mtp_original_prefill_quant.ptx': ('mtp_prefill_q8',),
    'mtp_original_prefill_mmq.ptx': (
        '_Z9mul_mat_qIL9ggml_type8ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi80ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi96ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi112ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
        '_Z9mul_mat_qIL9ggml_type8ELi128ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_',
    ),
    'mtp_original_prefill_fixup.ptx': (
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi80ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi96ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi112ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
        '_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi128ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_',
    ),
    'mtp_original_full_coupled.ptx': (
        'sampler_split_part_kernel', 'coupled_stage_kernel', 'coupled_penalize_kernel', 'coupled_merge_kernel',
    ),
}

symbols = (Path.cwd() / 'crates/cuda-driver/src/mtp_dense_kv/original_int8/prefill/scalar/full_forward/symbols.rs').read_text(encoding='utf-8')
for asset, exports in __import__('re').findall(r'include_bytes!\(\"([^\"]+\.ptx)\"\).*?&\[(.*?)\]\)', symbols, __import__('re').S):
    required[asset] = tuple(__import__('re').findall(r'c\"([^\"]+)\"', exports))

for raw in map(Path, sys.argv[1:]):
    body = raw.read_bytes()
    if not (0 < len(body) <= 16 * 1024 * 1024) or b'\0' in body or not body.isascii():
        raise SystemExit(f'{raw.name}: invalid PTX encoding or size')
    text = body.decode('ascii')
    missing = [name for name in required[raw.name] if f'.entry {name}' not in text]
    if missing:
        raise SystemExit(f'{raw.name}: missing exports: {", ".join(missing)}')
    if 'UNSEALED' in text:
        raise SystemExit(f'{raw.name}: unsealed marker')
PY

for name in original_verify.ptx original_verify_qsa.ptx qsa_prompt_device_gate.ptx ple_prompt_device.ptx gr_prompt_device.ptx; do
  install -m 0644 "$stage/$name" "$root/crates/cuda-driver/src/.$name.new"
  mv -f "$root/crates/cuda-driver/src/.$name.new" "$root/crates/cuda-driver/src/$name"
  sha256sum "$root/crates/cuda-driver/src/$name"
done

# MTP FFI loads include_bytes! assets directly and requires precisely one
# terminal NUL. Validate generated ASCII raw PTX above, then append only that
# terminator during atomic installation.
for name in mtp_original_tail.ptx mtp_original_kv.ptx mtp_original_prefill.ptx mtp_original_prefill_embedding.ptx mtp_original_prefill_quant.ptx mtp_original_prefill_mmq.ptx mtp_original_prefill_fixup.ptx mtp_original_full_s2.ptx mtp_original_full_quant80.ptx mtp_original_full_shared.ptx mtp_original_full_router.ptx mtp_original_full_router_legacy.ptx mtp_original_full_combine.ptx mtp_original_full_bf16.ptx mtp_original_full_gr_norm.ptx mtp_original_full_gr_post.ptx mtp_original_full_gr_write.ptx mtp_original_full_element.ptx mtp_original_full_qsa_gate.ptx mtp_original_full_verify.ptx mtp_original_full_head_native.ptx mtp_original_full_head_iq.ptx mtp_original_full_head_sampler.ptx mtp_original_full_qnorm.ptx mtp_original_full_fused_gr.ptx mtp_original_full_checks.ptx mtp_original_full_attention.ptx mtp_original_full_coupled.ptx; do
  python3 -c 'import sys; from pathlib import Path; raw=Path(sys.argv[1]).read_bytes(); assert raw and raw.isascii() and b"\0" not in raw; Path(sys.argv[2]).write_bytes(raw+b"\0")' "$stage/$name" "$root/crates/cuda-driver/src/.$name.new"
  chmod 0644 "$root/crates/cuda-driver/src/.$name.new"
  mv -f "$root/crates/cuda-driver/src/.$name.new" "$root/crates/cuda-driver/src/$name"
  sha256sum "$root/crates/cuda-driver/src/$name"
done
