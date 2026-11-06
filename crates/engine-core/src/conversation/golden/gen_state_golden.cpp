// Golden-fixture generator for the Rust conversation snapshot port.
//
// Links the ORIGINAL conversation_state.cpp / conversation_snapshot.cpp
// unchanged, with CUDA replaced by plain host memory (a stub cuda_runtime.h
// and memcpy-backed cudaMemcpy), and records sizes, layouts and content
// hashes of whole-session snapshots. The pools hold synthetic bytes only.
#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

// ---- host stand-ins for the device runtime ---------------------------------------------------------------------
extern "C" cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
extern "C" cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
extern "C" cudaError_t cudaGetLastError() { return cudaSuccess; }
namespace strata::kernels {
void kv_stream_reset(const KvStreamMap&, void*) {}
void kv_ring_restore(const QsaAttnPools&, const KvHostPools&, int, int64_t, int64_t, int64_t, const QsaShapes&, void*) {}
}  // namespace strata::kernels
namespace strata::core {
strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState&) { return {}; }
}  // namespace strata::core

namespace {
std::string hash_hex(const std::vector<uint8_t>& v) {
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : v) { h ^= b; h *= 1099511628211ull; }
    char out[17];
    std::snprintf(out, sizeof out, "%016llx", (unsigned long long) h);
    return out;
}
std::string hash_buf(const ConversationBuffer& b) {
    std::vector<uint8_t> v(b.size());
    if (!v.empty()) b.read(v.data(), 0, v.size());
    return hash_hex(v);
}
std::string q(const std::string& s) { return "\"" + s + "\""; }

struct Storage {
    std::deque<std::vector<uint8_t>> blocks;
    template<class T> void alloc(T*& p, size_t n) {
        if (!n) return;
        blocks.emplace_back(n, 0);
        p = reinterpret_cast<T*>(blocks.back().data());
    }
};

struct Fixture {
    ModelGeometry g;
    QsaState state;
    Storage store;
    std::array<void*, 5> sources{};
    std::array<size_t, 5> sizes{};
    Fixture(int fmt, int mode) {
        auto& st = state;
        st.kv_mode = mode; st.without_key = fmt == kKvValueInt8; st.kv_int8 = fmt == kKvInt8 || st.without_key;
        st.kv_q4 = fmt == kKvQ4; st.kv_hybrid = fmt == 3;
        st.n_pages = 24; st.n_slots = mode ? 4 : st.n_pages;
        st.max_cells = st.n_pages * 4; st.idx_pooled_rows = mode == 2 ? 2 : st.max_cells / 4 + 2;
        const size_t per = fmt == kKvQ4 ? kv_q4_bytes_per_head((int) g.head_dim) : g.head_dim * ((st.kv_int8 || st.kv_hybrid) ? 1 : 2);
        const size_t rows = st.max_cells * g.n_head_kv, slot_rows = st.n_slots * 4 * g.n_head_kv;
        sizes = {rows * per, rows * per, (fmt == kKvInt8 || fmt == kKvValueInt8) ? rows * (g.head_dim / 64) * 2 : 0,
                 (fmt == kKvInt8 || fmt == kKvValueInt8) ? rows * (g.head_dim / 64) * 2 : 0, (size_t) st.idx_pooled_rows * g.idx_key_dim * 4};
        if (st.without_key) { sizes[0] = 0; sizes[2] = 0; }
        if (fmt == 3) {
            sizes = {rows * per, rows * kv_q4_bytes_per_head((int) g.head_dim), rows * (g.head_dim / 64) * 2, 0,
                     (size_t) st.idx_pooled_rows * g.idx_key_dim * 4};
            store.alloc(st.k_q, sizes[0]); store.alloc(st.v_q4, sizes[1]); store.alloc(st.k_scale, sizes[2]);
            sources[0] = st.k_q; sources[1] = st.v_q4; sources[2] = st.k_scale;
        } else if (fmt == kKvQ4) {
            store.alloc(st.k_q4, slot_rows * per); store.alloc(st.v_q4, slot_rows * per);
            if (mode) { store.alloc(st.host.k_q4, sizes[0]); store.alloc(st.host.v_q4, sizes[1]); }
            sources[0] = mode ? st.host.k_q4 : st.k_q4; sources[1] = mode ? st.host.v_q4 : st.v_q4;
        } else if (st.kv_int8) {
            if (!st.without_key) store.alloc(st.k_q, slot_rows * per);
            store.alloc(st.v_q, slot_rows * per);
            if (!st.without_key) store.alloc(st.k_scale, slot_rows * (g.head_dim / 64) * 2);
            store.alloc(st.v_scale, slot_rows * (g.head_dim / 64) * 2);
            if (mode) {
                store.alloc(st.host.k_q, sizes[0]); store.alloc(st.host.v_q, sizes[1]);
                store.alloc(st.host.k_scale, sizes[2]); store.alloc(st.host.v_scale, sizes[3]);
            }
            sources[0] = mode ? st.host.k_q : st.k_q; sources[1] = mode ? st.host.v_q : st.v_q;
            sources[2] = mode ? st.host.k_scale : st.k_scale; sources[3] = mode ? st.host.v_scale : st.v_scale;
        } else {
            store.alloc(st.k_pool, slot_rows * per); store.alloc(st.v_pool, slot_rows * per);
            if (mode) { store.alloc(st.host.k_pool, sizes[0]); store.alloc(st.host.v_pool, sizes[1]); }
            sources[0] = mode ? st.host.k_pool : st.k_pool; sources[1] = mode ? st.host.v_pool : st.v_pool;
        }
        store.alloc(st.idx_pooled, sizes[4]); sources[4] = st.idx_pooled;
        store.alloc(st.page_table, st.n_pages * 4);
        if (mode == 1) {
            auto& m = st.map;
            m.page_table = st.page_table; m.n_blocks = st.n_pages; m.n_slots = st.n_slots;
            store.alloc(m.slot_block, st.n_slots * 4); store.alloc(m.slot_stamp, st.n_slots * 4); store.alloc(m.slot_ref, st.n_slots * 4);
            store.alloc(m.miss_block, st.n_slots * 4); store.alloc(m.miss_slot, st.n_slots * 4); store.alloc(m.ctl, kKvCtlInts * 4);
        } else if (mode == 2) {
            // the ring table is device-initialized in the real tool; only its presence matters here
        }
    }
    void fill(uint8_t salt) {
        for (size_t i = 0; i < sources.size(); ++i)
            for (size_t j = 0; j < sizes[i]; ++j)
                static_cast<uint8_t*>(sources[i])[j] = (uint8_t) (salt + i * 31 + j * 7 + j / 257);
    }
};

std::string kv_json(const ConversationKv& k) {
    return "{\"format\":" + std::to_string(k.format) + ",\"cells\":" + std::to_string(k.cells) + ",\"heads\":" + std::to_string(k.heads) +
           ",\"head_dim\":" + std::to_string(k.head_dim) + ",\"page_size\":" + std::to_string(k.page_size) +
           ",\"pooled_rows\":" + std::to_string(k.pooled_rows) + ",\"idx_dim\":" + std::to_string(k.idx_dim) +
           ",\"bytes\":" + std::to_string(k.bytes()) + ",\"sizes\":[" + std::to_string(k.k.size()) + "," + std::to_string(k.v.size()) + "," +
           std::to_string(k.k_scale.size()) + "," + std::to_string(k.v_scale.size()) + "," + std::to_string(k.pooled.size()) +
           "],\"hash\":[" + q(hash_buf(k.k)) + "," + q(hash_buf(k.v)) + "," + q(hash_buf(k.k_scale)) + "," + q(hash_buf(k.v_scale)) + "," +
           q(hash_buf(k.pooled)) + "]}";
}

void state_cases(std::string& out) {
    out += "\"state_cases\":[";
    bool first = true;
    auto emit = [&](const ModelGeometry& g, int64_t gdn_alloc, int64_t qsa_ord0, int64_t qsa_alloc, const char* what) {
        ConversationStateSizes z;
        std::string err;
        const bool ok_whole = conversation_state_sizes(g, z, err);
        SessionState ss;
        ss.gdn_alloc = gdn_alloc; ss.qsa_ord0 = qsa_ord0; ss.qsa_alloc = qsa_alloc;
        ConversationStateSizes zs;
        const bool ok_session = conversation_session_sizes(g, ss, zs, err);
        const auto k = std::array<int64_t, 18>{g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads, g.ssm_d_conv,
                                               g.ssm_conv_channels, g.ssm_value_dim, g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
                                               g.hc, g.hc_lr, g.n_expert, g.n_ff};
        std::string key = "[";
        for (size_t i = 0; i < k.size(); ++i) key += (i ? "," : "") + std::to_string(k[i]);
        key += "]";
        out += (first ? "" : ",") + std::string("{\"what\":") + q(what) + ",\"geometry\":" + key + ",\"gdn_alloc\":" + std::to_string(gdn_alloc) +
               ",\"qsa_ord0\":" + std::to_string(qsa_ord0) + ",\"qsa_alloc\":" + std::to_string(qsa_alloc) + ",\"whole_ok\":" + (ok_whole ? "true" : "false") +
               ",\"whole\":[" + std::to_string(ok_whole ? z.gdn : 0) + "," + std::to_string(ok_whole ? z.ple : 0) + "," + std::to_string(ok_whole ? z.tail : 0) + "," +
               std::to_string(ok_whole ? z.dead : 0) + "," + std::to_string(ok_whole ? z.block_pos : 0) + "],\"session_ok\":" + (ok_session ? "true" : "false") +
               ",\"session\":[" + std::to_string(ok_session ? zs.gdn : 0) + "," + std::to_string(ok_session ? zs.ple : 0) + "," + std::to_string(ok_session ? zs.tail : 0) +
               "," + std::to_string(ok_session ? zs.dead : 0) + "," + std::to_string(ok_session ? zs.block_pos : 0) + "]}";
        first = false;
    };
    ModelGeometry original;
    emit(original, original.n_gdn_layers(), 0, original.n_qsa_layers(), "original whole model");
    emit(original, 3, 1, 1, "single stage carve");
    emit(original, 37, 0, 12, "gdn_alloc past rows");
    emit(original, 36, 0, 13, "qsa_alloc past ordinals");
    emit(original, 0, 12, 0, "empty tail carve");
    emit(original, -1, 0, 0, "negative gdn_alloc");
    emit(original, 36, 13, 0, "ord0 past last");
    ModelGeometry small = original;
    small.n_layers = 8; small.ssm_state_size = 2; small.ssm_v_heads = 2; small.ssm_conv_channels = 8; small.n_head_kv = 1; small.head_dim = 64; small.idx_key_dim = 8;
    emit(small, 6, 0, 2, "small whole");
    emit(small, 3, 1, 1, "small carve");
    small.n_layers = 3;
    emit(small, 3, 0, 0, "zero QSA layers");
    ModelGeometry bad = original; bad.qsa_interval = 0; emit(bad, 0, 0, 0, "zero interval");
    bad = original; bad.ssm_state_size = INT64_MAX; emit(bad, 36, 0, 12, "overflow state");
    bad = original; bad.n_expert = 0; emit(bad, 36, 0, 12, "zero experts");
    bad = original; bad.n_layers = 0; emit(bad, 0, 0, 0, "zero layers");
    bad = original; bad.idx_key_dim = -1; emit(bad, 36, 0, 12, "negative idx");
    bad = original; bad.n_layers = 50; emit(bad, 38, 0, 12, "50 layers");
    bad = original; bad.ssm_d_conv = 1; emit(bad, 36, 0, 12, "conv width 1");
    out += "]";
}

void kv_cases(std::string& out) {
    out += "\"kv_cases\":[";
    bool first = true;
    for (int fmt : std::array<int, 5>{kKvF16, kKvInt8, kKvQ4, 3, kKvValueInt8}) for (int mode : {0, 1, 2}) for (int rot : {0, 1}) {
        if (fmt == 3 && mode != 0) continue;
        Fixture f(fmt, mode);
        f.state.kv_rot = rot != 0;
        f.fill(13);
        for (int64_t upto : {0, 1, 3, 4, 5, 63, 64, 65, 96, 97, -1}) {
            const bool index = mode != 2;
            ConversationKv a;
            std::string err;
            const size_t bytes = conversation_kv_bytes(f.state, f.g, upto, index);
            const bool ok = conversation_kv_save(a, f.state, f.g, upto, index, err);
            out += (first ? "" : ",") + std::string("{\"fmt\":") + std::to_string(fmt) + ",\"mode\":" + std::to_string(mode) + ",\"rot\":" + std::to_string(rot) +
                   ",\"upto\":" + std::to_string(upto) + ",\"bytes\":" + std::to_string(bytes) + ",\"ok\":" + (ok ? "true" : "false") +
                   ",\"image\":" + (ok ? kv_json(a) : "null") + "}";
            first = false;
        }
    }
    out += "]";
}

// Mirrors conversation_snapshot_test.cpp full_session(): A captured, state overwritten, A restored, re-captured.
void session_cases(std::string& out) {
    out += "\"session_cases\":[";
    bool first = true;
    for (int fmt : std::array<int, 5>{kKvF16, kKvInt8, kKvQ4, kKvValueInt8, 3}) for (int mode : {0, 1}) for (int experts : {256, 512}) {
        if (fmt == 3 && mode != 0) continue;
        Fixture main(fmt, mode), draft((fmt == 3 || fmt == kKvValueInt8) ? kKvInt8 : fmt, 2);
        auto& g = main.g;
        g.n_layers = 4; g.n_expert = experts; g.ssm_state_size = 2; g.ssm_v_heads = 2; g.ssm_conv_channels = 8;
        SessionState ss;
        ss.max_cells = 96; ss.qsa_states = &main.state;
        ss.layer_hi = g.n_layers; ss.gdn_alloc = g.n_gdn_layers(); ss.qsa_alloc = g.n_qsa_layers();
        std::string err;
        ConversationStateSizes sizes;
        conversation_state_sizes(g, sizes, err);
        main.store.alloc(ss.gdn_state, sizes.gdn); main.store.alloc(ss.ple_hist, sizes.ple);
        main.store.alloc(main.state.idx_tail, sizes.tail); main.store.alloc(main.state.idx_dead, sizes.dead);
        main.store.alloc(main.state.idx_block_pos, sizes.block_pos);
        std::vector<int32_t> ids(65);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) i + 1;
        std::vector<ConversationImageKey> images;
        std::vector<ConversationCheckpoint> checkpoints;
        auto fill = [&](uint8_t salt) {
            main.fill(salt); draft.fill(salt);
            for (const auto& [p, n] : std::vector<std::pair<void*, size_t>>{{ss.gdn_state, sizes.gdn}, {ss.ple_hist, sizes.ple},
                     {main.state.idx_tail, sizes.tail}, {main.state.idx_dead, sizes.dead}, {main.state.idx_block_pos, sizes.block_pos}})
                std::memset(p, salt, n);
            std::memcpy(main.state.idx_pooled + (ids.size() / 4) * g.idx_key_dim, main.state.idx_dead, sizes.dead);
        };
        fill(13);
        ConversationCheckpoint checkpoint;
        checkpoint.ids.assign(ids.begin(), ids.begin() + 3);
        conversation_checkpoint_save(checkpoint, ss, g, err);
        checkpoint.used = 17;
        checkpoints.push_back(std::move(checkpoint));
        const ConversationView view{ids, images, checkpoints, true};
        size_t estimate = 0;
        conversation_snapshot_bytes(view, ss, g, draft.state, estimate, err);
        SavedConversation a, b, restored;
        conversation_snapshot_save(a, view, ss, g, draft.state, err);
        fill(177);
        conversation_snapshot_save(b, view, ss, g, draft.state, err);
        const bool restored_ok = conversation_snapshot_restore(a, ss, g, draft.state, err) == ConversationRestore::restored;
        conversation_snapshot_save(restored, view, ss, g, draft.state, err);
        auto cp_json = [](const ConversationCheckpoint& c) {
            return "{\"ids\":" + std::to_string(c.ids.size()) + ",\"used\":" + std::to_string(c.used) + ",\"bytes\":" + std::to_string(c.bytes()) +
                   ",\"hash\":[" + q(hash_hex(c.gdn)) + "," + q(hash_hex(c.ple)) + "," + q(hash_hex(c.tails)) + "," + q(hash_hex(c.dead)) + "," +
                   q(hash_hex(c.block_pos)) + "]}";
        };
        auto image_json = [&](const SavedConversation& s) {
            std::string kv = "[";
            for (size_t i = 0; i < s.kv.size(); ++i) kv += (i ? "," : "") + kv_json(s.kv[i]);
            kv += "]";
            return "{\"bytes\":" + std::to_string(s.bytes()) + ",\"live\":" + cp_json(s.live) + ",\"checkpoint\":" + cp_json(s.checkpoints[0]) + ",\"kv\":" + kv + "}";
        };
        out += (first ? "" : ",") + std::string("{\"fmt\":") + std::to_string(fmt) + ",\"mode\":" + std::to_string(mode) + ",\"experts\":" + std::to_string(experts) +
               ",\"estimate\":" + std::to_string(estimate) + ",\"a\":" + image_json(a) + ",\"b\":" + image_json(b) + ",\"restored_ok\":" + (restored_ok ? "true" : "false") +
               ",\"restored\":" + image_json(restored) + ",\"ple_prev\":[" + std::to_string(ss.ple_prev[0]) + "," + std::to_string(ss.ple_prev[1]) + "]}";
        first = false;
    }
    out += "]";
}
}  // namespace

int main() {
    std::string out = "{";
    state_cases(out);
    out += ",";
    kv_cases(out);
    out += ",";
    session_cases(out);
    out += "}\n";
    std::fputs(out.c_str(), stdout);
}
