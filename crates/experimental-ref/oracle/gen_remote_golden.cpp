// Golden fixtures for the second-GPU expert tier. The decision code of engine/strata/src/core/remote_experts.cpp
// (selection, slot sizing, claim bookkeeping, window guard + grouping, RemoteMeta packing, the result scatter) is
// included VERBATIM through the fragments extracted by gen_remote_golden.sh; the harness provides the members and
// recorder stand-ins for the cache and layout they touch.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels::cpu { constexpr int64_t MAXT = 8; }
namespace {
constexpr int64_t H = 2560;
constexpr int64_t CAP = 8 * 10;
#include "f_struct.inc"

struct Layout {
    bool native = false;
    uint64_t max_blob = 1382400;
    std::vector<uint64_t> blobs;
    uint64_t blob_bytes(int64_t layer) const { return blobs[(size_t) layer]; }
};
struct Cache {
    std::vector<std::pair<int32_t, int32_t>> sel;
    int32_t slot_of(int64_t layer, int64_t expert) const {
        for (size_t i = 0; i < sel.size(); ++i) if (sel[i].first == layer && sel[i].second == expert) return (int32_t) i;
        return -1;
    }
    uint64_t device_slot(int32_t slot) const { return 0x100000000ull + (uint64_t) slot * 0x200000ull; }
};
struct Primary {
    std::vector<uint8_t> has;  // layers * experts
    int64_t experts = 0;
    int32_t slot_of(int64_t layer, int64_t expert) const { return has[(size_t) (layer * experts + expert)] ? 3 : -1; }
};

struct Tier {
    int device = 1;
    int64_t n_expert_ = 0;
    int device_ = 1;
    Layout lay;
    Cache cache_;
    std::vector<uint8_t> owned_ = std::vector<uint8_t>(CAP, 0), layers_present_;
    std::vector<int32_t> group_of_ = std::vector<int32_t>(CAP, -1), group_id_;
    std::vector<unsigned long long> ptr_;
    std::vector<int32_t> start_, dst_, tok_, original_row_;
    uint64_t computed_ = 0;
    unsigned char h_meta_[sizeof(RemoteMeta)] = {};
    const float* h_out_ = nullptr;
    std::string err;
    void close() {}

    // open() up to the memory check; returns selected.empty() == false
    bool select(int slots, int64_t layers, int64_t experts, const std::vector<std::pair<int32_t, int32_t>>& ranked,
                const Primary& primary, std::vector<uint8_t>& claimed, std::vector<std::pair<int32_t, int32_t>>& selected_out,
                uint64_t& needed_out) {
        n_expert_ = experts;
#include "f_select.inc"
        uint64_t needed_total = 0;
        {
#include "f_needed.inc"
            needed_total = needed;
        }
        layers_present_.assign((size_t) layers, 0);
#include "f_mark.inc"
        selected_out = selected;
        cache_.sel = selected;
        needed_out = needed_total;
        return true;
    }

    bool begin(int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, const int32_t* primary_res) {
        const int64_t n = n_tok * k;
#include "f_begin.inc"
        return true;
    }
    void pack(int64_t) {
#include "f_meta.inc"
    }
    void finish(float* out) {
#include "f_finish.inc"
    }
};

uint64_t lcg_state = 4242;
uint32_t next32() { lcg_state = lcg_state * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (lcg_state >> 32); }
uint32_t below(uint32_t n) { return next32() % n; }

template <class T> void arr(const char* name, const std::vector<T>& v, bool comma = true) {
    std::printf("\"%s\":[", name);
    for (size_t i = 0; i < v.size(); ++i) std::printf("%s%lld", i ? "," : "", (long long) v[i]);
    std::printf("]%s", comma ? "," : "");
}
}  // namespace

int main() {
    std::printf("{\"open\":[");
    const int L = 6, E = 24;
    std::vector<Tier> tiers;
    std::vector<Primary> primaries;
    for (int c = 0; c < 40; ++c) {
        Tier t;
        Primary p;
        p.experts = E;
        p.has.assign((size_t) L * E, 0);
        for (auto& h : p.has) h = below(5) == 0;
        std::vector<uint8_t> claimed((size_t) L * E, 0);
        for (auto& v : claimed) v = below(6) == 0;
        std::vector<std::pair<int32_t, int32_t>> ranked;
        const int rn = 5 + (int) below(60);
        for (int i = 0; i < rn; ++i) ranked.push_back({(int32_t) below(L + 2) - 1, (int32_t) below(E + 3) - 1});
        if (c % 5 == 3) ranked.insert(ranked.begin() + 1, ranked[0]);
        t.lay.native = c % 2 == 1;
        for (int l = 0; l < L; ++l) t.lay.blobs.push_back(100000 + below(900000));
        const int slots = 1 + (int) below(30);
        const std::vector<uint8_t> claimed_in = claimed;
        std::vector<std::pair<int32_t, int32_t>> sel;
        uint64_t needed = 0;
        t.select(slots, L, E, ranked, p, claimed, sel, needed);
        std::printf("%s{\"slots\":%d,\"native\":%d,", c ? "," : "", slots, t.lay.native ? 1 : 0);
        arr("blobs", t.lay.blobs);
        std::printf("\"max_blob\":%llu,", (unsigned long long) t.lay.max_blob);
        arr("primary", p.has);
        arr("claimed_in", claimed_in);
        std::printf("\"ranked\":[");
        for (size_t i = 0; i < ranked.size(); ++i) std::printf("%s[%d,%d]", i ? "," : "", ranked[i].first, ranked[i].second);
        std::printf("],\"selected\":[");
        for (size_t i = 0; i < sel.size(); ++i) std::printf("%s[%d,%d]", i ? "," : "", sel[i].first, sel[i].second);
        std::printf("],\"needed\":%llu,", (unsigned long long) needed);
        arr("layers_present", t.layers_present_);
        arr("claimed_out", claimed, false);
        std::printf("}");
        tiers.push_back(t);
        primaries.push_back(p);
    }
    std::printf("],\"begin\":[");
    int emitted = 0;
    for (int c = 0; c < 200; ++c) {
        Tier& t = tiers[(size_t) (c % tiers.size())];
        if (t.cache_.sel.empty()) continue;
        const Primary& p = primaries[(size_t) (c % tiers.size())];
        const int64_t n_tok = c % 23 == 0 ? 9 : 1 + below(8);
        int64_t k = c % 31 == 0 ? 9 : 10;
        int64_t layer = c % 29 == 0 ? L : (int64_t) below(L);
        // bias ids toward held experts so groups form
        std::vector<int32_t> ids((size_t) (n_tok * k) + 1);
        for (auto& id : ids) {
            const uint32_t r = below(10);
            if (r < 6) id = t.cache_.sel[below((uint32_t) t.cache_.sel.size())].second;
            else if (r == 9) id = (int32_t) below(4) - 2 + (r == 9 ? E : 0);
            else id = (int32_t) below(E);
        }
        const bool use_kind = c % 3 == 1, use_primary = c % 4 == 2;
        std::vector<int32_t> kind(ids.size()), pres((size_t) L * E);
        for (auto& v : kind) v = below(4) == 0 ? 2 : -1;
        for (size_t i = 0; i < pres.size(); ++i) pres[i] = p.has[i] ? 1 : -1;
        t.start_.clear(); t.dst_.clear(); t.tok_.clear(); t.original_row_.clear(); t.group_id_.clear(); t.ptr_.clear();
        t.computed_ = 0;
        t.owned_.assign(CAP, 0);
        const bool ok = t.begin(layer, ids.data(), n_tok, k, use_kind ? kind.data() : nullptr, use_primary ? pres.data() : nullptr);
        std::printf("%s{\"layer\":%lld,\"n_tok\":%lld,\"k\":%lld,\"tier\":%d,", emitted++ ? "," : "", (long long) layer, (long long) n_tok, (long long) k, (int) (c % tiers.size()));
        arr("ids", std::vector<int32_t>(ids.begin(), ids.begin() + (size_t) (n_tok * k)));
        std::printf("\"use_kind\":%d,\"use_primary\":%d,", use_kind, use_primary);
        arr("kind", std::vector<int32_t>(kind.begin(), kind.begin() + (size_t) (n_tok * k)));
        std::printf("\"ok\":%d,", ok ? 1 : 0);
        if (ok) {
            arr("owned", t.owned_);
            arr("group_id", t.group_id_);
            arr("ptr", t.ptr_);
            arr("start", t.start_);
            arr("dst", t.dst_);
            arr("tok", t.tok_);
            arr("original_row", t.original_row_);
            std::printf("\"computed\":%llu,", (unsigned long long) t.computed_);
            if (!t.group_id_.empty()) {
                std::memset(t.h_meta_, 0, sizeof t.h_meta_);
                t.pack(n_tok);
                std::printf("\"meta\":[");
                for (size_t i = 0; i < sizeof t.h_meta_; ++i) std::printf("%s%u", i ? "," : "", t.h_meta_[i]);
                std::printf("],");
                // finish: rows of 4 floats stand in for H (the verbatim loop uses H; use the real width on a sparse check)
                std::vector<float> compact(t.dst_.size() * H);
                for (size_t i = 0; i < compact.size(); ++i) compact[i] = (float) (i / H) + 1.0f + (float) (i % H) * 0.0001f;
                std::vector<float> out((size_t) (n_tok * k) * H, -1.0f);
                // run the verbatim scatter with the real width
                t.h_out_ = compact.data();
                t.finish(out.data());
                std::printf("\"scatter_rows\":[");
                for (size_t r = 0; r < (size_t) (n_tok * k); ++r) {
                    // row signature: first, middle, last element
                    std::printf("%s[%.7g,%.7g,%.7g]", r ? "," : "", out[r * H], out[r * H + H / 2], out[r * H + H - 1]);
                }
                std::printf("],");
            }
        }
        std::printf("\"end\":0}");
    }
    std::printf("]}\n");
}
