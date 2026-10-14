// Golden-fixture generator for the Rust conversation manager.
//
// The conversation block of generate.cpp (park_current, the resume choice at
// the head of a request, checkpoint_at, the periodic prompt checkpoint, the
// turn/root segment loop and the end-of-request live update) lives inside a
// 6,600-line CUDA translation unit and cannot be compiled on its own. Its
// statements are transliterated here VERBATIM in structure (same order, same
// conditions, same clock/LRU updates) against the real, unmodified
// ConversationCache, eviction_victim and memory admission, with a synthetic
// "device": snapshots carry fixed-size payloads and no CUDA is touched. The
// resulting per-request decisions and cache state are the oracle that the
// Rust ConversationManager must reproduce.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/program/conv_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace strata::core;
using ImgKey = ConversationImageKey;
using ConvCheckpoint = ConversationCheckpoint;

namespace {
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint64_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s >> 33; }
    uint64_t below(uint64_t n) { return n ? next() % n : 0; }
};

template<class T> std::string arr(const std::vector<T>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
    return out + "]";
}
// Token arrays are mostly consecutive runs: [start, length] pairs keep the fixture small.
std::string runs_json(const std::vector<int32_t>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size();) {
        size_t j = i + 1;
        while (j < v.size() && v[j] == v[j - 1] + 1) ++j;
        out += (i ? "," : "") + std::string("[") + std::to_string(v[i]) + "," + std::to_string(j - i) + "]";
        i = j;
    }
    return out + "]";
}
std::string imgs_json(const std::vector<ImgKey>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i)
        out += (i ? "," : "") + std::string("[") + std::to_string(v[i].start) + "," + std::to_string(v[i].hash) + "]";
    return out + "]";
}

struct ConversationView {   // the shape of conversation_snapshot.hpp's view, which needs CUDA headers
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
    bool cvec;
};

constexpr size_t kPayload = 100;       // synthetic running-state payload per checkpoint / live
constexpr int64_t kChunk = 256;        // batched prompt chunk (request_capacity with an admitted capacity of 256)
constexpr int64_t kWindow = 4;         // verify-window width (read_windows)
constexpr int64_t kShortRead = 64;     // windows_ok: at most this many tokens go through the verify windows

struct Options {
    int prompt_cache = 6;
    int64_t prompt_cache_every = 16384;
    int64_t prompt_cache_root = 2048;
    int turn_token = 7;
    size_t cache_bytes = 0;
    size_t cache_slots = 4;
    uint64_t min_free = 0;
    bool reread = false;
    bool incremental = true;
};

// ---- the generate.cpp state ------------------------------------------------------------------------------------
struct Serve {
    Options o;
    std::vector<int32_t> live;
    std::vector<ImgKey> live_imgs;
    bool live_ok = false;
    std::vector<ConvCheckpoint> checks;
    uint64_t check_clock = 0;
    bool cvec_cached = true;
    ConversationCache conversations;
    int64_t pp_next_check = 0;
    std::optional<uint64_t> available;     // injected telemetry
    bool validate_fails = false;           // injected: the next parked image is unusable
    int parked_events = 0;
    explicit Serve(const Options& opt) : o(opt), conversations(opt.prompt_cache > 0 ? opt.cache_bytes : 0, opt.cache_slots) {}

    // synthetic device ---------------------------------------------------------------------------------------
    static SavedConversation image_of(const ConversationView& v) {
        SavedConversation s;
        s.live.ids = std::vector<int32_t>(v.ids.begin(), v.ids.end());
        s.live.imgs = std::vector<ImgKey>(v.images.begin(), v.images.end());
        s.live.gdn = std::vector<uint8_t>(kPayload, 1);
        s.cvec = v.cvec;
        s.checkpoints = v.checkpoints;
        return s;
    }

    // ---- park_current (generate.cpp:4415) ---------------------------------------------------------------------
    void park_current(size_t held) {
        if (!conversations.enabled() || !live_ok || live.empty()) return;
        const ConversationView view{live, live_imgs, checks, cvec_cached};
        auto reuse = conversations.take_reuse();
        size_t estimate = image_of(view).bytes();
        const size_t fresh_estimate = estimate;
        if (!reuse.kv.empty()) { reuse = {}; estimate = fresh_estimate; }   // (the synthetic device never retains K/V)
        conversations.drop_superseded(live, live_imgs, checks, cvec_cached);
        if (!conversations.make_room(estimate, held)) return;
        const uint64_t floor = o.min_free;
        const size_t additional = estimate - reuse.bytes();
        if (!conversation_memory_admit(available, additional, floor)) return;
        SavedConversation image = image_of(view);
        if (!conversation_memory_admit(available, 0, floor)) return;
        const bool stored = conversations.put(std::move(image), held);
        if (stored) ++parked_events;
    }

    static std::vector<ImgKey> imgs_below(const std::vector<ImgKey>& all, int64_t L) {
        std::vector<ImgKey> v;
        for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
        return v;
    }

    // ---- checkpoint_at (generate.cpp:4495) --------------------------------------------------------------------
    bool checkpoint_at(int64_t L, const std::vector<int32_t>& cur, const std::vector<ImgKey>& req_imgs) {
        if (o.prompt_cache <= 0 || L < 1) return true;
        for (ConvCheckpoint& c : checks)
            if ((int64_t) c.ids.size() == L) { c.used = ++check_clock; return true; }
        ConvCheckpoint c;
        c.ids.assign(cur.begin(), cur.begin() + L);
        c.imgs = imgs_below(req_imgs, L);
        c.gdn = std::vector<uint8_t>(kPayload, 2);
        c.used = ++check_clock;
        checks.push_back(std::move(c));
        while ((int) checks.size() > o.prompt_cache) {
            std::vector<uint64_t> stamps;
            for (const ConvCheckpoint& k : checks) stamps.push_back(k.used);
            const size_t victim = strata::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache);
            checks.erase(checks.begin() + (std::ptrdiff_t) victim);
        }
        return true;
    }
};

struct Request {
    std::vector<int32_t> ids;
    std::vector<ImgKey> imgs;
    bool cvec = true;
    int gen = 1;
    int stop_after = -1;        // cancel before this prompt action (-1: never)
    int64_t available = -1;     // -1: unknown
    bool validate_fails = false;
};

struct Outcome {
    int64_t resume = 0;
    bool from_live = false;
    bool restored = false;
    int64_t restored_tokens = 0;
    bool restored_live = false;
    int64_t reread_to = -1;
    int64_t read_from = 0;
    std::vector<int32_t> consumed;
};

// The request path from `cur = ids` to `finish` (generate.cpp:5013-5640, conversation parts only).
Outcome run_request(Serve& S, const Request& r) {
    Outcome out;
    S.available = r.available < 0 ? std::nullopt : std::optional<uint64_t>((uint64_t) r.available);
    S.validate_fails = r.validate_fails;
    const std::vector<int32_t>& ids = r.ids;
    const std::vector<ImgKey>& req_imgs = r.imgs;
    const int64_t n = (int64_t) ids.size();
    auto starts_with = [&](const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) -> bool {
        const int64_t L = (int64_t) pre.size();
        if (L < 1 || L > n - 1) return false;
        for (int64_t i = 0; i < L; ++i)
            if ((int32_t) ids[(size_t) i] != pre[(size_t) i]) return false;
        return Serve::imgs_below(req_imgs, L) == pre_imgs;
    };
    const bool want_cvec = r.cvec;
    int64_t resume = 0;
    bool from_live = false;
    if (S.o.prompt_cache > 0 && want_cvec == S.cvec_cached) {
        if (S.live_ok && starts_with(S.live, S.live_imgs)) { resume = (int64_t) S.live.size(); from_live = true; }
        for (const ConvCheckpoint& c : S.checks)
            if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                resume = (int64_t) c.ids.size();
                from_live = false;
            }
    }
    const auto parked = S.conversations.best(ids, req_imgs, want_cvec);
    std::optional<SavedConversation> incoming;
    if (parked.tokens > resume) incoming.emplace(S.conversations.take(parked.index));
    if (incoming && S.validate_fails) incoming.reset();
    if ((!from_live || incoming)) S.park_current(incoming ? incoming->bytes() : 0);
    if (incoming) {
        S.live = std::move(incoming->live.ids);
        S.live_imgs = std::move(incoming->live.imgs);
        S.checks = std::move(incoming->checkpoints);
        S.cvec_cached = incoming->cvec;
        resume = parked.tokens;
        from_live = parked.live;
        if (S.o.incremental) S.conversations.retain(std::vector<ConversationKv>{}, int64_t(S.live.size()));
        incoming.reset();
        out.restored = true; out.restored_tokens = resume; out.restored_live = from_live;
    }
    if (want_cvec != S.cvec_cached) {
        S.live_ok = false;
        S.checks.clear();
        S.cvec_cached = want_cvec;
    }
    S.checks.erase(std::remove_if(S.checks.begin(), S.checks.end(), [&](const ConvCheckpoint& c) {
                       return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                   }), S.checks.end());
    S.live_ok = false;
    int64_t reread_to = -1;
    if (resume == 0) {
        S.checks.clear();
    } else if (!from_live) {
        ConvCheckpoint* c = nullptr;
        for (ConvCheckpoint& k : S.checks) if ((int64_t) k.ids.size() == resume) c = &k;
        if (c != nullptr) c->used = ++S.check_clock;
        if (S.o.reread && c != nullptr) reread_to = resume;
    }
    const int64_t read_from = reread_to > 0 ? 0 : resume;
    S.conversations.limit_reuse(read_from);
    S.pp_next_check = reread_to > 0 ? INT64_MAX : resume + S.o.prompt_cache_every;
    out.resume = resume; out.from_live = from_live; out.reread_to = reread_to; out.read_from = read_from;

    // ---- the prompt: segments up to the root / the last turn boundary / the last token ------------------------
    int64_t turn_at = -1;
    if (S.o.prompt_cache > 0 && S.o.turn_token >= 0)
        for (int64_t i = n - 1; i > resume; --i)
            if (ids[(size_t) i] == S.o.turn_token) { turn_at = i; break; }
    int64_t root_at = -1;
    if (S.o.prompt_cache > 0 && S.o.turn_token >= 0 && S.o.prompt_cache_root > 0 && read_from == 0)
        for (int64_t i = 1; i < turn_at; ++i)
            if (ids[(size_t) i] == S.o.turn_token) {
                if (i >= S.o.prompt_cache_root) root_at = i;
                break;
            }
    int64_t at = read_from;
    int actions = 0;
    bool cancelled = false;
    for (const int64_t to : {reread_to, root_at, turn_at, n - 1}) {
        if (to <= at) continue;
        const bool win = (to - at) <= kShortRead;
        const int64_t width = win ? kWindow : kChunk;
        while (at < to) {
            if (r.stop_after >= 0 && actions == r.stop_after) { cancelled = true; break; }
            const int64_t count = std::min(width, to - at);
            at += count;
            ++actions;
            if (!win) {   // sp.run's chunk callback
                if (S.o.prompt_cache_every > 0 && at >= S.pp_next_check) {
                    S.checkpoint_at(at, ids, req_imgs);
                    S.pp_next_check = at + S.o.prompt_cache_every;
                }
            }
        }
        if (cancelled) break;
        if (to == turn_at || to == root_at) S.checkpoint_at(to, ids, req_imgs);
    }
    // ---- the decode: consumed = ids[0..n-1) + the last prompt token + all generated tokens but the last -------
    if (!cancelled) {
        std::vector<int32_t> consumed(ids.begin(), ids.end());
        for (int i = 0; i + 1 < r.gen; ++i) consumed.push_back(200000 + (int32_t) ids.size() * 10 + i);
        out.consumed = consumed;
        S.live.swap(consumed);
        S.live_imgs = Serve::imgs_below(req_imgs, (int64_t) S.live.size());
        S.live_ok = S.o.prompt_cache > 0;
    }
    return out;
}

std::string state_json(const Serve& S) {
    std::string cps = "[";
    for (size_t i = 0; i < S.checks.size(); ++i)
        cps += (i ? "," : "") + std::string("[") + std::to_string(S.checks[i].ids.size()) + "," + std::to_string(S.checks[i].used) + "]";
    cps += "]";
    return "{\"live\":" + std::to_string(S.live.size()) + ",\"live_ok\":" + (S.live_ok ? "true" : "false") + ",\"cvec\":" + (S.cvec_cached ? "true" : "false") +
           ",\"checks\":" + cps + ",\"clock\":" + std::to_string(S.check_clock) + ",\"pp_next\":" + std::to_string(S.pp_next_check) +
           ",\"cache\":{\"size\":" + std::to_string(S.conversations.size()) + ",\"bytes\":" + std::to_string(S.conversations.bytes()) +
           ",\"evictions\":" + std::to_string(S.conversations.evictions()) + ",\"superseded\":" + std::to_string(S.conversations.superseded()) +
           ",\"retained\":" + std::to_string(S.conversations.retained_bytes()) + "},\"parks\":" + std::to_string(S.parked_events) + "}";
}
}  // namespace

std::string options_json(const Options& o) {
    return std::string("{\"prompt_cache\":") + std::to_string(o.prompt_cache) + ",\"every\":" + std::to_string(o.prompt_cache_every) +
           ",\"root\":" + std::to_string(o.prompt_cache_root) + ",\"turn\":" + std::to_string(o.turn_token) + ",\"cache_bytes\":" +
           std::to_string(o.cache_bytes) + ",\"slots\":" + std::to_string(o.cache_slots) + ",\"min_free\":" + std::to_string(o.min_free) +
           ",\"reread\":" + (o.reread ? "true" : "false") + ",\"incremental\":" + (o.incremental ? "true" : "false") + "}";
}

// Run one request and emit it together with everything the Rust port must reproduce.
Outcome emit_request(Serve& S, const Request& r, std::string& reqs, bool first) {
    const Outcome res = run_request(S, r);
    reqs += (first ? "" : ",") + std::string("{\"ids\":") + runs_json(r.ids) + ",\"imgs\":" + imgs_json(r.imgs) + ",\"cvec\":" + (r.cvec ? "true" : "false") +
            ",\"gen\":" + std::to_string(r.gen) + ",\"stop_after\":" + std::to_string(r.stop_after) + ",\"available\":" + std::to_string(r.available) +
            ",\"validate_fails\":" + (r.validate_fails ? "true" : "false") + ",\"expect\":{\"resume\":" + std::to_string(res.resume) +
            ",\"from_live\":" + (res.from_live ? "true" : "false") + ",\"restored\":" +
            (res.restored ? "[" + std::to_string(res.restored_tokens) + "," + (res.restored_live ? "true" : "false") + "]" : std::string("null")) +
            ",\"reread_to\":" + std::to_string(res.reread_to) + ",\"read_from\":" + std::to_string(res.read_from) +
            ",\"consumed\":" + std::to_string(res.consumed.size()) + ",\"state\":" + state_json(S) + "}}";
    return res;
}

// #342: MAIN conversation parked, then a sub-agent whose every turn re-renders the previous reply (so no turn
// continues the live session and each one parks a stale-tail copy of the one before).
std::string subagent_trace(const char* sep, size_t slots, size_t budget, int turns, bool with_main_return) {
    Options o;
    o.prompt_cache = 6; o.prompt_cache_every = 100000; o.prompt_cache_root = 8; o.cache_bytes = budget; o.cache_slots = slots;
    Serve S(o);
    std::string reqs = "[";
    bool first = true;
    auto emit = [&](std::vector<int32_t> ids, int gen) {
        Request r; r.ids = std::move(ids); r.gen = gen; r.available = 1000000;
        return emit_request(S, r, reqs, std::exchange(first, false));
    };
    auto block = [](int32_t base, int n) { std::vector<int32_t> v; for (int i = 0; i < n; ++i) v.push_back(base + i); return v; };
    auto cat = [](std::vector<int32_t> a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    std::vector<int32_t> main_ids = cat(cat(cat({7}, block(100, 30)), cat({7}, block(1000, 20))), cat({7}, block(2000, 20)));
    const auto main_run = emit(main_ids, 6);
    std::vector<int32_t> rendered = cat({7}, block(5000, 24));   // the sub-agent's system prompt, rendered history so far
    for (int t = 1; t <= turns; ++t) {
        const std::vector<int32_t> ids = cat(cat(cat(rendered, {7}), block(6000 + 100 * t, 6)), {8, 8});
        emit(ids, 5);
        rendered = cat(ids, block(7000 + 10 * t, 3));   // the reply, as the client re-renders it
    }
    if (with_main_return) {
        emit(cat(main_run.consumed, cat({7}, block(9000, 5))), 4);
    }
    reqs += "]";
    return std::string(sep) + "{\"options\":" + options_json(o) + ",\"requests\":" + reqs + "}";
}

int main() {
    std::string out = "{\"traces\":[";
    for (int t = 0; t < 28; ++t) {
        Rng rng(31000 + t);
        Options o;
        o.prompt_cache = 1 + (int) rng.below(7);
        o.prompt_cache_every = rng.below(3) == 0 ? 0 : (rng.below(2) ? 100 + (int64_t) rng.below(300) : 100000);
        const int64_t roots[] = {8, 40, 120, 2048, 0};
        o.prompt_cache_root = roots[rng.below(5)];
        o.cache_bytes = rng.below(6) == 0 ? 0 : (size_t) (6000 + rng.below(60000));
        o.cache_slots = 1 + rng.below(5);
        o.min_free = rng.below(3) == 0 ? 1000 + rng.below(5000) : 0;
        o.reread = rng.below(8) == 0;
        o.incremental = rng.below(4) != 0;
        Serve S(o);
        // conversation family
        std::vector<std::vector<int32_t>> histories;
        std::string reqs = "[";
        const int steps = 30;
        for (int step = 0; step < steps; ++step) {
            Request r;
            auto fresh_chat = [&](int sys_salt) {
                std::vector<int32_t> v = {7};
                const int sys = 10 + (int) rng.below(120);
                for (int i = 0; i < sys; ++i) v.push_back(100 + sys_salt * 1000 + i);
                const int turns = 1 + (int) rng.below(3);
                for (int tn = 0; tn < turns; ++tn) {
                    v.push_back(7);
                    const int len = 3 + (int) rng.below(90);
                    for (int i = 0; i < len; ++i) v.push_back((int32_t) (50000 + rng.below(3) * 10 + i + tn * 500));
                }
                return v;
            };
            const uint64_t pick = rng.below(7);
            if (histories.empty() || pick == 0) {
                r.ids = fresh_chat(rng.below(2) ? 0 : (int) (1 + rng.below(3)));
            } else {
                auto base = rng.below(5) < 3 ? histories.back() : histories[rng.below(histories.size())];
                const uint64_t how = rng.below(3);
                if (how == 0) {
                    base.push_back(7);
                    const int len = 2 + (int) rng.below(60);
                    for (int i = 0; i < len; ++i) base.push_back(70000 + i);
                    r.ids = base;
                } else if (how == 1) {
                    const size_t cut = 1 + rng.below(base.size() - 1);
                    base.resize(cut);
                    const int len = 2 + (int) rng.below(40);
                    for (int i = 0; i < len; ++i) base.push_back(80000 + i + (int32_t) rng.below(2));
                    r.ids = base;
                } else {
                    r.ids = base;
                }
            }
            if (rng.below(12) == 0) r.imgs.push_back({(int64_t) rng.below(r.ids.size()), rng.below(2)});
            r.cvec = rng.below(8) != 0;
            r.gen = 1 + (int) rng.below(10);
            r.stop_after = rng.below(8) == 0 ? (int) rng.below(4) : -1;
            r.available = rng.below(6) == 0 ? -1 : (int64_t) (rng.below(3) ? 1000000 : 3000);
            r.validate_fails = rng.below(10) == 0;
            const Outcome res = emit_request(S, r, reqs, step == 0);
            if (!res.consumed.empty()) histories.push_back(res.consumed);
        }
        reqs += "]";
        out += (t ? "," : "") + std::string("{\"options\":") + options_json(o) + ",\"requests\":" + reqs + "}";
    }
    // scripted #342 sub-agent traffic, with and without the MAIN conversation coming back
    out += subagent_trace(",", 4, 1 << 20, 9, true);
    out += subagent_trace(",", 3, 1 << 20, 7, true);
    out += subagent_trace(",", 2, 1 << 20, 6, true);
    out += subagent_trace(",", 4, 12000, 8, false);
    out += "]}\n";
    std::fputs(out.c_str(), stdout);
}
