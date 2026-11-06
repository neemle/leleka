// Golden-fixture generator for the Rust conversation cache port.
//
// Compiles the ORIGINAL host-side headers (conversation_buffer.hpp,
// conversation_cache.hpp, conversation_memory.cpp, program/conv_cache.hpp)
// unchanged and records deterministic operation traces together with every
// observable result. The Rust tests replay the same traces and compare.
//
//   ./gen.sh            # rebuilds cache_golden.json (no CUDA needed)
//
// No model data, prompts or captures are involved: token ids are synthetic.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/program/conv_cache.hpp"

#include <cstdio>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint64_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return s >> 33;
    }
    uint64_t below(uint64_t n) { return n ? next() % n : 0; }
};

template<class T> std::string arr(const std::vector<T>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
    return out + "]";
}

std::string imgs_json(const std::vector<ConversationImageKey>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i)
        out += (i ? "," : "") + std::string("[") + std::to_string(v[i].start) + "," + std::to_string(v[i].hash) + "]";
    return out + "]";
}

// ---- buffer traces -------------------------------------------------------------------------------------------
void buffer_cases(std::string& out) {
    out += "\"buffer_cases\":[";
    const size_t seg = ConversationBuffer::segment_bytes;
    for (int c = 0; c < 14; ++c) {
        Rng rng(1000 + c);
        ConversationBuffer buf;
        std::string ops = "[", states = "[";
        const int steps = 12 + (int) rng.below(10);
        for (int i = 0; i < steps; ++i) {
            size_t n;
            switch (rng.below(6)) {
                case 0: n = rng.below(200); break;
                case 1: n = buf.size() + rng.below(70000); break;
                case 2: n = buf.size() + 1 + rng.below(40); break;
                case 3: n = seg + rng.below(5000); break;
                case 4: n = rng.below(buf.size() + 1); break;
                default: n = seg * 2 + rng.below(100000); break;
            }
            if (n > 3 * seg + 100000) n = 3 * seg + 100000;
            const uint8_t value = (uint8_t) (rng.below(250) + 1);
            std::vector<size_t> probes = {buf.size(), n, n + 17, buf.size() + 99, seg + 1, 3 * seg, SIZE_MAX};
            std::string peaks = "[";
            for (size_t p = 0; p < probes.size(); ++p)
                peaks += (p ? "," : "") + std::string("[") + std::to_string(probes[p]) + "," + std::to_string(buf.allocation_peak(probes[p])) + "]";
            peaks += "]";
            const size_t peak = buf.allocation_peak(n);
            buf.resize(n, value);
            ops += (i ? "," : "") + std::string("[") + std::to_string(n) + "," + std::to_string(value) + "]";
            // sparse content probes: first, last and boundary bytes
            std::vector<size_t> at;
            for (size_t b : {size_t(0), seg - 1, seg, seg + 1}) if (b < buf.size()) at.push_back(b);
            if (buf.size()) at.push_back(buf.size() - 1);
            std::string bytes_at = "[";
            for (size_t k = 0; k < at.size(); ++k) {
                uint8_t byte = 0;
                buf.read(&byte, at[k], 1);
                bytes_at += (k ? "," : "") + std::string("[") + std::to_string(at[k]) + "," + std::to_string(byte) + "]";
            }
            bytes_at += "]";
            size_t segments = 0;
            buf.visit(0, buf.size(), [&](const uint8_t*, size_t, size_t) { ++segments; return true; });
            states += (i ? "," : "") + std::string("{\"size\":") + std::to_string(buf.size()) + ",\"bytes\":" + std::to_string(buf.bytes()) +
                      ",\"peak\":" + std::to_string(peak) + ",\"peaks_before\":" + peaks + ",\"segments\":" + std::to_string(segments) +
                      ",\"bytes_at\":" + bytes_at + "}";
        }
        out += (c ? "," : "") + std::string("{\"ops\":") + ops + "],\"states\":" + states + "]}";
    }
    out += "]";
}

// ---- eviction ------------------------------------------------------------------------------------------------
void eviction_cases(std::string& out) {
    out += "\"eviction\":[";
    Rng rng(77);
    bool first = true;
    for (int c = 0; c < 300; ++c) {
        std::vector<uint64_t> stamps(rng.below(9));
        for (auto& s : stamps) s = rng.below(12);
        const int64_t cap = (int64_t) rng.below(9) - 1;
        if (stamps.empty()) {
            // C++ reads stamps[0..n): n == 0 returns 0 before touching memory
        }
        const size_t v = strata::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), cap);
        out += (first ? "" : ",") + std::string("{\"stamps\":") + arr(stamps) + ",\"cap\":" + std::to_string(cap) +
               ",\"victim\":" + std::to_string(v) + "}";
        first = false;
    }
    out += "]";
}

// ---- meminfo -------------------------------------------------------------------------------------------------
std::string esc(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) {
        if (ch == '\n') out += "\\n";
        else if (ch == '\t') out += "\\t";
        else if (ch == '\r') out += "\\r";
        else if (ch == '"') out += "\\\"";
        else if (ch == '\\') out += "\\\\";
        else out += ch;
    }
    return out + "\"";
}
void memory_cases(std::string& out) {
    out += "\"meminfo\":[";
    const std::vector<std::string> texts = {
        "", "MemFree: 100 kB\n", "MemAvailable: -1 kB\n", "MemAvailable: +1 kB\n", "MemAvailable: 1 MB\n",
        "MemAvailable: 1\n", "MemAvailable: 1x kB\n", "MemAvailable: 18446744073709551615 kB\n",
        "MemAvailable: 18446744073709551616 kB\n", "MemAvailable: 1 kB trailing\n",
        "MemAvailable: 1 kB\nMemAvailable: 2 kB\n", "MemTotal: 999999 kB\nMemAvailable:    12345 kB\nSwapFree: 777 kB\n",
        "MemAvailable: 0 kB", "MemAvailable:\t7\tkB\r\n", "MemAvailableX: 5 kB\n", "MemAvailable: 007 kB\n",
        "  MemAvailable: 9 kB\n", "MemAvailable: 9 kB", "MemAvailable:\n", "MemAvailable: 9 KB\n",
        "MemAvailable: 18014398509481983 kB\n", "MemAvailable: 18014398509481984 kB\n", "x\nMemAvailable: 5 kB\ny\n",
        "MemAvailable: 1 kB\n\n\nfoo: 1 kB\n"};
    for (size_t i = 0; i < texts.size(); ++i) {
        std::istringstream in(texts[i]);
        const auto r = conversation_mem_available(in);
        out += (i ? "," : "") + std::string("{\"text\":") + esc(texts[i]) + ",\"value\":" + (r ? std::to_string(*r) : "null") + "}";
    }
    out += "],\"admit\":[";
    Rng rng(5);
    bool first = true;
    const uint64_t M = UINT64_MAX;
    std::vector<uint64_t> pool = {0, 1, 59, 60, 99, 100, M / 2, M - 1, M};
    for (int c = 0; c < 200; ++c) {
        const bool known = rng.below(5) != 0;
        const uint64_t avail = pool[rng.below(pool.size())], alloc = pool[rng.below(pool.size())], floor = pool[rng.below(pool.size())];
        const bool ok = conversation_memory_admit(known ? std::optional<uint64_t>(avail) : std::nullopt, alloc, floor);
        out += (first ? "" : ",") + std::string("{\"known\":") + (known ? "true" : "false") + ",\"avail\":" + std::to_string(avail) +
               ",\"alloc\":" + std::to_string(alloc) + ",\"floor\":" + std::to_string(floor) + ",\"ok\":" + (ok ? "true" : "false") + "}";
        first = false;
    }
    out += "]";
}

// ---- cache traces --------------------------------------------------------------------------------------------
struct Spec {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    std::vector<std::vector<int32_t>> checkpoints;
    std::vector<std::vector<ConversationImageKey>> cp_imgs;
    size_t gdn = 0;
    bool cvec = true;
};

SavedConversation build(const Spec& s) {
    SavedConversation img;
    img.live.ids = std::vector<int32_t>(s.ids.begin(), s.ids.end());
    img.live.imgs = std::vector<ConversationImageKey>(s.imgs.begin(), s.imgs.end());
    img.live.gdn = std::vector<uint8_t>(s.gdn, 7);
    img.cvec = s.cvec;
    img.checkpoints.reserve(s.checkpoints.size());
    for (size_t i = 0; i < s.checkpoints.size(); ++i) {
        ConversationCheckpoint c;
        c.ids = std::vector<int32_t>(s.checkpoints[i].begin(), s.checkpoints[i].end());
        c.imgs = std::vector<ConversationImageKey>(s.cp_imgs[i].begin(), s.cp_imgs[i].end());
        c.gdn = std::vector<uint8_t>(s.gdn / 4, 3);
        img.checkpoints.push_back(std::move(c));
    }
    return img;
}

std::string spec_json(const Spec& s) {
    std::string cps = "[";
    for (size_t i = 0; i < s.checkpoints.size(); ++i)
        cps += (i ? "," : "") + std::string("{\"ids\":") + arr(s.checkpoints[i]) + ",\"imgs\":" + imgs_json(s.cp_imgs[i]) + "}";
    cps += "]";
    return std::string("{\"ids\":") + arr(s.ids) + ",\"imgs\":" + imgs_json(s.imgs) + ",\"checkpoints\":" + cps +
           ",\"gdn\":" + std::to_string(s.gdn) + ",\"cvec\":" + (s.cvec ? "true" : "false") + "}";
}

// A few synthetic conversation "families" so prefixes genuinely overlap.
struct World {
    std::vector<std::vector<int32_t>> roots;
    explicit World(Rng& rng) {
        for (int r = 0; r < 3; ++r) {
            std::vector<int32_t> root;
            const int len = 3 + (int) rng.below(5);
            for (int i = 0; i < len; ++i) root.push_back((int32_t) (r * 100 + i + 1));
            roots.push_back(root);
        }
    }
    std::vector<int32_t> extend(Rng& rng, const std::vector<int32_t>& base, int more) {
        auto v = base;
        for (int i = 0; i < more; ++i) v.push_back((int32_t) (500 + rng.below(4)));
        return v;
    }
    Spec spec(Rng& rng) {
        Spec s;
        const auto& root = roots[rng.below(roots.size())];
        auto mid = extend(rng, root, (int) rng.below(4));
        s.ids = extend(rng, mid, 1 + (int) rng.below(4));
        if (rng.below(3)) { s.checkpoints.push_back(root); s.cp_imgs.push_back({}); }
        if (rng.below(2) && mid.size() > root.size()) { s.checkpoints.push_back(mid); s.cp_imgs.push_back({}); }
        if (rng.below(6) == 0) s.imgs.push_back({(int64_t) rng.below(s.ids.size()), rng.below(3)});
        for (auto& c : s.cp_imgs) for (const auto& k : s.imgs) if (k.start < (int64_t) 0) c.push_back(k);
        // checkpoint images: those below its length (chain consistency)
        for (size_t i = 0; i < s.checkpoints.size(); ++i)
            for (const auto& k : s.imgs) if (k.start < (int64_t) s.checkpoints[i].size()) s.cp_imgs[i].push_back(k);
        s.gdn = 16 + rng.below(200);
        s.cvec = rng.below(8) != 0;
        return s;
    }
    std::vector<int32_t> prompt(Rng& rng) {
        const auto& root = roots[rng.below(roots.size())];
        return extend(rng, extend(rng, root, (int) rng.below(4)), 1 + (int) rng.below(5));
    }
};

void cache_traces(std::string& out) {
    out += "\"cache_traces\":[";
    for (int t = 0; t < 24; ++t) {
        Rng rng(9000 + t);
        World world(rng);
        const size_t slots = 1 + rng.below(5);
        const size_t one = build(world.spec(rng)).bytes();
        const size_t budget = rng.below(8) == 0 ? 0 : one * (1 + rng.below(6)) + rng.below(400);
        ConversationCache cache(budget, slots);
        std::string ops = "[";
        const int steps = 32;
        for (int i = 0; i < steps; ++i) {
            std::string op, res;
            const uint64_t kind = rng.below(12);
            if (kind <= 3) {
                Spec s = world.spec(rng);
                const size_t held = rng.below(5) == 0 ? rng.below(one * 2 + 1) : 0;
                const bool ok = cache.put(build(s), held);
                op = "{\"op\":\"put\",\"spec\":" + spec_json(s) + ",\"held\":" + std::to_string(held) + "}";
                res = std::string("\"ok\":") + (ok ? "true" : "false");
            } else if (kind <= 6) {
                auto p = world.prompt(rng);
                std::vector<ConversationImageKey> im;
                if (rng.below(8) == 0) im.push_back({(int64_t) rng.below(p.size()), rng.below(3)});
                const bool cv = rng.below(8) != 0;
                const auto m = cache.best(std::vector<int32_t>(p.begin(), p.end()), im, cv);
                op = "{\"op\":\"best\",\"prompt\":" + arr(p) + ",\"imgs\":" + imgs_json(im) + ",\"cvec\":" + (cv ? "true" : "false") + "}";
                res = "\"index\":" + std::to_string(m.index) + ",\"tokens\":" + std::to_string(m.tokens) + ",\"live\":" + (m.live ? "true" : "false");
            } else if (kind == 7) {
                size_t idx = cache.size() ? rng.below(cache.size() + 1) : rng.below(2);
                std::string taken = "null";
                if (idx < cache.size()) {
                    auto img = cache.take(idx);
                    taken = std::to_string(img.bytes()) + ",\"ids\":" + arr(img.live.ids);
                    taken = "{\"bytes\":" + taken + "}";
                }
                op = "{\"op\":\"take\",\"index\":" + std::to_string(idx) + "}";
                res = "\"taken\":" + taken;
            } else if (kind == 8) {
                const size_t incoming = rng.below(one * 2 + 1), held = rng.below(4) == 0 ? rng.below(one + 1) : 0;
                const bool fit = cache.can_fit(incoming, held);
                const bool ok = cache.make_room(incoming, held);
                op = "{\"op\":\"room\",\"incoming\":" + std::to_string(incoming) + ",\"held\":" + std::to_string(held) + "}";
                res = std::string("\"fit\":") + (fit ? "true" : "false") + ",\"ok\":" + (ok ? "true" : "false");
            } else if (kind == 9) {
                std::vector<ConversationKv> layers;
                const size_t n = 1 + rng.below(3);
                layers.reserve(n);
                std::vector<size_t> sizes;
                for (size_t l = 0; l < n; ++l) {
                    ConversationKv kv;
                    sizes.push_back(1 + rng.below(300));
                    kv.k.resize(sizes.back());
                    layers.push_back(std::move(kv));
                }
                const int64_t tokens = (int64_t) (1 + rng.below(40));
                cache.retain(std::move(layers), tokens);
                op = "{\"op\":\"retain\",\"sizes\":" + arr(sizes) + ",\"tokens\":" + std::to_string(tokens) + "}";
                res = "\"retained\":" + std::to_string(cache.retained_bytes());
            } else if (kind == 10) {
                const int64_t dirty = (int64_t) rng.below(45);
                cache.limit_reuse(dirty);
                op = "{\"op\":\"limit\",\"dirty\":" + std::to_string(dirty) + "}";
                res = "\"retained\":" + std::to_string(cache.retained_bytes());
            } else {
                auto reuse = cache.take_reuse();
                op = "{\"op\":\"take_reuse\"}";
                res = "\"layers\":" + std::to_string(reuse.kv.size()) + ",\"unchanged\":" + std::to_string(reuse.unchanged_tokens) +
                      ",\"captured\":" + std::to_string(reuse.captured_tokens);
            }
            ops += (i ? "," : "") + std::string("{\"call\":") + op + ",\"res\":{" + res + "},\"state\":{\"bytes\":" +
                   std::to_string(cache.bytes()) + ",\"size\":" + std::to_string(cache.size()) + ",\"evictions\":" +
                   std::to_string(cache.evictions()) + ",\"superseded\":" + std::to_string(cache.superseded()) +
                   ",\"retained\":" + std::to_string(cache.retained_bytes()) + "}}";
        }
        out += (t ? "," : "") + std::string("{\"budget\":") + std::to_string(budget) + ",\"slots\":" + std::to_string(slots) +
               ",\"ops\":" + ops + "]}";
    }
    out += "]";
}
}  // namespace

int main() {
    std::string out = "{";
    out += "\"sizes\":{\"checkpoint\":" + std::to_string(sizeof(ConversationCheckpoint)) + ",\"kv\":" + std::to_string(sizeof(ConversationKv)) +
           ",\"image_key\":" + std::to_string(sizeof(ConversationImageKey)) + "},";
    buffer_cases(out);
    out += ",";
    eviction_cases(out);
    out += ",";
    memory_cases(out);
    out += ",";
    cache_traces(out);
    out += "}\n";
    std::fputs(out.c_str(), stdout);
    return 0;
}
