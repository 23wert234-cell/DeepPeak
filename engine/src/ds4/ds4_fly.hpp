// src/ds4/ds4_fly.hpp - opt-in approximate speculative verification after "FLy" (arXiv:2511.22972), as a pure function on
// the verify window's picks so it can be unit-tested without a GPU.
//
// A verify window has n drafts d_0 .. d_{n-1} and the target's pick at each of its n + 1 rows: pick[k] is what the
// target takes at row k given the window's own tokens before it (y, d_0 .. d_{k-1}) - the draft itself when the
// speculative rule kept it (greedy: pick[k] == d_k means d_k is the argmax), else the correction.  The exact rule keeps
// the drafts up to the first k with pick[k] != d_k.
//
// With a lookahead window w > 0 a mismatch at k is DEFERRED - d_k kept all the same - when
//   (1) the w drafts after it exist in the window (k + w <= n - 1) and every one of them matches its pick
//       (pick[k + j] == d_{k + j}, j = 1 .. w: rows already computed in this forward pass, with d_k as their context),
//   (2) the guard accepts d_k on the target's row k: its rank among the row's logits is below topk (topk <= 0: no rank
//       check) and p(d_k) / p(max) >= min_p (min_p <= 0: no check) - so a token the target finds wild is never kept,
//       whatever follows it.
// A deferral moves on to k + 1, where the rule applies again (chained).  The first mismatch that is not deferred ends
// the kept drafts as before: `next` stays pick[m] of the returned m, which is also what the caller's rollback, drafter
// seeding and accounting use (m drafts kept, the window's first m + 1 rows).  Window 0: m is returned untouched.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace maya::ds4 {

struct FlyCfg {
    int window = 0;        // DS4_FLY_WINDOW: 0 off, 1..2 the lookahead drafts that must match
    int topk = 8;          // DS4_FLY_TOPK: the deferred draft's rank on the target's row must be below it (<= 0: no check)
    float min_p = 0.02f;   // DS4_FLY_MIN_P: p(d) >= min_p * p(max) (<= 0: no check)
};

// end is exclusive and includes the proposed token. Never inspect unverified
// lookahead, another sequence's history, or the match itself. Overlap is valid
// (e.g. a short periodic loop). On missing history keep the exact verifier's pick.
inline bool fly_repeated(const std::vector<int32_t>& history, int64_t end) {
    constexpr int64_t span = 4;  // default lookup trigram plus its continuation
    if (end < 1 || static_cast<uint64_t>(end) > history.size()) return true;
    if (end <= span) return false;
    const auto last = history.begin() + end;
    // Lookup can reach the entire prompt. Search backwards so recent copies
    // are cheap, with no age at which an old match becomes eligible again.
    return std::find_end(history.begin(), last - 1, last - span, last) != last - 1;
}

// The raw-logit gate below cannot see penalties or bias applied by the sampler.
// In protected mode leave the exact rejection intact throughout those requests.
inline bool fly_preserve_pick(bool protect, int pen_n, bool biased, const std::vector<int32_t>& history, int64_t end) {
    return protect && (pen_n > 0 || biased || fly_repeated(history, end));
}

// The tokens that hold an answer's structure, by the pack's vocabulary (tokenizer/vocab.json): FLy never trades one of
// them, in either direction - the target's pick stands where the pick or the draft is a control token (<think>, </think>,
// the end of the sentence, a role, the DSML marker) or may open a tag ("<", "</"), and everywhere inside a DSML tag, from
// its marker to the ">" that closes it: a tool's name, a parameter's name and its string="..".  Host tables alone: asked
// before either guard on the logits, so nothing is copied from the GPU for it.
class FlyTokens {
public:
    // the vocabulary's {"token": id, ...}; V: the model's tokens, eos: its end token.  false (nothing known): not readable
    bool load(const std::string& path, int V, int eos) {
        std::ifstream f(path, std::ios::binary);
        const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return parse(s, V, eos);
    }
    bool parse(std::string_view s, int V, int eos) {
        cls_.clear();
        dsml_ = -1;
        std::vector<uint8_t> c((size_t) std::max(0, V), 0);
        bool open = false, close = false;
        size_t i = 0;
        const auto skip = [&](const char* what) {
            while (i < s.size() && std::string_view(what).find(s[i]) != std::string_view::npos) ++i;
        };
        for (skip(" \t\r\n{"); i < s.size() && s[i] == '"'; skip(" \t\r\n,")) {
            std::string t;
            for (++i; i < s.size() && s[i] != '"'; ++i) {
                if (s[i] != '\\') { t += s[i]; continue; }
                if (++i >= s.size()) return false;
                if (s[i] == 'u') {   // (\uXXXX in UTF-8; half of a pair: a letter of no interest here)
                    if (i + 4 >= s.size()) return false;
                    const unsigned u = (unsigned) std::strtoul(std::string(s.substr(i + 1, 4)).c_str(), nullptr, 16);
                    if (u < 0x80) t += (char) u;
                    else if (u < 0x800) t += {(char) (0xc0 | u >> 6), (char) (0x80 | (u & 63))};
                    else t += {(char) (0xe0 | u >> 12), (char) (0x80 | (u >> 6 & 63)), (char) (0x80 | (u & 63))};
                    i += 4;
                } else t += s[i] == 'n' ? '\n' : s[i] == 't' ? '\t' : s[i] == 'r' ? '\r' : s[i];
            }
            if (i >= s.size()) return false;
            ++i;
            skip(" \t\r\n:");
            int id = 0;
            const size_t digits = i;
            for (; i < s.size() && s[i] >= '0' && s[i] <= '9' && i - digits < 9; ++i) id = id * 10 + (s[i] - '0');
            if (i == digits) return false;
            if (id >= V) continue;
            uint8_t& k = c[(size_t) id];
            const auto ends = [&](std::string_view e) { return t.size() >= e.size() && t.compare(t.size() - e.size(), e.size(), e) == 0; };
            // (the full-width bar: only added tokens spell it, ordinary ones are written in the byte alphabet)
            if (t.find("\xef\xbd\x9c") != std::string::npos || t == "<think>" || t == "</think>") k |= kControl;
            if (t.find("DSML") != std::string::npos && (k & kControl)) dsml_ = id;
            if (ends("<") || ends("</")) k |= kOpens, open = true;
            if (t.find('>') != std::string::npos) k |= kCloses, close = true;
        }
        if (eos >= 0 && eos < V) c[(size_t) eos] |= kControl;
        if (i >= s.size() || s[i] != '}' || !open || !close) return false;   // (cut short, or no vocabulary)
        cls_ = std::move(c);
        return true;
    }
    bool known() const { return !cls_.empty(); }
    int dsml() const { return dsml_; }
    // whether the target's pick must stand against draft at position `at`; history[0 .. at): the tokens before it (the
    // window's own kept drafts among them).  Without a vocabulary, or the tokens before: yes
    bool keep(int pick, int draft, const std::vector<int32_t>& history, int64_t at) const {
        if (!known() || at < 0 || (uint64_t) at > history.size()) return true;
        if ((of(pick) | of(draft)) & (kControl | kOpens)) return true;
        for (int64_t i = at - 1; dsml_ >= 0 && i >= 0 && i >= at - kTag; --i) {
            if (history[(size_t) i] == dsml_) return true;
            if (of(history[(size_t) i]) & kCloses) return false;
        }
        return false;
    }

private:
    static constexpr uint8_t kControl = 1, kOpens = 2, kCloses = 4;
    static constexpr int64_t kTag = 256;   // (a tag's longest: a name of 64 characters is far shorter)
    uint8_t of(int t) const { return t >= 0 && (size_t) t < cls_.size() ? cls_[(size_t) t] : kControl; }
    std::vector<uint8_t> cls_;
    int dsml_ = -1;
};

struct FlyStats {
    uint64_t windows = 0, drafts = 0, deferred = 0, rejected = 0;   // rejected: windows that still ended on a mismatch
};

// the settings from the environment's strings (null: the default)
inline FlyCfg fly_parse(const char* window, const char* topk, const char* min_p) {
    FlyCfg c;
    if (window != nullptr) c.window = std::max(0, std::min(2, std::atoi(window)));
    if (topk != nullptr) c.topk = std::atoi(topk);
    if (min_p != nullptr) c.min_p = (float) std::atof(min_p);
    return c;
}

// the target-side guard on one logits row (V values): token tok's rank (the logits strictly above it) is below
// c.topk, and exp((l_tok - l_max) / temperature) >= c.min_p (temperature <= 0: 1)
inline bool fly_guard_host(const float* logits, int V, int tok, float temperature, const FlyCfg& c) {
    if (tok < 0 || tok >= V) return false;
    if (c.topk <= 0 && c.min_p <= 0.0f) return true;
    const float lt = logits[tok];
    float mx = lt;
    int rank = 0;
    for (int i = 0; i < V; ++i) {
        mx = std::max(mx, logits[i]);
        rank += logits[i] > lt;
    }
    if (c.topk > 0 && rank >= c.topk) return false;
    if (c.min_p > 0.0f) {
        const float t = temperature > 0.0f ? temperature : 1.0f;
        if (std::exp((double) (lt - mx) / (double) t) < (double) c.min_p) return false;
    }
    return true;
}

// m: the exact rule's kept drafts (the first mismatch, or n); guard(row, token) -> bool.  Returns the kept drafts.
template <class Guard>
inline int fly_extend(int m, int n, const int* pick, const int* drafts, const FlyCfg& c, Guard guard,
                      uint64_t* deferred = nullptr) {
    if (c.window <= 0) return m;
    while (m < n) {
        if (pick[m] == drafts[m]) {   // (the exact rule keeps it)
            ++m;
            continue;
        }
        if (m + c.window > n - 1) break;   // (the window's tail: fewer than w drafts after it)
        bool follow = true;
        for (int j = 1; j <= c.window && follow; ++j) follow = pick[m + j] == drafts[m + j];
        if (!follow || !guard(m, drafts[m])) break;
        if (deferred != nullptr) ++*deferred;
        ++m;
    }
    return m;
}

// A literal suffix is verified exactly even when the caller uses FLy
// on the DSpark portion. Never use copied tokens as lookahead for FLy.
template<class Defer>
inline int verified_prefix(const int* picks, const int* drafts, int count, int fly_count, Defer defer,
                           int* exact_prefix = nullptr) {
    int kept = 0;
    while (kept < count && picks[kept] == drafts[kept]) ++kept;
    if (exact_prefix) *exact_prefix = kept;
    if (kept < fly_count) {
        kept = defer(kept, fly_count);
        if (kept == fly_count)
            while (kept < count && picks[kept] == drafts[kept]) ++kept;
    }
    return kept;
}

}  // namespace maya::ds4
