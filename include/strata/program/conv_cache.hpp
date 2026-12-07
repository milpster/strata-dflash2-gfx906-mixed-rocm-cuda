// include/strata/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in generate.cpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it (a 30K system prompt is ~30 s at ~1,000 tok/s);
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// --prompt-cache-tail: the extra checkpoint near the prompt's end (`tail[i]`) is the first to go - it serves
/// only a branch of the last request - unless it is the newest item (the one just saved: `n > 1` and the newest
/// stamp).  With no such item this is the plain policy.  Never the root.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail) {
    if (tail != nullptr && n >= 2 && cap >= 2) {
        size_t newest = 0;
        for (size_t i = 1; i < n; ++i)
            if (stamps[i] > stamps[newest]) newest = i;
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && i != newest) return i;
    }
    return eviction_victim(stamps, n, cap);
}

/// The pin=N shared prefixes (`pinned[i]`): they are never the victim, whatever their stamp - the queries that branch
/// from one keep coming back to it, and a least-recently-used rule would drop it while they still do.  The root and
/// the tail rule are as above.  When every other item is pinned too, the policy falls back to the oldest pinned one:
/// the cache still keeps to its `cap` (the caller limits how many pins it takes, so this is a backstop).
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail, const bool* pinned) {
    if (pinned == nullptr) return eviction_victim(stamps, n, cap, tail);
    if (cap < 2 || n < 2) return 0;
    size_t newest = 0;
    for (size_t i = 1; i < n; ++i)
        if (stamps[i] > stamps[newest]) newest = i;
    if (tail != nullptr)
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && !pinned[i] && i != newest) return i;
    size_t v = n;                    // the least recently used among the unpinned non-root items
    for (size_t i = 1; i < n; ++i)
        if (!pinned[i] && (v == n || stamps[i] < stamps[v])) v = i;
    if (v != n) return v;
    v = 1;                           // all pinned: the oldest of them (never the root, index 0)
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// #2409: what a conversation restore can allocate on a card. It writes into session buffers that already exist; the one
/// thing it may create is the calling thread's private copy stream for that card (conversation_copy.hpp), which it takes
/// from the pool of finished threads when there is one, and the first launch of the two small residency kernels loads
/// their code. A stream and an event cost well under 2 MiB where it was measured (conversation_copy_streams_test prints
/// it); 64 MiB covers both many times over and is far below the reserves (--vram-reserve-mib 700), so the check can only
/// fire on a card that is really full.
constexpr uint64_t kRestoreFirstUseMib = 64;

/// Whether a parked snapshot can be restored without a first-use allocation failing: every card for which the restore
/// would have to create its copy stream (`stream_ready[i]` false) must have `need_bytes` free. A card that already has a
/// stream needs nothing, so it never refuses - unlike a floor on `--vram-reserve-mib`, which a loaded card is always under
/// (#2409's review). A missing sample (`free_bytes` null) does not refuse.
inline bool restore_fits(const uint64_t* free_bytes, const uint8_t* stream_ready, size_t n, uint64_t need_bytes) {
    if (free_bytes == nullptr || stream_ready == nullptr || need_bytes == 0) return true;
    for (size_t i = 0; i < n; ++i)
        if (!stream_ready[i] && free_bytes[i] < need_bytes) return false;
    return true;
}

/// --prompt-cache-spread: the item whose removal leaves the smallest gap for its distance from the newest, so the kept
/// points thin out geometrically towards the root and an edit d tokens before the end reads about d again.  `lens`:
/// the chain's token counts.  Never the root, the newest or a pinned item; the tail rule first, as above.
inline size_t spread_victim(const int64_t* lens, const uint64_t* stamps, size_t n, int64_t cap, const bool* tail,
                            const bool* pinned) {
    if (n >= 3 && cap >= 2) {
        auto candidate = [&](size_t i) { return !(pinned && pinned[i]); };
        if (tail != nullptr)
            for (size_t i = 1; i + 1 < n; ++i)
                if (tail[i] && candidate(i)) return i;
        size_t v = n;
        double best = 0;
        for (size_t i = 1; i + 1 < n; ++i) {
            if (!candidate(i)) continue;
            const double gap = double(lens[i + 1] - lens[i - 1]) / double(lens[n - 1] - lens[i - 1]);
            if (v == n || gap < best) { v = i; best = gap; }
        }
        if (v != n) return v;
    }
    return eviction_victim(stamps, n, cap, tail, pinned);
}

// ---- round 13: STRATA_GEN_ANCHOR and STRATA_PARK_DEBOUNCE_MS (round 15 adds the anchor's
// STRATA_GEN_ANCHOR_MIN_TOKENS context gate).  Both are default-OFF env knobs; an absent or
// unusable value keeps the serve path bit-for-bit as before.  The decisions are pure and
// deterministic here so tests/core/conv_cache_knobs_test.cpp can walk them without a device.

/// STRATA_GEN_ANCHOR=1 (any nonzero integer): capture one checkpoint at T, the conversation's full
/// length, at the verified complete-request boundary - before the park that would otherwise publish
/// only the deepest PROMPT-path anchor (checkpoints land at the 16k cadence and the boundary kinds,
/// never on generated tokens), so every continuation of the conversation re-reads the generated tail.
/// With the anchor the park publishes anchor=T and the next continuation's tail re-read is 0.
/// P1 (plan 2026-11-27, rank 1): the gen-end anchor stays **opt-in** until the W2 parity + STATE_HASH
/// window passes; unset or empty is OFF, and only an explicit truthy value turns it on.  (The flip to
/// default-on is a separate, post-W2 change.)
inline bool gen_anchor_on(const char* env) { return env != nullptr && env[0] != '\0' && std::atoi(env) != 0; }

/// STRATA_GEN_ANCHOR_MIN_TOKENS: the gen-end anchor's context gate (round 15).  The anchor wins
/// long-ctx warm TG (81 -> 95 tok/s at 142-160k) but collapses small-ctx warm TG (80-111 -> 29-44
/// at 2k), so it is only taken once the conversation is long enough for the win side to exist.
/// Absent, empty, unparsable or <= 0 = the default 32768 (0 is not a gate - it would re-collapse
/// the small-context arm); anything else clamped to [1024, 1048576].
inline int64_t gen_anchor_min_tokens(const char* env) {
    if (env == nullptr) return 32768;
    const long v = std::atol(env);
    if (v <= 0) return 32768;
    if (v < 1024) return 1024;
    return v > 1048576 ? (int64_t) 1048576 : (int64_t) v;
}

/// Whether the end-of-generation anchor capture runs at this boundary.  Each term is the serve
/// loop's own existing condition: a cancelled request is not a verified boundary, `live_ok` says the
/// session IS this conversation, checkpointing needs the prompt cache, the anchor exists so a PARK
/// can publish it (the tier off: nothing to publish, no pair sidecar to write), T must be a real
/// position, a checkpoint already at T IS the anchor (nothing to add - the capture would only
/// churn the chain), and T must be at or past the context gate `min_tokens` (gen_anchor_min_tokens;
/// pass 0 for the ungated decision the gate must not change).
inline bool gen_anchor_should_capture(bool knob_on, bool cancelled, bool live_ok, int64_t prompt_cache, bool disk_on,
                                      int64_t T, bool ckpt_at_T, int64_t min_tokens) {
    return knob_on && !cancelled && live_ok && prompt_cache > 0 && disk_on && T > 0 && !ckpt_at_T && T >= min_tokens;
}

/// The tail an anchor at T saves the next continuation from re-reading: the tokens between the
/// deepest anchor the chain already holds and T (0 when nothing is deeper to cover).  Those tokens
/// re-forward at the measured 9.6-16.6 ms/tok continuation rate when no anchor covers them.
inline int64_t gen_anchor_saved_tokens(int64_t T, int64_t deepest_anchor) {
    return T > deepest_anchor ? T - deepest_anchor : 0;
}

/// STRATA_PARK_DEBOUNCE_MS: skip a disk park within this many milliseconds of the park this process
/// last wrote.  The park streams the whole conversation (2770 MiB at 142k) per idle boundary, and
/// the park-gain gate only skips SAME-conversation re-parks, so alternating conversations pay the
/// full stream back-to-back; the debounce makes a mid-burst park a skip and leaves the published
/// generation as the insurance it is.  Absent, empty, unparsable or <= 0 = 0 (off); clamped at ten
/// minutes so a mistyped value cannot park a busy server never.
inline int64_t park_debounce_ms(const char* env) {
    if (env == nullptr) return 0;
    const long v = std::atol(env);
    if (v <= 0) return 0;
    constexpr long kMaxMs = 10ll * 60ll * 1000ll;
    return v > kMaxMs ? (int64_t) kMaxMs : (int64_t) v;
}

/// Whether a park NOW falls inside the debounce window of the last park written.  `last_park_ms` < 0:
/// no park yet, never debounced.  The window is [0, debounce_ms): a park exactly N ms after the last
/// one goes through.  Times are one monotonic clock the caller samples; `now < last` cannot happen.
inline bool park_debounced(int64_t debounce_ms, int64_t now_ms, int64_t last_park_ms) {
    return debounce_ms > 0 && last_park_ms >= 0 && now_ms - last_park_ms < debounce_ms;
}

/// The partial-RAM head gate (partial_ram_restore_for_conversation_cache, step 4).  A head is a warm
/// start that composes with the disk generation covering the tail, so keeping one is legal only when
/// THIS park published that generation: `disk_published` is disk_park's own return value.  A park
/// that was debounced, gain-gated, quota-refused or failed published nothing, and a head then would
/// restore into a hole.  `cache_ceiling_bytes` <= 0: the head path is off (today's behaviour).  A
/// whole image exactly at the ceiling is not over it: the head path stays off.
inline bool head_park_legal(bool disk_published, size_t cache_ceiling_bytes, size_t estimate_bytes) {
    return disk_published && cache_ceiling_bytes > 0 && estimate_bytes > cache_ceiling_bytes;
}

/// The over-ceiling disk-only return (oracle review B4).  An image over the RAM ceiling is the disk tier's
/// job whether or not THIS park published: before the head work the return did not depend on the park's
/// outcome, and gating it on `disk_published` alone let a failed park fall through to the whole-image RAM
/// park, which the cache BUDGET (not the ceiling) admits - a 512 MiB-4 GiB image built and resident over the
/// operator's ceiling, which apply_cache_ceiling cannot drop while no generation at T is published.  True
/// means: log and return without keeping anything in RAM.  With a publication the head path decides instead
/// (head_park_legal), and with the disk tier off the ordinary budget admission stays as it was.
inline bool over_ceiling_disk_only(bool disk_on, bool disk_published, size_t cache_ceiling_bytes,
                                   size_t estimate_bytes) {
    return disk_on && !disk_published && cache_ceiling_bytes > 0 && estimate_bytes > cache_ceiling_bytes;
}

}  // namespace strata::program::conv_cache
