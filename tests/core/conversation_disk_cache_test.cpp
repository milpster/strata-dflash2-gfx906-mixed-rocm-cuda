// CPU-only tests for the automatic disk tier's host policy
// (include/strata/core/conversation_disk_cache.hpp): the bounded index and its lookup, the reserve-before-write
// quota with its protections, the publication order, the pair-sidecar reclaim, and the restart inventory that
// rebuilds the index from committed manifests and reconciles the folder's own trash.
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no CUDA, no model, no GPU.
#include "strata/core/conversation_disk_cache.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

fs::path g_tmp;
fs::path dir(const char* name) { return g_tmp / name; }

const SessionFileIdentity kId{0x1111222233334444ull, 0x5555666677778888ull};
const SessionFileIdentity kOther{0x9999888877776666ull, 0x5555444433332222ull};

SessionLayoutIdentity layout() {
    SessionLayoutIdentity l;
    for (size_t i = 0; i < l.geometry.size(); ++i) l.geometry[i] = int64_t(100 + i);
    l.stages = {{0, 2, 2}};   // one stage, two K/V layers
    return l;
}
SessionV2Requirement want() {
    SessionV2Requirement w;
    w.check_layout = true;
    w.check_draft = false;   // the tier restores a generation's ring horizon, it never compares it
    w.layout = layout();
    return w;
}
SessionReadV2Limits limits() {
    SessionReadV2Limits l;
    l.max_manifest_bytes = 8u << 20;
    l.max_tokens = 1u << 20;
    l.max_images = 1u << 20;
    l.max_checkpoints = 16;
    l.max_stages = 4;
    l.max_regions = 512;
    l.admit = [](uint64_t, std::string&) { return true; };
    return l;
}

std::vector<uint8_t> data_of(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 131u + seed);
    return v;
}

// One fixture generation: `n` tokens from its own tag's range, optional pictures, the drafter's ring and a
// checkpoint PAIR on demand, a use stamp (the index's LRU order) and a pin.
struct Spec {
    int64_t n = 100;
    int64_t tag = 1;
    std::vector<ConversationImageKey> images;
    bool cvec = true;
    bool draft = false;
    bool pair = false;
    uint64_t pair_bytes = 1u << 13;
    uint64_t used = 1;
    bool pinned = false;
    size_t kv_bytes = 0;   // 0: the small fixture region; a big one fills the writer's block (see 6.3's faults)
    // 0: the default chain {n/2, n}.  Otherwise the checkpoint prefixes to publish, ascending, each a real
    // checkpoint of the file - the case the lookup's checkpoint candidates are about.
    std::vector<int64_t> ckpts;
    // Which of those checkpoints carry a paired draft capture (by INDEX in `ckpts`, or in the default chain).
    // Empty with `pair` set: the default chain's second checkpoint, as the fixtures always had it.
    std::vector<int64_t> pair_at;
};
std::vector<int32_t> tokens_of(const Spec& s) {
    std::vector<int32_t> v((size_t) s.n);
    for (int64_t i = 0; i < s.n; ++i) v[(size_t) i] = int32_t(s.tag * 1000 + i + 1);
    return v;
}
// a prompt that STARTS with this conversation (one token more: a resume has something left to read)
std::vector<int32_t> prompt_of(const Spec& s) {
    std::vector<int32_t> v = tokens_of(s);
    v.push_back(int32_t(s.tag * 1000 + s.n + 1));
    return v;
}

SessionManifestV2 build(const Spec& s, std::vector<std::vector<uint8_t>>& data) {
    SessionManifestV2 m;
    m.layout = layout();
    m.cvec = s.cvec;
    m.tokens = tokens_of(s);
    m.images = s.images;
    const auto L = int32_t(SessionRegionKind::live_state), K = int32_t(SessionRegionKind::kv),
             C = int32_t(SessionRegionKind::checkpoint_state), D = int32_t(SessionRegionKind::dflash),
             P = int32_t(SessionRegionKind::dflash_pair);
    const auto add = [&](int32_t kind, int64_t stage, int64_t index, int64_t part, size_t n, uint8_t seed) {
        SessionRegion r;
        r.kind = kind; r.stage = stage; r.index = index; r.part = part; r.bytes = n;
        m.regions.push_back(r);
        data.push_back(data_of(n, seed));
    };
    const std::array<size_t, 5> live{4096, 64, 128, 32, 8};
    const std::array<size_t, 5> kv{s.kv_bytes ? s.kv_bytes : 512, 64, 16, 16, 128};
    const std::array<size_t, 5> ck{100, 10, 10, 4, 4};
    for (int p = 0; p < 5; ++p) add(L, 0, 0, p, live[p], uint8_t(11 + p));
    for (int layer = 0; layer < 2; ++layer)
        for (int p = 0; p < 5; ++p) add(K, 0, layer, p, kv[p], uint8_t(21 + layer * 5 + p));
    std::vector<int64_t> chain = s.ckpts;
    if (chain.empty()) chain = {s.n / 2, s.n};
    m.checkpoints.clear();
    for (const int64_t p : chain) {
        SessionCheckpointMeta c;
        c.prefix = uint64_t(p);
        c.used = uint64_t(s.used);
        c.pinned = s.pinned;
        m.checkpoints.push_back(c);
    }
    std::vector<int64_t> paired = s.pair_at;
    if (paired.empty() && s.pair) paired = {1};
    for (size_t i = 0; i < m.checkpoints.size(); ++i)
        for (int p = 0; p < 5; ++p) add(C, 0, int64_t(i), p, ck[p], uint8_t(41 + i * 5 + p));
    if (s.draft) {
        // the fixture's ring must be wide enough to hold the conversation: the writer refuses a draft whose
        // counters sit past its capacity, and the checkpoint tests park generations far beyond 8192 tokens
        const int64_t cap = std::max<int64_t>(8192, s.n + 1024);
        m.draft = {2, 2112, 2048, cap, s.n, s.n + 500, 0x5a5a5a5aull};
        add(D, 0, 0, 0, 1u << 12, 77);
    }
    for (size_t k = 0; k < paired.size(); ++k) {   // a legal paired capture at each named checkpoint: captured AT its prefix
        const int64_t which = paired[k];
        auto& c = m.checkpoints[(size_t) which];
        add(P, 0, which, 0, s.pair_bytes, uint8_t(131 + which));
        c.ring_id = 0xC0FFEEull + uint64_t(k);   // distinct per pair; the fixtures' one and only pair keeps its id
        c.ring_bytes = s.pair_bytes;
        c.ring_checksum = session_hash64(data.back().data(), data.back().size(), 0);
        c.ring_cells = m.draft.ring_cells;
        c.ring_window = m.draft.window;
        c.ring_capacity = m.draft.capacity;
        c.ring_committed_end = int64_t(c.prefix);
        c.ring_appended_through = m.draft.appended_through;
    }
    return m;
}

std::vector<SessionRegionSource> sources_of(const SessionManifestV2& m, const std::vector<std::vector<uint8_t>>& data) {
    std::vector<SessionRegionSource> out;
    for (size_t i = 0; i < m.regions.size(); ++i) {
        const auto& r = m.regions[i];
        const std::vector<uint8_t>* d = &data[i];
        SessionRegionSource s;
        s.kind = r.kind; s.stage = r.stage; s.index = r.index; s.part = r.part; s.size = d->size();
        s.read = [d](size_t off, void* dst, size_t n) {
            if (off + n > d->size()) return false;
            std::memcpy(dst, d->data() + off, n);
            return true;
        };
        s.error = [] { return std::string("fixture source"); };
        out.push_back(std::move(s));
    }
    return out;
}

struct Parked {
    std::string path;
    uint64_t serial = 0;
    uint64_t bytes = 0;
};

// The park leg of plan 6.1-6.3 for one fixture conversation: plan -> the exact size -> reserve -> write ->
// publish.  `publish == false` stops after the rename (the crash between publication and the index).
bool park(DiskCache& c, const Spec& s, std::string& why, Parked* out = nullptr,
          const SessionWriteOptions& wo = {}, bool publish = true) {
    std::vector<std::vector<uint8_t>> data;
    const SessionManifestV2 m = build(s, data);
    uint64_t exact = 0;
    if (!session_file_v2_size(m, exact, why)) return false;
    DiskGeneration meta;
    meta.tokens = tokens_of(s);
    meta.images = s.images;
    meta.cvec = s.cvec;
    meta.bytes = exact;
    meta.pinned = s.pinned;
    for (const auto& cm : m.checkpoints) {
        meta.anchor = std::max<int64_t>(meta.anchor, (int64_t) cm.prefix);
        if (cm.ring_id) {
            meta.pair_prefix = std::max<int64_t>(meta.pair_prefix, (int64_t) cm.prefix);
            meta.ring_ids.push_back(cm.ring_id);
        }
        // the lookup's candidate list, exactly as the engine's publish fills it from the manifest's own metas
        meta.ckpt_prefixes.push_back((int64_t) cm.prefix);
    }
    meta.tail_draft = s.draft;
    DiskReservation res;
    if (!c.reserve(exact, 0, disk_generation_index_bytes(meta), res, why)) return false;
    size_t bytes = 0;
    SessionStatus st;
    const bool wrote = session_file_write_v2(res.path, kId, m, sources_of(m, data), bytes, why, wo, &st);
    const bool dir_pending = !wrote && st.published;
    if (!wrote && !dir_pending) {
        c.release(res);
        return false;
    }
    if (out) {
        out->path = res.path;
        out->serial = res.serial;
        out->bytes = wrote ? (uint64_t) bytes : exact;
    }
    if (!publish) return true;
    meta.bytes = wrote ? (uint64_t) bytes : exact;
    return c.publish(res, std::move(meta), dir_pending, why);
}

// A capture's sidecar: the file the checkpoint-boundary capture wrote, plus the tier's booking of it
void note_sidecar_file(DiskCache& c, uint64_t id, size_t bytes) {
    std::ofstream f(c.sidecar_path(id), std::ios::binary | std::ios::trunc);
    const std::vector<uint8_t> d = data_of(bytes, uint8_t(id));
    f.write((const char*) d.data(), (std::streamsize) d.size());
    f.close();
    c.note_sidecar(id, bytes);
}

DiskCacheOptions opts(const fs::path& d, uint64_t budget, uint64_t index_cap = 4u << 20, size_t max_entries = 0,
                      uint64_t min_free = 0) {
    DiskCacheOptions o;
    o.dir = d.string();
    o.budget = budget;
    o.index_cap = index_cap;
    o.max_entries = max_entries;
    o.min_free_bytes = min_free;
    o.direct_io = true;
    return o;
}
bool open(DiskCache& c, std::string& why) { return c.open(kId, want(), limits(), why); }
bool is_refused(DiskRefusal r, const char* name) { return std::strcmp(disk_refusal_name(r), name) == 0; }

// ============ 6.1: the index, the lookup, the tie and the supersession order ============
void test_lookup_and_supersession() {
    const fs::path d = dir("lookup");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "lookup: open");
    const Spec a{100, 1, {}, true, false, false, 0, 1, false};
    const Spec b{150, 1, {}, true, false, false, 0, 2, false};
    Parked pa, pb, pa2;
    check(park(c, a, why, &pa), "lookup: park A");
    check(park(c, b, why, &pb), "lookup: park B");
    check(c.entries() == 2 && c.used() == pa.bytes + pb.bytes, "lookup: both generations are charged");
    const DiskGeneration* g = c.best(prompt_of(b), {}, true).gen;
    check(g != nullptr && g->serial == pb.serial, "lookup: the deeper generation wins");
    g = c.best(prompt_of(a), {}, true).gen;
    check(g != nullptr && g->serial == pa.serial, "lookup: A answers its own prompt");
    // A prompt EXACTLY as long as a published generation is no full-generation resume (a resume leaves at least one
    // token to read) - but every CHECKPOINT below it is, and the deepest one across all generations answers: B
    // (150 tokens, of which A's are the prefix) holds a checkpoint at 75, deeper than A's own at 50.
    const DiskBestMatch eq = c.best(tokens_of(a), {}, true);
    check(eq.gen != nullptr && eq.selected == 75 && eq.gen->serial == pb.serial,
          "lookup: a prompt equal to a generation mounts the deepest checkpoint of any of them");
    const std::vector<int32_t> a_toks = tokens_of(a);
    check(c.best(std::vector<int32_t>(a_toks.begin(), a_toks.begin() + 25), {}, true).gen == nullptr,
          "lookup: a prompt shorter than every checkpoint is no resume");
    check(c.best(prompt_of(b), {}, false).gen == nullptr, "lookup: cvec must match");
    const Spec ai{100, 2, {{10, 0x1111ull}}, true, false, false, 0, 3, false};
    Parked pai;
    check(park(c, ai, why, &pai), "lookup: park a conversation with a picture");
    check(c.best(prompt_of(ai), {{10, 0x2222ull}}, true).gen == nullptr, "lookup: a different picture is no match");
    check(c.best(prompt_of(ai), {{10, 0x1111ull}}, true).gen->serial == pai.serial, "lookup: the picture matches");
    check(c.best(prompt_of(ai), {{10, 0x1111ull}, {150, 0x3333ull}}, true).gen != nullptr,
          "lookup: a picture past its length is not part of the match");
    check(c.best(prompt_of(ai), {{10, 0x1111ull}, {100, 0x3333ull}}, true).gen != nullptr,
          "lookup: a picture at its length is not below it");
    // parking A again retires the generation it outgrew - only AFTER the replacement published (plan 6.3)
    check(park(c, a, why, &pa2), "lookup: park A again");
    check(c.entries() == 4 && fs::exists(pa.path), "lookup: the older generation is still published");
    check(c.retire_superseded(tokens_of(a), {}, true, pa2.serial) == 1, "lookup: the superseded generation retires");
    check(c.retire_superseded(tokens_of(a), {}, true, pa2.serial) == 0, "lookup: the published generation is never its own victim");
    check(!fs::exists(pa.path) && fs::exists(pa2.path) && fs::exists(pb.path), "lookup: only its file goes");
    check(c.entries() == 3 && c.stats().superseded == 1, "lookup: the index holds the live generations");
    check(c.best(prompt_of(a), {}, true).gen->serial == pa2.serial, "lookup: the newest copy answers");
    check(c.parked_prefix_tokens(tokens_of(a), {}, true) == 100, "lookup: this conversation's parked prefix");
    check(c.parked_prefix_tokens(tokens_of(b), {}, true) == 150, "lookup: the longer conversation's prefix");
    check(c.parked_prefix_tokens(tokens_of(ai), {}, true) == 0, "lookup: a conversation with pictures is not this one");
    check(c.find(pb.serial) != nullptr && c.find(pa.serial) == nullptr, "lookup: the retired serial is gone");
}

// ============ the disk tier's --conversation-cache-park-gain: what a publish now would supersede ============
// The comparison is `retire_superseded`'s own rule (a published generation whose tokens are a PREFIX of these,
// the pictures below that length exactly these, the same cvec), so a conversation that only appends keeps the
// file it already wrote until it advanced the gain past it.
void test_park_gain() {
    const fs::path d = dir("gain");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "gain: open");
    const Spec a{100, 1, {}, true, false, false, 0, 1, false};
    const Spec grown{200, 1, {}, true, false, false, 0, 2, false};   // the same conversation, 100 tokens more
    check(c.parked_prefix_tokens(tokens_of(a), {}, true) == 0, "gain: an empty tier supersedes nothing");
    check(c.publish_worth(tokens_of(a), {}, true, 4096), "gain: the first generation always publishes");
    Parked pa;
    check(park(c, a, why, &pa), "gain: publish A at 100");
    check(c.parked_prefix_tokens(tokens_of(a), {}, true) == 100, "gain: the published generation is the prefix");
    check(c.parked_prefix_tokens(tokens_of(grown), {}, true) == 100,
          "gain: a grown conversation keeps its published prefix (the rule is a prefix, not an equal image)");
    check(!c.publish_worth(tokens_of(grown), {}, true, 4096), "gain: advanced 100 of 4096 - publish nothing");
    check(c.publish_worth(tokens_of(grown), {}, true, 100), "gain: advanced exactly the gain - publish");
    check(!c.publish_worth(tokens_of(grown), {}, true, 101), "gain: one short of the gain - publish nothing");
    check(c.publish_worth(tokens_of(grown), {}, true, 0), "gain: 0 publishes every turn, as before");
    Parked pg;
    check(park(c, grown, why, &pg), "gain: publish the grown generation");
    check(!c.publish_worth(tokens_of(grown), {}, true, 4096),
          "gain: republishing what is published is a pure rewrite - publish nothing");
    const Spec more{400, 1, {}, true, false, false, 0, 3, false};
    check(c.parked_prefix_tokens(tokens_of(more), {}, true) == 200, "gain: the DEEPEST published prefix counts");
    check(c.publish_worth(tokens_of(more), {}, true, 200), "gain: advanced exactly 200 past 200 - publish");
    check(!c.publish_worth(tokens_of(more), {}, true, 201), "gain: short of it - publish nothing");
    const Spec other{120, 7, {}, true, false, false, 0, 4, false};
    check(c.parked_prefix_tokens(tokens_of(other), {}, true) == 0, "gain: another conversation has no published prefix");
    check(c.publish_worth(tokens_of(other), {}, true, 4096), "gain: a new conversation publishes at any gain");
    check(c.parked_prefix_tokens(tokens_of(grown), {}, false) == 0, "gain: the cvec is part of the identity");
    const Spec pic{150, 1, {{10, 0x1111ull}}, true, false, false, 0, 5, false};
    const Spec pic_grown{300, 1, {{10, 0x1111ull}}, true, false, false, 0, 6, false};
    Parked pp;
    check(park(c, pic, why, &pp), "gain: publish a conversation with a picture");
    check(c.parked_prefix_tokens(tokens_of(pic), {{10, 0x1111ull}}, true) == 150, "gain: its picture is part of the match");
    check(c.parked_prefix_tokens(tokens_of(pic), {{10, 0x2222ull}}, true) == 0, "gain: a re-encoded picture is not this conversation");
    check(c.parked_prefix_tokens(tokens_of(pic), {}, true) == 100, "gain: the published picture is below its length, so the shorter copy matches");
    check(c.parked_prefix_tokens(tokens_of(pic_grown), {{10, 0x1111ull}}, true) == 150, "gain: the picture below the published length matches");
    check(c.publish_worth(tokens_of(pic_grown), {{10, 0x1111ull}}, true, 150), "gain: the picture's conversation gates on the same rule");
    check(!c.publish_worth(tokens_of(pic_grown), {{10, 0x1111ull}}, true, 151), "gain: one short of it - publish nothing");
    check(c.parked_prefix_tokens(tokens_of(pic_grown), {{10, 0x1111ull}, {200, 0x3333ull}}, true) == 150,
          "gain: a picture past the published length is not part of the match");
}

// A folder is one engine's: the owner lock keeps a second out and a dead owner's is taken over.
void test_owner_lock() {
    const fs::path d = dir("owner");
    std::string why;
    {
        DiskCache a(opts(d, 64u << 20));
        DiskCache b(opts(d, 64u << 20));
        check(open(a, why), "owner: the first engine opens");
        check(fs::exists(d / "owner.lock"), "owner: the lock is in the folder");
        check(!open(b, why) && why.find("another engine") != std::string::npos, "owner: a live owner refuses a second");
        check(b.entries() == 0, "owner: the refused cache indexed nothing");
    }   // a.~DiskCache released the lock
    DiskCache c(opts(d, 64u << 20));
    check(open(c, why), "owner: a released lock is taken");
}

// ============ 6.3: the quota, the eviction order and the protections ============
// Three published generations in their own folder, oldest first by use stamp; `pin` marks the OLDEST pinned.
struct Fixtures {
    uint64_t per = 0;
    std::string p1, p2, p3;
    uint64_t s1 = 0, s2 = 0, s3 = 0;
};
Fixtures fixtures(const fs::path& d, std::string& why, bool pin_oldest) {
    Fixtures f;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "quota: the fixture cache opens");
    Parked a, b, e;
    check(park(c, Spec{100, 1, {}, true, false, false, 0, 1, pin_oldest}, why, &a), "quota: park the first");
    check(park(c, Spec{100, 2, {}, true, false, false, 0, 2, false}, why, &b), "quota: park the second");
    check(park(c, Spec{100, 3, {}, true, false, false, 0, 3, false}, why, &e), "quota: park the third");
    f.per = a.bytes;
    f.p1 = a.path; f.p2 = b.path; f.p3 = e.path;
    f.s1 = a.serial; f.s2 = b.serial; f.s3 = e.serial;
    check(f.per > 0 && c.used() == 3 * f.per, "quota: the three files are charged");
    return f;
}
void test_quota_and_protections() {
    std::string why;
    {
        // the reservation prices the complete write (the published file and the writer's temporary), so a
        // budget with room for the three files has no room for a fourth write until the oldest go
        const fs::path d = dir("quota-evict");
        const Fixtures f = fixtures(d, why, false);
        DiskCache c(opts(d, 3 * f.per));
        check(open(c, why), "quota: the tight cache indexes all three");
        check(c.entries() == 3 && c.used() == 3 * f.per, "quota: the restart charges the files it found");
        DiskReservation res;
        check(c.reserve(f.per, 0, 64, res, why), "quota: the write fits only by evicting");
        check(res.evicted == 2, "quota: the oldest generations went to fit");
        check(!fs::exists(f.p1) && !fs::exists(f.p2) && fs::exists(f.p3), "quota: the OLDEST eligible files went");
        check(c.entries() == 1 && c.used() == f.per, "quota: their bytes came back to the quota");
        check(c.stats().evictions == 2, "quota: the evictions are counted");
        c.release(res);
        check(c.reserved() == 0, "quota: a released reservation is gone");
    }
    {
        // every generation protected - the incoming donor guarded, a file open - refuses the write, and
        // nothing on disk changes
        const fs::path d = dir("quota-protect");
        const Fixtures f = fixtures(d, why, false);
        DiskCache c(opts(d, 3 * f.per));
        check(open(c, why), "protect: the cache indexes the three");
        c.guard(f.s1);
        c.guard(f.s2);
        c.reference(f.s3);
        DiskReservation r;
        check(!c.reserve(f.per, 0, 64, r, why) && is_refused(r.refusal, "protected"),
              "protect: a guarded and referenced index refuses the write");
        check(c.entries() == 3 && fs::exists(f.p1) && fs::exists(f.p2) && fs::exists(f.p3),
              "protect: protection evicted nothing");
        check(c.reserved() == 0 && c.stats().last_refusal == DiskRefusal::protected_,
              "protect: nothing is held and the refusal is reported");
        // use() reorders the LRU: the generation a request mounted is the last to go
        c.unguard(f.s1);
        c.unguard(f.s2);
        c.unreference(f.s3);
        c.use(f.s1);
        DiskReservation r2;
        check(c.reserve(f.per, 0, 64, r2, why), "lru: a write fits after the LRU moves");
        check(!fs::exists(f.p2) && fs::exists(f.p1), "lru: the freshly mounted generation stayed");
        r2.held = false;
    }
    {
        // the pinned root is never the victim: the unpinned ones go around it
        const fs::path d = dir("quota-pin");
        const Fixtures f = fixtures(d, why, true);
        DiskCache c(opts(d, 3 * f.per));
        check(open(c, why), "pin: the cache with a pinned root opens");
        check(c.find(f.s1) != nullptr && c.find(f.s1)->pinned, "pin: the pin travels with the published file");
        DiskReservation r;
        check(c.reserve(f.per, 0, 64, r, why), "pin: the write fits once the unpinned ones go");
        check(fs::exists(f.p1) && !fs::exists(f.p2) && !fs::exists(f.p3),
              "pin: the pinned root stayed, the unpinned ones went");
        r.held = false;
    }
    {
        // retirement respects the same protections
        const fs::path d = dir("quota-retire");
        const Fixtures f = fixtures(d, why, false);
        DiskCache c(opts(d, 256u << 20));
        check(open(c, why), "retire: the cache opens");
        c.guard(f.s1);
        check(c.retire_superseded(tokens_of(Spec{100, 1, {}, true, false, false, 0, 1, false}), {}, true) == 0,
              "retire: the guarded donor is never retired");
        check(fs::exists(f.p1), "retire: its file stays");
        c.unguard(f.s1);
        check(c.retire_superseded(tokens_of(Spec{100, 1, {}, true, false, false, 0, 1, false}), {}, true) == 1,
              "retire: once released it retires");
        check(!fs::exists(f.p1), "retire: its file goes");
        check(c.retire_superseded(tokens_of(Spec{100, 4, {}, true, false, false, 0, 9, false}), {}, true) == 0,
              "retire: an unrelated conversation retires nothing");
    }
}

// ============ the volume's free space, the index cap and the entry count ============
// One folder per scenario: each block parks its own fixture generation so it starts from a known index.
void test_space_index_and_count() {
    std::string why;
    const Spec s{100, 1, {}, true, false, false, 0, 1, false};
    {
        const fs::path d = dir("space-ok");
        DiskCacheOptions o = opts(d, 256u << 20, 4u << 20, 0, 4096u << 20);
        o.free_space = [](uint64_t& avail) { avail = 3000u << 20; return true; };
        DiskCache c(o);
        check(open(c, why), "space: open");
        Parked p;
        check(park(c, s, why, &p), "space: a write the volume can take");
    }
    const fs::path full = dir("space-floor");
    {
        DiskCacheOptions o = opts(full, 256u << 20, 4u << 20, 0, 4096u << 20);
        o.free_space = [](uint64_t& avail) { avail = 3000u << 20; return true; };
        DiskCache c(o);
        check(open(c, why), "space: the folder is prepared with one generation");
        Parked p;
        check(park(c, s, why, &p), "space: park the fixture");
    }
    {
        DiskCacheOptions o = opts(full, 256u << 20, 4u << 20, 0, 4096u << 20);
        o.free_space = [](uint64_t& avail) { avail = 1u << 20; return true; };
        DiskCache c(o);
        check(open(c, why), "space: reopen with a full volume");
        DiskReservation r;
        check(!c.reserve(64u << 20, 0, 64, r, why) && is_refused(r.refusal, "free-space"),
              "space: the volume's own free space refuses");
        check(why.find("floor") != std::string::npos, "space: the refusal names the floor");
        check(c.reserved() == 0 && c.entries() == 1, "space: nothing was reserved or evicted");
    }
    {
        DiskCacheOptions o = opts(full, 256u << 20, 4u << 20, 0, 4096u << 20);
        o.free_space = [](uint64_t&) { return false; };
        DiskCache c(o);
        check(open(c, why), "space: reopen with an unreadable volume");
        DiskReservation r;
        check(!c.reserve(1024, 0, 64, r, why) && is_refused(r.refusal, "io"), "space: an unreadable volume refuses");
    }
    const fs::path idx = dir("index-cap");
    {
        DiskCache c(opts(idx, 256u << 20));
        check(open(c, why), "index: the folder is prepared with one generation");
        Parked p;
        check(park(c, s, why, &p), "index: park the fixture");
    }
    {
        // the cap is the index's own bound: an entry that would take it past the cap evicts an eligible
        // generation, and with every entry protected the same write is refused with "index"
        DiskCache c(opts(idx, 256u << 20, 4u << 20));
        check(open(c, why), "index: open");
        check(c.entries() == 1, "index: the earlier fixture is indexed");
        const uint64_t first = c.best(prompt_of(s), {}, true).gen->serial;
        c.guard(first);
        DiskReservation r;
        check(!c.reserve(1u << 20, 0, (4u << 20) + 1, r, why) && is_refused(r.refusal, "index"),
              "index: over the cap with nothing eligible refuses");
        c.unguard(first);
        DiskReservation r2;
        check(c.reserve(1u << 20, 0, 4u << 20, r2, why) && r2.evicted == 1,
              "index: over the cap evicts an eligible generation");
        check(c.index_bytes() == 0, "index: the evicted entry's bytes came back");
        c.release(r2);
    }
    const fs::path cnt = dir("count-cap");
    {
        DiskCache c(opts(cnt, 256u << 20));
        check(open(c, why), "count: the folder is prepared with one generation");
        Parked p;
        check(park(c, s, why, &p), "count: park the fixture");
    }
    {
        DiskCache c(opts(cnt, 256u << 20, 4u << 20, 1));
        check(open(c, why), "count: open with one entry of room");
        const uint64_t first = c.best(prompt_of(s), {}, true).gen->serial;
        c.guard(first);
        DiskReservation r;
        check(!c.reserve(1024, 0, 64, r, why) && is_refused(r.refusal, "count"),
              "count: the count bound refuses with the entry protected");
        c.unguard(first);
        DiskReservation r2;
        check(c.reserve(1024, 0, 64, r2, why) && r2.evicted == 1, "count: the bound evicts an eligible entry");
        c.release(r2);
    }
}

// ============ 6.3: a failed write never publishes; the folder flush after the rename does ============
void test_publication_and_faults() {
    const fs::path d = dir("publish");
    std::string why;
    const auto files_of = [&](const fs::path& p) {
        size_t n = 0;
        for (const auto& e : fs::directory_iterator(p))
            if (e.path().filename().string() != "owner.lock") ++n;
        return n;
    };
    Parked pending, crash;
    // the writer injects its "write" fault when a full block reaches the OS, so the fixture is block-sized
    const size_t kBig = 20u << 20;
    const Spec s{100, 1, {}, true, false, false, 0, 1, false, kBig};
    {
        DiskCache c(opts(d, 256u << 20));
        check(open(c, why), "publish: open");
        uint64_t exact = 0;
        {
        std::vector<std::vector<uint8_t>> data;
        const SessionManifestV2 m = build(s, data);
        check(session_file_v2_size(m, exact, why), "publish: the planned size is known");
        check(exact > (uint64_t) kBig, "publish: the planned size fills a writer block");
    }
    // ENOSPC at the first block: the reservation goes back, the folder keeps only the lock
    SessionWriteOptions wo;
    wo.fault = [](const char* step) { return std::strcmp(step, "write") == 0 ? ENOSPC : 0; };
    check(!park(c, s, why, nullptr, wo), "publish: ENOSPC fails the write");
    check(c.entries() == 0 && c.used() == 0 && c.reserved() == 0, "publish: the quota is back after ENOSPC");
    check(files_of(d) == 0, "publish: a failed write leaves no file of ours");
    wo.fault = [](const char* step) { return std::strcmp(step, "file_flush") == 0 ? EIO : 0; };
    check(!park(c, Spec{100, 2, {}, true, false, false, 0, 2, false, kBig}, why, nullptr, wo), "publish: the flush fails");
    check(c.entries() == 0 && c.reserved() == 0 && files_of(d) == 0, "publish: a flush failure publishes nothing");
    wo.fault = [](const char* step) { return std::strcmp(step, "rename") == 0 ? ENOSPC : 0; };
    check(!park(c, Spec{100, 3, {}, true, false, false, 0, 3, false, kBig}, why, nullptr, wo), "publish: the rename fails");
    check(c.entries() == 0 && c.reserved() == 0 && files_of(d) == 0, "publish: a rename failure publishes nothing");
    // the folder flush AFTER the rename: the file is at its name, so the generation IS published, marked
    // EINVAL is lane 1's "this filesystem cannot flush a folder" and succeeds; EIO is the real failure
    wo.fault = [](const char* step) { return std::strcmp(step, "dir_flush") == 0 ? EIO : 0; };
    check(park(c, Spec{100, 4, {}, true, false, false, 0, 4, false, kBig}, why, &pending, wo),
          "publish: the folder-flush failure publishes");
    const DiskGeneration* g = c.find(pending.serial);
    check(g != nullptr && g->dir_flush_pending, "publish: the pending folder flush is recorded");
    check(fs::exists(pending.path) && c.entries() == 1 && c.used() == pending.bytes,
          "publish: the published file is charged once");
    check(files_of(d) == 1, "publish: only the published file is in the folder");
    // a crash between the rename and the index: the file is on the volume, the index does not know it
    check(park(c, Spec{100, 5, {}, true, false, false, 0, 5, false, kBig}, why, &crash, {}, false),
          "crash: written, not indexed");
    check(c.entries() == 1 && c.used() == pending.bytes, "crash: the index is untouched");
    check(fs::exists(crash.path), "crash: the file is on the volume");
    // an interrupted publication's temporary and an orphan sidecar are the folder's own trash
    std::ofstream(d / ".conv-999999.sess.tmp") << "half a file";
    std::ofstream(d / "ring-999998.dring") << "half a pair";
    }   // c.~DiskCache releases the owner lock: the restart below opens the same folder
    {
        DiskCache r(opts(d, 256u << 20));
        check(open(r, why), "crash: the restart opens");
        const DiskCacheInventory& inv = r.inventory();
        check(inv.generations == 2, "crash: the restart indexes both committed generations");
        check(inv.orphan_temps == 1 && !fs::exists(d / ".conv-999999.sess.tmp"),
              "crash: the interrupted publication's temporary is reconciled");
        check(inv.orphan_sidecars == 1 && !fs::exists(d / "ring-999998.dring"), "crash: the orphan sidecar is reconciled");
        check(r.used() == pending.bytes + crash.bytes, "crash: the restart charges exactly the committed files");
        // the folder flush is a runtime fact, not a durable one: the restarted file is committed and clean
        check(r.find(pending.serial) != nullptr && !r.find(pending.serial)->dir_flush_pending,
              "crash: the folder-flush marker does not survive the restart");
        check(r.best(prompt_of(Spec{100, 4, {}, true, false, false, 0, 4, false, kBig}), {}, true).gen != nullptr,
              "crash: the restarted index answers lookups");
    }
    // an eviction whose removal fails refuses the write and keeps the index whole
    DiskCacheOptions fo = opts(d, pending.bytes);   // room for exactly one generation
    fo.fault = [](const char* step) { return std::strcmp(step, "remove") == 0 ? EACCES : 0; };
    DiskCache f(fo);
    check(open(f, why), "evict-fault: the cache opens");
    check(f.entries() == 2, "evict-fault: two generations indexed");
    DiskReservation res;
    check(!f.reserve(pending.bytes, 0, 64, res, why) && is_refused(res.refusal, "io"),
          "evict-fault: a removal that fails refuses the write");
    check(f.entries() == 2 && fs::exists(crash.path) && fs::exists(pending.path),
          "evict-fault: nothing on disk changed");
    check(f.reserved() == 0, "evict-fault: nothing is held");
}

// ============ 6.4: the restart inventory, the tie, corrupt and foreign files ============
void test_inventory_and_tie() {
    const fs::path d = dir("tie");
    std::error_code ec;
    fs::create_directories(d, ec);
    std::string why;
    // two committed files with the SAME tokens and pictures, from an engine that died between them
    const Spec s{100, 1, {}, true, false, false, 0, 1, false};
    for (int i = 0; i < 2; ++i) {
        std::vector<std::vector<uint8_t>> data;
        SessionManifestV2 m = build(Spec{100, 1, {}, true, false, false, 0, uint64_t(i == 0 ? 5 : 9), false}, data);
        size_t bytes = 0;
        const std::string path = (d / ("conv-" + std::to_string(10 + i) + ".sess")).string();
        check(session_file_write_v2(path, kId, m, sources_of(m, data), bytes, why), "tie: write the fixture file");
    }
    std::ofstream(d / "conv-77.sess") << "not a session file at all";
    {
        std::vector<std::vector<uint8_t>> data;
        const SessionManifestV2 m = build(Spec{100, 2, {}, true, false, false, 0, 1, false}, data);
        size_t bytes = 0;
        check(session_file_write_v2((d / "conv-78.sess").string(), kOther, m, sources_of(m, data), bytes, why),
              "inventory: write a file from another engine");
    }
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "inventory: open over the folder");
    const DiskCacheInventory& inv = c.inventory();
    check(inv.generations == 2, "inventory: only the committed generations are indexed");
    check(inv.corrupt == 1, "inventory: the corrupt file of ours is counted");
    check(inv.foreign == 1, "inventory: the foreign file is counted");
    check(!fs::exists(d / "conv-77.sess") && !fs::exists(d / "conv-78.sess"),
          "inventory: unpublishable files of this namespace are removed");
    check(c.stats().incompatible == 1 && c.stats().corrupt == 1, "inventory: both are reported");
    check(c.entries() == 2, "inventory: the index holds the two usable generations");
    check(c.best(prompt_of(s), {}, true).gen->serial == 11, "tie: the most recently used generation wins");
    check(c.parked_prefix_tokens(tokens_of(s), {}, true) == 100, "inventory: the parked prefix is known");
    check(c.find(10) != nullptr && c.find(11) != nullptr, "inventory: both serials are findable");
    check(c.used() > 0 && c.index_bytes() > 0, "inventory: the restart priced what it indexed");
    // a folder of only trash is a usable empty cache
    DiskCache e(opts(dir("empty"), 256u << 20));
    check(open(e, why), "inventory: an absent folder is created");
    check(e.entries() == 0 && e.used() == 0, "inventory: nothing to index");
    check(fs::is_directory(dir("empty")), "inventory: the tier's folder exists");
}

// ============ the pair sidecars: the capture bound, the reclaim, the restart ============
void test_sidecars() {
    const fs::path d = dir("sidecar");
    std::string why;
    {
        DiskCache c(opts(d, 256u << 20));
        check(open(c, why), "sidecar: open");
        check(c.can_capture_sidecar(1u << 20, why), "sidecar: a capture the budget can take");
        note_sidecar_file(c, 7, 4096);
        note_sidecar_file(c, 8, 4096);
        uint64_t sz = 0;
        check(c.sidecar_bytes(7, sz) && sz == 4096, "sidecar: the capture is booked with its bytes");
        check(!c.sidecar_bytes(9, sz), "sidecar: an unknown id says so");
        // a paired generation advertises its sidecar; the unreferenced captures go, its pair stays
        const Spec paired{100, 1, {}, true, true, true, 1u << 13, 1, false};
        Parked p;
        check(park(c, paired, why, &p), "sidecar: park a paired generation");
        note_sidecar_file(c, 0xC0FFEE, 1u << 13);
        uint64_t freed = 0;
        check(c.reclaim_sidecars([](uint64_t) { return false; }, freed) == 2 && freed == 8192,
              "sidecar: the unreferenced captures go with their bytes");
        check(!fs::exists(c.sidecar_path(7)) && !fs::exists(c.sidecar_path(8)), "sidecar: their files are removed");
        check(fs::exists(c.sidecar_path(0xC0FFEE)), "sidecar: a published generation keeps its pair");
        const DiskGeneration* g = c.find(p.serial);
        check(g != nullptr && g->ring_ids.size() == 1 && g->ring_ids[0] == 0xC0FFEE, "sidecar: the index names the pair");
        check(g->pair_prefix == 100 && g->anchor == 100 && g->tail_draft, "sidecar: the generation advertises its draft");
        note_sidecar_file(c, 11, 2048);
        check(c.reclaim_sidecars([](uint64_t id) { return id == 11; }, freed) == 0 && fs::exists(c.sidecar_path(11)),
              "sidecar: a live checkpoint's reference keeps the file");
        check(c.reclaim_sidecars([](uint64_t) { return false; }, freed) == 1 && !fs::exists(c.sidecar_path(11)),
              "sidecar: with no reference at all it goes");
        check(fs::exists(c.sidecar_path(0xC0FFEE)), "sidecar: the advertised pair survives every reclaim");
    }   // c releases the folder's lock
    std::ofstream(d / "ring-12345.dring") << "a capture no generation advertises";
    {
        // the budget prices the captures too, and the restart reconciles what no generation advertises
        DiskCache small(opts(d, 16u << 10));
        check(open(small, why), "sidecar: the small cache opens with the captures");
        check(small.inventory().sidecars == 2 && small.inventory().orphan_sidecars == 1 &&
                  fs::exists(small.sidecar_path(0xC0FFEE)) && !fs::exists(small.sidecar_path(12345)),
              "sidecar: the restart keeps the advertised pair and reconciles the rest");
        check(small.inventory().sidecar_bytes == (1u << 13), "sidecar: only the referenced pair is charged");
        check(!small.can_capture_sidecar(16u << 10, why) && why.find("no room") != std::string::npos,
              "sidecar: a capture over the budget is refused at the capture");
        check(!fs::exists(small.sidecar_path(2)), "sidecar: the refused capture wrote nothing");
    }
}

// ============ the reported counters and the index's own bound ============
void test_stats_and_index_cost() {
    const fs::path d = dir("stats");
    std::string why;
    DiskGeneration g;
    check(disk_generation_index_bytes(g) > 0, "stats: an empty entry has a cost");
    g.tokens.assign(1000, 1);
    g.images.assign(3, {1, 2});
    g.ring_ids.assign(2, 7);
    g.path = "conv-1.sess";
    const uint64_t with = disk_generation_index_bytes(g);
    // the checkpoint list the lookup walks is index memory too: exactly its own words, nothing else
    g.ckpt_prefixes = {10, 20, 30};
    check(disk_generation_index_bytes(g) == with + 3ull * sizeof(int64_t),
          "stats: a generation's checkpoint list is priced in the index");
    g.ckpt_prefixes.clear();
    g.tokens.assign(2000, 1);
    check(disk_generation_index_bytes(g) > with, "stats: the index cost follows the metadata it holds");
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "stats: open");
    Parked p;
    check(park(c, Spec{100, 1, {}, true, false, false, 0, 1, false}, why, &p), "stats: park");
    check(c.stats().parks == 1 && c.stats().last_serial == p.serial, "stats: the park is counted");
    check(c.index_bytes() == disk_generation_index_bytes(*c.find(p.serial)), "stats: the index holds the entry's bytes");
    check(c.find(p.serial)->ckpt_prefixes == std::vector<int64_t>({50, 100}),
          "stats: a published generation indexes every checkpoint it carries");
    check(c.stats().index_high >= c.index_bytes(), "stats: the index high-water mark");
    check(c.budget() == 256u << 20 && c.enabled(), "stats: the budget");
    c.set_io_mode(false);
    check(!c.stats().direct_io, "stats: the transfer mode is reported");
    DiskCache off(opts(d, 0));
    check(!off.enabled(), "stats: a zero budget is off");
    check(std::strcmp(disk_refusal_name(DiskRefusal::quota), "quota") == 0 &&
              std::strcmp(disk_refusal_name(DiskRefusal::space), "free-space") == 0 &&
              std::strcmp(disk_refusal_name(DiskRefusal::index), "index") == 0 &&
              std::strcmp(disk_refusal_name(DiskRefusal::count), "count") == 0 &&
              std::strcmp(disk_refusal_name(DiskRefusal::protected_), "protected") == 0 &&
              std::strcmp(disk_refusal_name(DiskRefusal::io), "io") == 0,
          "stats: the refusal codes are the reported words");
}

// ============ 6.4: the whole index rebuilt, lookups and retirement after a restart ============
void test_restart_round_trip() {
    const fs::path d = dir("roundtrip");
    std::string why;
    const Spec a{100, 1, {{10, 0x1111ull}}, true, true, true, 1u << 13, 1, false};
    const Spec b{200, 2, {{10, 0x1111ull}}, false, false, false, 0, 2, false};   // its own conversation, not a's tail
    uint64_t used = 0;
    {
        DiskCache c(opts(d, 256u << 20));
        check(open(c, why), "roundtrip: open");
        Parked pa, pb;
        check(park(c, a, why, &pa), "roundtrip: park the paired generation");
        note_sidecar_file(c, 0xC0FFEE, 1u << 13);
        check(park(c, b, why, &pb), "roundtrip: park the second");
        used = c.used();
        check(c.entries() == 2, "roundtrip: two generations");
    }
    DiskCache r(opts(d, 256u << 20));
    check(open(r, why), "roundtrip: the restart opens");
    check(r.entries() == 2 && r.used() == used, "roundtrip: the index is rebuilt with the same bytes");
    check(r.inventory().sidecars == 1 && r.inventory().sidecar_bytes == (1u << 13) && r.inventory().orphan_sidecars == 0,
          "roundtrip: the referenced pair survives the restart");
    const DiskGeneration* g = r.best(prompt_of(a), {{10, 0x1111ull}}, true).gen;
    check(g != nullptr && g->pair_prefix == 100 && g->anchor == 100, "roundtrip: the advertised pair survived");
    check(r.best(prompt_of(b), {{10, 0x1111ull}}, false).gen != nullptr, "roundtrip: the cvec is restored per generation");
    check(r.best(prompt_of(b), {{10, 0x1111ull}}, true).gen == nullptr, "roundtrip: a cvec mismatch is no match");
    const std::string retired = r.best(prompt_of(b), {{10, 0x1111ull}}, false).gen->path;
    check(r.retire_superseded(tokens_of(b), {{10, 0x1111ull}}, false) == 1, "roundtrip: retirement works after a restart");
    check(!fs::exists(retired), "roundtrip: the retired file is gone");
    check(r.used() < used, "roundtrip: its bytes came back to the quota");
}

// The page-cache release (--conversation-cache-evict-page-cache's file-level leg): a park write and a restore
// read hand the file's cached pages back to the kernel after their flush, and the file's bytes are untouched.
void test_page_cache_release() {
    const fs::path d = dir("pagecache");
    std::string why;
    const Spec a{100, 1, {}, true, false, false, 0, 1, false};
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "pages: the tier opens");
    std::vector<std::vector<uint8_t>> data;
    const SessionManifestV2 m = build(a, data);
    uint64_t exact = 0;
    check(session_file_v2_size(m, exact, why), "pages: the exact size is priced");
    DiskGeneration meta;
    meta.tokens = tokens_of(a); meta.images = a.images; meta.cvec = a.cvec; meta.bytes = exact;
    DiskReservation res;
    check(c.reserve(exact, 0, disk_generation_index_bytes(meta), res, why), "pages: the write is reserved");
    SessionWriteOptions wo;
    wo.evict_page_cache = true;
    SessionStatus st;
    size_t bytes = 0;
    check(session_file_write_v2(res.path, kId, m, sources_of(m, data), bytes, why, wo, &st),
          "pages: the park write lands with the release asked");
#ifndef _WIN32
    check(st.pages_released, "pages: the write released the file's cached pages (fadvise DONTNEED after the flush)");
#else
    check(!st.pages_released, "pages: no release is claimed where posix_fadvise has no home");
#endif
    check(c.publish(res, std::move(meta), false, why), "pages: the generation publishes");
    // A write that does not ask for the release never claims one
    const Spec b{140, 1, {}, true, false, false, 0, 1, false};
    Parked pb;
    check(park(c, b, why, &pb), "pages: a plain park (no release asked)");
    SessionV2Requirement want;
    want.check_layout = false;
    SessionReadV2Limits lim;
    lim.evict_page_cache = true;
    SessionManifestV2 got;
    size_t rb = 0;
    SessionStatus rst;
    check(session_file_read_v2(pb.path, kId, want, got, rb, why, lim, nullptr, &rst),
          "pages: the published generation reads back");
#ifndef _WIN32
    check(rst.pages_released, "pages: the read released the file's cached pages");
#endif
    SessionManifestV2 again;
    size_t ab = 0;
    std::string e2;
    check(session_file_read_v2(pb.path, kId, want, again, ab, e2, {}, nullptr, nullptr) && rb == ab,
          "pages: the file's bytes are unchanged after the release");
}

// ============ best(): the deepest strictly eligible prefix - the full generation, or ANY checkpoint of it ========
// What the lookup answers with is the prefix a restore can mount at, so these are the engine's own shapes: a prompt
// inside a longer published generation, an OLDER checkpoint under a deeper one (paired or not), a prompt that ends
// exactly at a checkpoint, and the two ways a prompt can stop matching a generation's tokens.
void test_best_checkpoint_prefixes() {
    const fs::path d = dir("bestckpt");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "bestckpt: open");
    // 1000 tokens, checkpoints at 200, 500 and 800; the PAIR (a legal capture, taken AT its own prefix) sits at
    // 500.  So anchor = 800 and pair_prefix = 500: the paired checkpoint is not the deepest one, and the deepest
    // one carries no pair - neither scalar alone says what a prompt of 600 tokens should mount.
    const Spec a{1000, 11, {}, true, true, false, 1u << 13, 1, false, 0, {200, 500, 800}, {1}};
    Parked pa;
    check(park(c, a, why, &pa), "bestckpt: publish the three checkpoints");
    const DiskGeneration* g = c.find(pa.serial);
    check(g != nullptr && g->anchor == 800 && g->pair_prefix == 500, "bestckpt: the deepest scalars are as advertised");
    check(g != nullptr && g->ckpt_prefixes == std::vector<int64_t>({200, 500, 800}),
          "bestckpt: every real checkpoint is indexed, deepest last");
    const std::vector<int32_t> toks = tokens_of(a);
    const auto prompt_n = [&](int64_t n) { return std::vector<int32_t>(toks.begin(), toks.begin() + (size_t) n); };

    // the prompt is INSIDE the generation, past the paired checkpoint: 500 mounts, not the deeper, unpaired 800
    const DiskBestMatch m600 = c.best(prompt_n(600), {}, true);
    check(m600.gen != nullptr && m600.selected == 500 && m600.gen->serial == pa.serial,
          "bestckpt: the deepest ELIGIBLE checkpoint wins over a deeper one");
    // past every checkpoint: the whole generation resumes, exactly as it always did
    check(c.best(prompt_n(1001), {}, true).selected == 1000, "bestckpt: a longer prompt resumes the full generation");
    // a prompt that ends exactly AT a checkpoint: that checkpoint leaves nothing to read, so the one below it mounts
    check(c.best(prompt_n(500), {}, true).selected == 200, "bestckpt: a prompt ending at a checkpoint mounts the one below");
    check(c.best(prompt_n(200), {}, true).gen == nullptr, "bestckpt: a prompt at the shallowest checkpoint is no resume");
    check(c.best(prompt_n(199), {}, true).gen == nullptr, "bestckpt: a prompt below every checkpoint is no resume");
    // tokens decide the depth: a prompt that diverges ABOVE a checkpoint still mounts it, one that diverges INSIDE
    // it mounts nothing (the same rule the full-length lookup always had, now per prefix)
    std::vector<int32_t> other = prompt_n(600);
    other[300] = 7;
    check(c.best(other, {}, true).selected == 200, "bestckpt: a prompt diverging above a checkpoint still mounts it");
    other[100] = 7;
    check(c.best(other, {}, true).gen == nullptr, "bestckpt: a prompt diverging inside a checkpoint is no resume");
    // the cvec is part of the match at any depth
    check(c.best(prompt_n(600), {}, !a.cvec).gen == nullptr, "bestckpt: the cvec must match at a checkpoint too");
    // a lookup never stamps: reading an entry does not move it in the tier's own LRU
    const uint64_t used_before = c.find(pa.serial)->used;
    check(c.best(prompt_n(600), {}, true).selected == 500, "bestckpt: the answer is stable across lookups");
    check(c.find(pa.serial)->used == used_before, "bestckpt: a lookup does not restamp the entry");
}

// ============ an OLDER paired checkpoint, under a deeper pair (anchor != pair_prefix) ============
// The pair is a fact of the checkpoint a restore mounts, never of the deepest pair the generation happens to
// advertise: here the pair at 500 is the one the prompt mounts, while pair_prefix points at 800.
void test_best_older_paired_checkpoint() {
    const fs::path d = dir("bestpair");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "bestpair: open");
    const Spec s{1000, 12, {}, true, true, false, 1u << 13, 1, false, 0, {200, 500, 800}, {1, 2}};
    Parked p;
    check(park(c, s, why, &p), "bestpair: publish two paired checkpoints");
    const DiskGeneration* g = c.find(p.serial);
    check(g != nullptr && g->anchor == 800 && g->pair_prefix == 800, "bestpair: the deepest pair is the deeper one");
    check(g != nullptr && g->ring_ids.size() == 2, "bestpair: both pairs are indexed");
    const std::vector<int32_t> toks = tokens_of(s);
    const std::vector<int32_t> prompt(toks.begin(), toks.begin() + 600);
    check(c.best(prompt, {}, true).selected == 500, "bestpair: the prompt mounts the older checkpoint, pair and all");
}

// ============ the deep prompt inside a longer generation (what the two deepest scalars could not reach) ============
// 16148 published tokens whose deepest checkpoint sits at 16015, and a prompt of 16133: 16015 is the deepest thing
// mountable, and it is BOTH the deepest checkpoint and the paired one (anchor == pair_prefix: the pair must not be
// lost to the tie).  Before the checkpoint list existed, this prompt - 15 tokens short of its own file - read all
// 16133 of itself again.
void test_best_deep_prompt_inside_generation() {
    const fs::path d = dir("bestdeep");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "bestdeep: open");
    const Spec t3{16148, 13, {}, true, true, true, 1u << 13, 1, false, 0, {200, 16015}, {1}};
    Parked p;
    check(park(c, t3, why, &p), "bestdeep: publish 16148 tokens with a paired checkpoint at 16015");
    const DiskGeneration* g = c.find(p.serial);
    check(g != nullptr && g->anchor == 16015 && g->pair_prefix == 16015,
          "bestdeep: anchor and pair_prefix are the same checkpoint");
    const std::vector<int32_t> toks = tokens_of(t3);
    const std::vector<int32_t> prompt(toks.begin(), toks.begin() + 16133);
    check(c.best(prompt, {}, true).selected == 16015, "bestdeep: the prompt inside its file mounts the paired 16015");
    check(c.best(toks, {}, true).selected == 16015, "bestdeep: a prompt of the file's own length mounts it too");
    std::vector<int32_t> longer = toks;
    longer.push_back(999999);
    check(c.best(longer, {}, true).selected == 16148, "bestdeep: past the file's end the full length answers");
}

// ============ the picture horizon: a checkpoint is judged by the pictures below IT ============
void test_best_image_horizon() {
    const fs::path d = dir("bestimg");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "bestimg: open");
    // (a) the generation's only picture sits ABOVE its checkpoints: it is no part of a mount below it
    const Spec above{400, 14, {{300, 0x1111ull}}, true, false, false, 0, 1, false, 0, {100, 200}};
    Parked pa;
    check(park(c, above, why, &pa), "bestimg: publish the picture above the checkpoints");
    std::vector<int32_t> p250 = tokens_of(above);
    p250.resize(250);
    check(c.best(p250, {}, true).selected == 200, "bestimg: a checkpoint under the picture ignores it");
    // the FULL length demands its picture; a prompt that carries a re-encoded one falls back BELOW it (#2228)
    std::vector<int32_t> p401 = prompt_of(above);
    check(c.best(p401, {{300, 0x1111ull}}, true).selected == 400, "bestimg: the same picture makes the full length match");
    check(c.best(p401, {{300, 0x2222ull}}, true).selected == 200,
          "bestimg: a re-encoded picture costs only the depth above the checkpoint");
    // (b) a picture BELOW a checkpoint is part of that checkpoint's own match: lost, it takes the mount with it
    const Spec below{400, 15, {{50, 0x1111ull}}, true, false, false, 0, 1, false, 0, {100, 200}};
    Parked pb;
    check(park(c, below, why, &pb), "bestimg: publish the picture below the checkpoints");
    std::vector<int32_t> q250 = tokens_of(below);
    q250.resize(250);
    check(c.best(q250, {{50, 0x1111ull}}, true).selected == 200, "bestimg: the picture below the prefix matches");
    check(c.best(q250, {}, true).gen == nullptr, "bestimg: a picture that vanished takes the checkpoints below it too");
}

// ============ the tie: depth first, and only then the use stamp ============
void test_best_tie_and_depth() {
    const fs::path d = dir("besttie");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "besttie: open");
    // two generations over the SAME tokens (one conversation, published twice by different engines' turns), one
    // with its deepest checkpoint at 500 and one at 300
    const Spec deep{1000, 16, {}, true, false, false, 0, 1, false, 0, {300, 500}};
    const Spec shallow{1000, 16, {}, true, false, false, 0, 1, false, 0, {300}};
    Parked p1, p2;
    check(park(c, deep, why, &p1), "besttie: publish the deeper checkpoint");
    check(park(c, shallow, why, &p2), "besttie: publish the shallower one over the same tokens");
    std::vector<int32_t> prompt = tokens_of(deep);
    prompt.resize(600);
    check(c.best(prompt, {}, true).selected == 500, "besttie: the deeper checkpoint wins over a shallower one");
    // and the stamp decides only a genuine tie: with both generations answering at 300, the one this request
    // mounted last is the one that answers - whichever of them was published first
    prompt.resize(350);
    check(c.best(prompt, {}, true).selected == 300, "besttie: both generations answer at the same depth");
    c.use(p2.serial);
    check(c.best(prompt, {}, true).gen->serial == p2.serial, "besttie: the most recently used answers the tie");
    c.use(p1.serial);
    check(c.best(prompt, {}, true).gen->serial == p1.serial, "besttie: and the stamp decides, not the publish order");
}

// ============ the restart rebuilds exactly what the publish wrote ============
// The runtime publish fills the candidate list from the manifest's metas; the restart inventory reads them back off
// the file.  A generation whose two paths disagree would mount a different prefix after a restart, so the tier's
// own answers are compared across it: the list, the scalars and the selection at three depths.
void test_best_survives_the_restart() {
    const fs::path d = dir("bestscan");
    std::string why;
    uint64_t serial = 0;
    std::vector<int64_t> prefixes;
    {
        DiskCache c(opts(d, 256u << 20));
        check(open(c, why), "bestscan: open");
        const Spec s{1000, 17, {}, true, true, false, 1u << 13, 3, false, 0, {200, 500, 800}, {1}};
        Parked p;
        check(park(c, s, why, &p), "bestscan: publish");
        serial = p.serial;
        prefixes = c.find(p.serial)->ckpt_prefixes;
        check(prefixes == std::vector<int64_t>({200, 500, 800}), "bestscan: the publish indexed the list");
        const std::vector<int32_t> all_toks = tokens_of(s);
        const std::vector<int32_t> t600(all_toks.begin(), all_toks.begin() + 600);
        check(c.best(t600, {}, true).selected == 500,
              "bestscan: the fresh index answers at 500");
    }
    DiskCache r(opts(d, 256u << 20));
    check(open(r, why), "bestscan: the restart opens");
    const DiskGeneration* g = r.find(serial);
    check(g != nullptr && g->ckpt_prefixes == prefixes, "bestscan: the scan rebuilt the same checkpoint list");
    check(g != nullptr && g->anchor == 800 && g->pair_prefix == 500, "bestscan: and the same deepest scalars");
    const std::vector<int32_t> toks = tokens_of(Spec{1000, 17, {}, true, true, false, 1u << 13, 3, false, 0,
                                                    {200, 500, 800}, {1}});
    check(r.best(std::vector<int32_t>(toks.begin(), toks.begin() + 600), {}, true).selected == 500,
          "bestscan: the restarted index answers the same at 500");
    check(r.best(std::vector<int32_t>(toks.begin(), toks.begin() + 400), {}, true).selected == 200,
          "bestscan: ...at 200...");
    check(r.best(std::vector<int32_t>(toks.begin(), toks.begin() + 1001), {}, true).selected == 1000,
          "bestscan: ...and at the full length");
}

// ============ the region clip a prefix mount performs, per block ============
// The restore walks a region in blocks and keeps each block's leading bytes at the mounted prefix; this is that
// arithmetic, exercised over every shape the sink's blocks take: a block wholly inside, one that straddles the
// boundary, the ones past it, an empty part, and a block larger than the whole prefix.
void test_prefix_clip_blocks() {
    const uint64_t upto = 1000;   // the part's bytes below the mounted prefix
    check(disk_prefix_clip(upto, 0, 4096) == 1000, "clip: a block wider than the prefix keeps the prefix");
    check(disk_prefix_clip(upto, 0, 1000) == 1000, "clip: a block exactly the prefix keeps all of it");
    check(disk_prefix_clip(upto, 0, 100) == 100, "clip: a block wholly inside keeps all of it");
    check(disk_prefix_clip(upto, 900, 100) == 100, "clip: a block ending exactly at the prefix keeps all of it");
    check(disk_prefix_clip(upto, 900, 200) == 100, "clip: a block straddling the boundary keeps the leading part");
    check(disk_prefix_clip(upto, 1000, 100) == 0, "clip: a block starting AT the prefix is dropped");
    check(disk_prefix_clip(upto, 4096, 100) == 0, "clip: a block past the prefix is dropped");
    check(disk_prefix_clip(0, 0, 4096) == 0, "clip: a part with no cells below the prefix is all dropped");
    // the whole region: the blocks of a full-T region add up to exactly the prefix's bytes, once
    for (const uint64_t block : {1u << 10, 1u << 12, 1u << 20, 997u}) {
        uint64_t kept = 0, off = 0;
        const uint64_t region = 64u << 20;
        while (off < region) {
            const size_t n = (size_t) std::min<uint64_t>(block, region - off);
            kept += disk_prefix_clip(upto, off, n);
            off += n;
        }
        check(kept == upto, "clip: every block layout lands the prefix's bytes exactly once");
    }
}

// ============ the opt-in lookup trace (STRATA_DISK_BEST_TRACE): off by default, one line per candidate ========
// best() is the DISK restore path's lookup, so a trace here is the only place a production app's rejected
// generations can be seen (the live path never calls best()).  The DEFAULT PATH MUST NOT CHANGE: with the knob
// unset, every answer below is the same as before the trace existed, and nothing is written.  With it armed,
// best() prints one stderr line per candidate generation: T, n, shared, K with both token ids at K, and the bound
// that rejected the candidate (p>=n / p>shared / p>T / image) - without the bound the trace cannot separate
// "anchor too long" from "divergence below", which is the whole question it exists to answer.
namespace {
// everything `f` writes to stderr, captured through a real redirect (the trace is a plain stdio fprintf)
std::string capture_stderr(const std::function<void()>& f, const fs::path& path) {
    std::fflush(nullptr);
#ifndef _WIN32
    const int saved = ::dup(2);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    check(saved >= 0 && fd >= 0, "trace: stderr can be redirected");
    ::dup2(fd, 2);
    f();
    std::fflush(nullptr);
    ::dup2(saved, 2);
    ::close(fd);
    ::close(saved);
#else
    f();
#endif
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
size_t count_lines(const std::string& s, const char* needle) {
    size_t n = 0, at = 0;
    while ((at = s.find(needle, at)) != std::string::npos) { ++n; at += std::strlen(needle); }
    return n;
}
}   // namespace

void test_best_trace() {
    const fs::path d = dir("besttrace");
    const fs::path cap = g_tmp / "trace.stderr";
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "trace: open");
    // The anchor shape the production evidence is about: 1000 tokens published, checkpoints at 500 and 1000, and a
    // next prompt SHORTER than T (739 tokens) that diverges in its body at 700.  Full length fails p>=n; the 500
    // checkpoint is a genuine prefix and answers.
    const Spec a{1000, 21, {}, true, false, false, 0, 1, false, 0, {500, 1000}};
    Parked pa;
    check(park(c, a, why, &pa), "trace: publish 1000 tokens with checkpoints at 500 and 1000");
    const std::vector<int32_t> toks = tokens_of(a);
    std::vector<int32_t> short_prompt(toks.begin(), toks.begin() + 739);
    short_prompt[700] = 999;   // a prompt-body divergence at K = 700, above the 500 checkpoint

    // ---- OFF (the default): the same answers as an untraced build, and not one byte on stderr
    ::unsetenv("STRATA_DISK_BEST_TRACE");
    DiskBestMatch off;
    const std::string quiet = capture_stderr([&] { off = c.best(short_prompt, {}, true); }, cap);
    check(quiet.empty(), "trace: the knob unset writes nothing to stderr");
    check(off.gen != nullptr && off.selected == 500 && off.gen->serial == pa.serial,
          "trace: off, the 500 checkpoint answers the shorter prompt (the plan is unchanged)");
    // the serial, not the pointer: `off.gen` points INTO gens_, and a later park may reallocate that vector
    const uint64_t off_serial = off.gen != nullptr ? off.gen->serial : 0;
    const int64_t off_selected = off.selected;
    // and the park plan itself is untouched: what this conversation would supersede, and whether a publish is worth it
    check(c.parked_prefix_tokens(tokens_of(a), {}, true) == 1000,
          "trace: off, the parked prefix is the published length");
    check(c.publish_worth(tokens_of(Spec{1200, 21, {}, true, false, false, 0, 2, false}), {}, true, 4096) == false,
          "trace: off, the park-gain gate answers as before (advanced 200 of 4096 - publish nothing)");

    // ---- ON: one line per candidate generation, naming the bound; the ANSWER is still the off answer
    ::setenv("STRATA_DISK_BEST_TRACE", "1", 1);
    DiskBestMatch on;
    const std::string loud = capture_stderr([&] { on = c.best(short_prompt, {}, true); }, cap);
    check(on.gen != nullptr && on.gen->serial == off_serial && on.selected == off_selected,
          "trace: on, the answer is identical to the untraced one");
    check(count_lines(loud, "[disk-best]") == 1, "trace: one line per candidate generation");
    check(loud.find("T=1000") != std::string::npos && loud.find("n=739") != std::string::npos,
          "trace: the line carries T and n");
    check(loud.find("shared=700") != std::string::npos && loud.find("K=700") != std::string::npos,
          "trace: the line carries the shared prefix and K");
    // both ids at K: the published token and the prompt's own, so the diverging region can be classified
    check(loud.find("a=" + std::to_string((long long) toks[700])) != std::string::npos,
          "trace: the line carries the generation's token at K");
    check(loud.find("b=999") != std::string::npos, "trace: the line carries the prompt's token at K");
    check(loud.find("full=p>=n") != std::string::npos,
          "trace: the full length's rejection names p>=n (the anchor-too-long case)");
    check(loud.find("ckpt=ok") != std::string::npos, "trace: the checkpoint's verdict names ok");
    check(loud.find("selected=500") != std::string::npos, "trace: the line names what the generation contributed");

    // ---- a prompt that diverges BELOW every checkpoint: the bound is p>shared, and nothing is selected
    std::vector<int32_t> deep_divergence(toks.begin(), toks.begin() + 739);
    deep_divergence[100] = 7;
    DiskBestMatch none;
    const std::string below = capture_stderr([&] { none = c.best(deep_divergence, {}, true); }, cap);
    check(none.gen == nullptr, "trace: a prompt diverging below every checkpoint mounts nothing");
    check(below.find("full=p>=n") != std::string::npos && below.find("ckpt=p>shared") != std::string::npos,
          "trace: the rejection names p>shared for the checkpoint (divergence below, not anchor too long)");
    check(below.find("selected=0") != std::string::npos, "trace: nothing contributed is reported as selected=0");

    // ---- the picture horizon: a re-encoded picture above the checkpoint is an "image" rejection at that prefix
    const Spec pic{400, 22, {{300, 0x1111ull}}, true, false, false, 0, 1, false, 0, {100, 200}};
    Parked pp;
    check(park(c, pic, why, &pp), "trace: publish a generation with a picture above its checkpoints");
    std::vector<int32_t> pic_prompt = prompt_of(pic);
    const std::string img = capture_stderr([&] { c.best(pic_prompt, {{300, 0x2222ull}}, true); }, cap);
    check(img.find("full=image") != std::string::npos,
          "trace: the full length's rejection names the picture horizon");
    // two generations in the folder: two candidate lines, one per generation
    const std::string two = capture_stderr([&] { c.best(short_prompt, {}, true); }, cap);
    check(count_lines(two, "[disk-best]") == 2, "trace: one line per candidate generation, two generations = two lines");

    // ---- and OFF again: silence, and the same answers (the knob is read per call, never latched)
    ::unsetenv("STRATA_DISK_BEST_TRACE");
    DiskBestMatch again;
    const std::string silent = capture_stderr([&] { again = c.best(short_prompt, {}, true); }, cap);
    check(silent.empty(), "trace: disarming the knob silences the trace again");
    check(again.gen != nullptr && again.gen->serial == off_serial && again.selected == off_selected,
          "trace: off again, the answer is the same");
}
// ============ guard 3: park -> restore -> park must stay NESTED (the chain-truncation ratchet class) ==========
// The mount path takes the first U = selected tokens as live and, for a prefix mount, cuts the rebuilt vector at
// target_ckpt+1 (generate.cpp:15315 `built.resize((size_t) target_ckpt + 1)`).  A park from a restored point
// therefore republishes a vector that must still CONTAIN the restored prefix: if a cycle ever published a vector
// that did not start with what was restored, every later mount would sit on a shorter and shorter rung - the
// ratchet this test pins.  Real files, read back off the disk with session_file_read_v2.
std::vector<int32_t> tokens_on_disk(const std::string& path, const char* label) {
    SessionManifestV2 got;
    size_t bytes = 0;
    std::string why;
    check(session_file_read_v2(path, kId, want(), got, bytes, why), label);
    return got.tokens;
}
bool is_prefix_of(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
}

void test_park_restore_park_is_nested() {
    const fs::path d = dir("nested");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "nested: open");
    // the brief's shape: a 1000-token conversation, checkpoints at 500 and 1000.  The conversation's tokens are
    // deterministic in their tag (tokens_of), so a LONGER Spec of the same tag is exactly "the same history, more
    // tokens": every publication below is a genuine continuation of the one before it.
    const Spec first{1000, 31, {}, true, false, false, 0, 1, false, 0, {500, 1000}};
    Parked p1;
    check(park(c, first, why, &p1), "nested: park the 1000-token generation with a 500 checkpoint");
    const std::vector<int32_t> gen1 = tokens_on_disk(p1.path, "nested: the first generation reads back");
    check(gen1 == tokens_of(first), "nested: the published vector is the conversation's own");
    check(is_prefix_of(gen1, tokens_of(Spec{2000, 31, {}, true, false, false, 0, 1, false})),
          "nested: the fixture's longer history really does extend it (the nesting below is not vacuous)");

    // ---- cycle 1: a 700-token prompt mounts the 500 checkpoint; the restored live prefix is 500 tokens and the
    // turn appends 300 more, so the re-park publishes 800.
    const DiskBestMatch m1 = c.best(tokens_of(Spec{700, 31, {}, true, false, false, 0, 1, false}), {}, true);
    check(m1.gen != nullptr && m1.selected == 500, "nested: the 700-token prompt mounts the 500 checkpoint");
    const std::vector<int32_t> live1(gen1.begin(), gen1.begin() + (size_t) m1.selected);
    check(live1.size() == 500 && is_prefix_of(live1, gen1),
          "nested: the mounted prefix is exactly the file's own leading 500 tokens");
    Spec second = first;
    second.n = 800;   // the restored 500 plus 300 generated tokens
    second.used = 2;
    second.ckpts = {500, 800};
    Parked p2;
    check(park(c, second, why, &p2), "nested: park again from the restored point");
    const std::vector<int32_t> gen2 = tokens_on_disk(p2.path, "nested: the second generation reads back");
    // THE PIN: the mount's rebuilt vector is cut at target_ckpt+1 (generate.cpp:15315).  A publish that took that
    // cut as its token count would land 501 tokens, not 800 - the truncation this asserts against.
    check(gen2.size() == 800, "nested: the re-park published the restored 500 plus the 300 new tokens, uncut");
    check(is_prefix_of(live1, gen2), "nested: the new vector STARTS WITH the restored prefix (no chain truncation)");
    // the RUNG, not the whole old file: a shorter prompt legitimately republishes a shorter vector, so the invariant
    // is that everything below the mounted prefix still agrees with the generation it was restored from - a rung
    // that moved would rewrite history below the mount.
    check(std::equal(live1.begin(), live1.end(), gen2.begin()),
          "nested: every token below the mount is unchanged from the generation it was restored from");
    check(gen2.size() > live1.size(), "nested: the re-park extends the restored prefix with the new tokens");

    // ---- cycle 2: the rung must not ratchet DOWN.  A 750-token prompt still mounts 500 (the 800 checkpoint is
    // deeper than the prompt, so it is not eligible), appends 150, and republishes 900 - still on the 500 rung.
    const DiskBestMatch m2 = c.best(tokens_of(Spec{750, 31, {}, true, false, false, 0, 1, false}), {}, true);
    check(m2.gen != nullptr && m2.selected == 500, "nested: the second cycle mounts the same 500 rung");
    const std::vector<int32_t> live2(gen2.begin(), gen2.begin() + (size_t) m2.selected);
    Spec third = first;
    third.n = 900;
    third.used = 3;
    third.ckpts = {500, 900};
    Parked p3;
    check(park(c, third, why, &p3), "nested: park the third cycle");
    const std::vector<int32_t> gen3 = tokens_on_disk(p3.path, "nested: the third generation reads back");
    check(gen3.size() == 900, "nested: the third cycle published 500 restored plus 400 new tokens");
    check(is_prefix_of(live2, gen3) && is_prefix_of(live1, gen3),
          "nested: the restored prefix survived BOTH cycles (the rung did not ratchet down)");
    check(gen3.size() > gen2.size(), "nested: the chain grew, it did not shrink");

    // ---- and the tier still answers from the chain it just published: the deepest eligible rung of the newest
    // generation is what a 950-token prompt mounts, never a rung below what was restored.
    const DiskBestMatch m3 = c.best(tokens_of(Spec{950, 31, {}, true, false, false, 0, 1, false}), {}, true);
    check(m3.gen != nullptr && m3.selected == 900,
          "nested: a 950-token prompt mounts the deepest rung the newest generation publishes");
    check(m3.selected >= m2.selected, "nested: the mount depth never fell below the rung it was restored from");
}
// ============ guard 4: the turn-boundary invariant, and the boundary checkpoint's PAIR ============
// A client that rewrites only the CONTENT of its recent turns (an assistant reply edited, a tool result
// re-serialised) still preserves everything up to the end of the user-prompt region - the turn boundary.  That is
// the deepest checkpoint such a rewrite can mount, and it is worth nothing unless the checkpoint's PAIR is
// published and restored with it: the live evidence is the 80073-token turn-boundary checkpoint that carried the
// 58093 pair (champion log 58093), which is what made the faithful client's 99.8% reuse possible.
void test_turn_boundary_prefix_and_pair() {
    const fs::path d = dir("turnboundary");
    std::string why;
    DiskCache c(opts(d, 256u << 20));
    check(open(c, why), "turnboundary: open");
    // 1000 tokens: the user-prompt region ends at 500 (the turn boundary), the assistant reply runs 500..1000.
    // Checkpoints at 200, 500 and 900 - the 900 one sits INSIDE the reply, deeper than the boundary, and it carries
    // no pair.  The PAIR is at the boundary (500), captured AT its own prefix, as the live 80073 checkpoint's was.
    const Spec a{1000, 41, {}, true, true, false, 1u << 13, 1, false, 0, {200, 500, 900}, {1}};
    Parked pa;
    check(park(c, a, why, &pa), "turnboundary: park with a paired turn-boundary checkpoint at 500");
    const DiskGeneration* g = c.find(pa.serial);
    check(g != nullptr && g->ckpt_prefixes == std::vector<int64_t>({200, 500, 900}),
          "turnboundary: every checkpoint is indexed, the reply-interior one deepest");
    check(g != nullptr && g->anchor == 900 && g->pair_prefix == 500,
          "turnboundary: the deepest checkpoint is 900, but the PAIR belongs to the 500 boundary");
    check(g != nullptr && g->ring_ids.size() == 1 && g->ring_ids[0] == 0xC0FFEE,
          "turnboundary: the boundary checkpoint's pair id is published with the generation");

    const std::vector<int32_t> faithful = tokens_of(a);
    // A FAITHFUL continuation of 950 tokens (inside the generation): the deepest mountable checkpoint is 900.
    const std::vector<int32_t> faith950(faithful.begin(), faithful.begin() + 950);
    const DiskBestMatch mf = c.best(faith950, {}, true);
    check(mf.gen != nullptr && mf.selected == 900,
          "turnboundary: a faithful 950-token prompt mounts the reply-interior 900 checkpoint");

    // A CONTENT-ONLY rewrite: the client re-sends the same history with the reply's content changed.  Every token
    // below the turn boundary is identical; everything above it differs.  The deepest thing it can mount is 500.
    std::vector<int32_t> rewritten = faithful;
    for (size_t i = 500; i < rewritten.size(); ++i) rewritten[i] = 424242 + (int32_t) i;
    check(std::equal(rewritten.begin(), rewritten.begin() + 500, faithful.begin()),
          "turnboundary: the rewrite really preserves the prompt region below the boundary");
    const DiskBestMatch mr = c.best(rewritten, {}, true);
    check(mr.gen != nullptr && mr.selected == 500,
          "turnboundary: the deepest checkpoint a content-only rewrite can use is the turn boundary, not the 900 above it");
    check(mr.selected != 900, "turnboundary: the reply-interior checkpoint is unreachable once the reply is rewritten");
    check(mr.gen != nullptr && mr.gen->ring_ids.size() == 1 && mr.gen->ring_ids[0] == 0xC0FFEE,
          "turnboundary: best() answers with the generation that carries the boundary pair");

    // RESTORE: read the published file back.  The boundary checkpoint's PAIR must come back with it - id, captured
    // extent and a real pair region - or the mount is target-only and the boundary reuse is worth nothing.
    SessionManifestV2 got;
    size_t bytes = 0;
    std::string rwhy;
    check(session_file_read_v2(pa.path, kId, want(), got, bytes, rwhy), "turnboundary: the generation restores");
    const SessionCheckpointMeta* at500 = nullptr;
    for (const auto& cm : got.checkpoints)
        if (cm.prefix == 500) at500 = &cm;
    check(at500 != nullptr, "turnboundary: the boundary checkpoint is in the restored manifest");
    check(at500 != nullptr && at500->ring_id == 0xC0FFEE,
          "turnboundary: the boundary checkpoint's PAIR id survived park -> best() -> restore");
    check(at500 != nullptr && at500->ring_committed_end == 500,
          "turnboundary: the pair was captured AT the boundary (committed_end == prefix), never normalized onto it");
    size_t pair_regions = 0;
    for (const auto& r : got.regions)
        if (r.kind == int32_t(SessionRegionKind::dflash_pair)) ++pair_regions;
    check(pair_regions == 1, "turnboundary: the pair's body is a real region of the published file");
    // the restored vector is still the conversation's own, so the mount is at a genuine prefix of the rewrite
    check(is_prefix_of(std::vector<int32_t>(got.tokens.begin(), got.tokens.begin() + 500), rewritten),
          "turnboundary: the restored 500-token prefix is a genuine prefix of the rewritten prompt");
}

// ============ the gen-end anchor: the newest published paired anchor is the mount ============
// The production shape of the STRATA_GEN_ANCHOR path: a conversation parked well past the 16384 prompt-cache
// lattice whose DEEPEST checkpoint is a gen-end anchor carrying its pair (anchor == pair_prefix at the anchor),
// published at a ~60k advance (park-gain), so it is stale by design and must still be selected.  Before the
// checkpoint list landed (commit dd59c56630) best() answered only with a generation's full length, so a switch-
// back shorter than the file re-mounted at the lattice floor and re-read every token above it.  This pins the
// anchor as the mount at the measured scale; the sibling with no anchor keeps the old lattice floor (the
// no-anchor path is byte-for-byte today's), and between two published anchors at one depth the newest answers.
void test_best_gen_end_anchor() {
    std::string why;
    // (a) a parked generation at 65000 tokens on the 16384 lattice with a PAIRED gen-end anchor at 63007:
    // the deepest checkpoint, deeper than the lattice's 49152.  A switch-back prompt of 63020 tokens - shorter
    // than the file, so the full length is refused by p>=n - must mount the paired anchor, not the lattice.
    {
        const fs::path d = dir("ganchor");
        DiskCache c(opts(d, 256u << 20));
        check(open(c, why), "ganchor: open");
        const Spec a{65000, 31, {}, true, true, false, 1u << 13, 1, false, 0, {16384, 32768, 49152, 63007}, {3}};
        Parked pa;
        check(park(c, a, why, &pa), "ganchor: publish the lattice + a paired gen-end anchor");
        const DiskGeneration* g = c.find(pa.serial);
        check(g != nullptr && g->anchor == 63007 && g->pair_prefix == 63007,
              "ganchor: the gen-end anchor is the deepest and paired (anchor == pair_prefix)");
        check(g != nullptr && g->ckpt_prefixes == std::vector<int64_t>({16384, 32768, 49152, 63007}),
              "ganchor: the anchor is indexed as a candidate checkpoint");
        const std::vector<int32_t> toks = tokens_of(a);
        const std::vector<int32_t> back(toks.begin(), toks.begin() + 63020);   // inside the file, above the lattice
        const DiskBestMatch m = c.best(back, {}, true);
        check(m.gen != nullptr && m.selected == 63007,
              "ganchor: the switch-back mounts the newest published anchor, not the 49152 lattice floor");
        check(c.best(toks, {}, true).selected == 63007,
              "ganchor: a prompt of the file's own length mounts the anchor (full length refused by p>=n)");
        check(m.gen != nullptr && !m.gen->ring_ids.empty(), "ganchor: the selected anchor carries its pair");
    }
    // (b) the SAME shape but NO gen-end anchor: the deepest checkpoint is the 49152 lattice.  A switch-back
    // shorter than the file falls to that floor - the old path, exactly what a conversation without anchors does.
    {
        const fs::path e = dir("ganchor-none");
        DiskCache c(opts(e, 256u << 20));
        check(open(c, why), "ganchor-none: open");
        const Spec b{65000, 91, {}, true, true, false, 1u << 13, 1, false, 0, {16384, 32768, 49152}, {2}};
        Parked pb;
        check(park(c, b, why, &pb), "ganchor-none: publish the lattice with no anchor past it");
        const std::vector<int32_t> toks = tokens_of(b);
        const std::vector<int32_t> back(toks.begin(), toks.begin() + 63020);
        check(c.best(back, {}, true).selected == 49152,
              "ganchor-none: with no anchor the lattice floor answers - the no-anchor path is unchanged");
    }
    // (c) two published anchors at the same depth: the newest (higher use stamp/serial) answers, and use() moves it.
    {
        const fs::path f = dir("ganchor-newest");
        DiskCache c(opts(f, 256u << 20));
        check(open(c, why), "ganchor-newest: open");
        const Spec g1{70000, 51, {}, true, true, false, 1u << 13, 1, false, 0, {16384, 60000}, {1}};
        const Spec g2{70000, 51, {}, true, true, false, 1u << 13, 2, false, 0, {16384, 60000}, {1}};
        Parked p1, p2;
        check(park(c, g1, why, &p1), "ganchor-newest: publish the older anchor");
        check(park(c, g2, why, &p2), "ganchor-newest: publish the newer anchor over the same tokens");
        const std::vector<int32_t> toks = tokens_of(g1);
        const std::vector<int32_t> back(toks.begin(), toks.begin() + 60010);
        const DiskBestMatch m = c.best(back, {}, true);
        check(m.selected == 60000 && m.gen != nullptr && m.gen->serial == p2.serial,
              "ganchor-newest: the newest published anchor answers the tie");
        c.use(p1.serial);
        check(c.best(back, {}, true).gen->serial == p1.serial,
              "ganchor-newest: a freshly mounted older anchor moves the tie");
    }
}
}   // namespace

int main() {
    g_tmp = fs::temp_directory_path() / "strata_disk_cache_test";
    std::error_code ec;
    fs::remove_all(g_tmp, ec);
    fs::create_directories(g_tmp, ec);
    test_lookup_and_supersession();
    test_best_checkpoint_prefixes();
    test_best_older_paired_checkpoint();
    test_best_deep_prompt_inside_generation();
    test_best_image_horizon();
    test_best_tie_and_depth();
    test_best_survives_the_restart();
    test_best_gen_end_anchor();
    test_prefix_clip_blocks();
    test_best_trace();
    test_park_restore_park_is_nested();
    test_turn_boundary_prefix_and_pair();
    test_park_gain();
    test_owner_lock();
    test_quota_and_protections();
    test_space_index_and_count();
    test_publication_and_faults();
    test_inventory_and_tie();
    test_sidecars();
    test_stats_and_index_cost();
    test_restart_round_trip();
    test_page_cache_release();
    fs::remove_all(g_tmp, ec);
    std::printf("conversation_disk_cache_test: %d checks passed\n", checks);
    return 0;
}
