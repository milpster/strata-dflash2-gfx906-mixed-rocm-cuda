// tests/core/dflash_ring_test.cpp - CPU checks for the bounded SWA DFlash2 ring (docs/DFLASH.md
// capacity semantics, docs/DFLASH2.md official geometry). These call the production helpers in
// include/strata/core/dflash_ring.hpp - the mapping AND state model live there once, not here.
//
// No device work: pure host arithmetic over the official window 2048, page 64, widest block
// 8 rows (7 proposals + anchor), five pools of 8 KV heads x 128 FP16.
#include "strata/core/dflash_ring.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

using namespace strata::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    const int64_t W = 2048, P = 64, ROWS = 8;
    const int64_t RING = dflash_ring_capacity(W, ROWS, P);
    check(RING == 2112, "official union 2048+8-1=2111 rounds up to 2112 cells (33 pages)");
    // 2048+4-1 = 2051: the page-multiple round-up is 2112; 2080 is 32.5 pages (not a multiple).
    check(dflash_ring_capacity(2048, 4, 64) == 2112, "block 4 rows rounds 2051 up to 2112 (2080 is not page-multiple)");
    check(dflash_ring_capacity(2048, 1, 64) == 2048, "1-row block: union 2048 is exactly 32 pages");
    check(dflash_ring_capacity(0, 8, 64) == 0, "no window: no ring (legacy capacity path)");
    // The exact bounded pool: five layers, 8 KV heads, 128 FP16, K and V.
    const uint64_t pools = 5ull * (uint64_t) RING * 8ull * 128ull * 2ull * 2ull;
    check(pools == 43253760ull, "five FP16 pools at 2112 cells are exactly 43,253,760 bytes");

    // Mapping over more than two ring wraps, at the mandated absolute positions.
    const int64_t positions[] = {0, 2047, 2048, 2049, 65536, 200000, 262144};
    for (int64_t pos : positions) {
        for (int64_t rows = 1; rows <= ROWS; ++rows) {
            std::vector<int64_t> seen((size_t) RING, -1);
            bool unique = true;
            for (int64_t r = 0; r < rows; ++r) {
                const int64_t pc = dflash_ring_cell(pos + r, RING);
                if (pc < 0 || pc >= RING) unique = false;
                else if (seen[(size_t) pc] >= 0) unique = false;
                else seen[(size_t) pc] = pos + r;
            }
            check(unique, "block rows map to distinct ring cells (no wrap aliasing)");
            const int64_t first = dflash_window_first(pos, W);
            const int64_t span = pos + rows - first;
            check(span <= W + rows - 1 && span <= RING, "readable span fits the ring union");
            check(dflash_ring_cell(pos, 0) == pos, "ring 0 keeps the legacy identity mapping");
        }
    }

    // Retention boundary is the exact rule first >= write_end - ring (write_end = newest append
    // end incl. noise). At write_end 200000 the OLDEST resumable position is
    // 200000 - RING + W - 1 = 199935 (a 65-token rewind); 199934 is stale.
    {
        const int64_t T = 200000;
        const int64_t oldest = T - RING + W - 1;
        check(oldest == 199935, "oldest resumable position at write_end 200000 is 199935");
        check(dflash_ring_rewind_ok(oldest, T, 1, W, RING), "the oldest retained resume passes");
        check(!dflash_ring_rewind_ok(oldest - 1, T, 1, W, RING),
              "one position deeper reaches cells a newer append overwrote (fresh prefill)");
        check(dflash_ring_rewind_ok(T, T, ROWS, W, RING), "resume at the captured end");
        check(!dflash_ring_rewind_ok(T + 1, T, 1, W, RING), "resume past the captured end is rejected");
        check(dflash_ring_rewind_ok(500, 200000, 1, W, 0), "ring 0 accepts any prefix rewind (legacy)");
        // With the widest block, the horizon (write_end incl. noise) shifts the boundary:
        // propose's own rows extend it; committed-only retention is rows-independent.
        DFlashRingState st;
        st.ring = RING; st.window = W; st.max_rows = ROWS; st.capacity = 262144;
        st.committed_end = T; st.appended_through = T;   // everything confirmed, no noise
        check(st.context_retained(oldest, ROWS), "clean horizon: the boundary resume retains the wide block");
        check(!st.context_retained(oldest - 1, ROWS), "clean horizon: one deeper is stale");
        st.appended_through = T + ROWS;                   // the last propose's noise rows landed
        check(st.context_retained(T, ROWS), "propose at the confirmed end after noise retains its window");
        check(!st.context_retained(oldest, ROWS), "the noise horizon pushes the oldest resume by +rows");
        check(st.context_retained(oldest + ROWS, ROWS),
              "the shifted boundary write_end - ring + W - 1 resumes cleanly");
    }

    // Rejections the runtime mirrors: zero/negative rows.
    check(!dflash_ring_retained(100, 0, W, RING, 108), "zero rows are rejected");
    check(!dflash_ring_retained(-1, 4, W, RING, 3), "negative positions are rejected");
    check(dflash_ring_retained(0, ROWS, W, RING, RING), "a prefill at 0 covering the whole ring is live");
    check(!dflash_ring_retained(0, ROWS, W, RING, RING + 1),
          "after a wrap, a prefill starting at 0 asks for overwritten history");

    // Snapshot clamps: the image is the physical ring, never the logical length.
    check(dflash_snapshot_extent(200000, RING) == RING, "park clamps the dflash image to the ring");
    check(dflash_snapshot_extent(100, RING) == 100, "a short context parks whole");
    check(dflash_snapshot_extent(200000, 0) == 200000, "ring 0 keeps the legacy full extent");

    // ---- DFlashRingState: production state semantics on pure CPU.
    {
        DFlashRingState st;
        st.ring = RING; st.window = W; st.max_rows = ROWS; st.capacity = 262144;
        // Empty context: proposing at a deep position reads uninitialized slots - refused.
        check(st.committed_end == 0 && st.appended_through == 0, "a fresh drafter has an empty horizon");
        check(!st.propose_allowed(200000, ROWS), "propose with no confirmed context is refused");
        check(!st.append_allowed(200000, 4), "an append that skips past the confirmed end is a gap");
        check(st.append_allowed(0, 4), "append at 0 is admissible on an empty context");
        st.note_append(0, 4);
        check(st.committed_end == 4 && st.appended_through == 4, "note_append advances both counters");
        check(st.append_allowed(4, 4), "contiguous appends are admissible (after the first landed)");
        st.note_append(4, 4);
        check(st.committed_end == 8, "adjacent append stays contiguous");
        check(st.append_allowed(8, 4), "append at the confirmed end continues the context");
        st.note_append(8, 4);
        check(st.committed_end == 12, "coverage tracks the full confirmed span (4+4+4)");
        check(!st.append_allowed(20, 4), "an append past the confirmed end is a gap");

        // Prefill the whole 200000 context logically (counters only), then the verify loop with
        // TAG-distinct rows: noise and committed are distinguishable, so contamination is caught.
        st.reset();
        st.note_append(0, 200000);
        check(st.propose_allowed(200000, ROWS), "propose after full confirmed context is allowed");
        check(!st.propose_allowed(200001, ROWS), "propose past the confirmed end is refused");

        std::vector<int> pool((size_t) RING, 0);   // 0 empty, 1 COMMITTED, 2 NOISE
        auto append = [&](int64_t pos0, int64_t rows, int tag) {
            for (int64_t r = 0; r < rows; ++r) pool[(size_t) dflash_ring_cell(pos0 + r, RING)] = tag;
        };
        append(0, 200000, 1);   // materialize the prefilled rows: readable cells must carry
                                // COMMITTED tags, not the untouched-slot default 0
        // The exhaustive loop mirrors the engine: prefill committed, then at each cycle the
        // propose writes NOISE rows [pos, pos+K), verify commits a accepted proposals + the
        // generated anchor token (a+1 rows, 1..K) as COMMITTED (re-appending the SAME cells),
        // and the next cycle's readable window [pos'-W+1, pos'+K) must contain no NOISE below
        // pos' (contamination check).
        int64_t pos = 200000;
        bool clean = true, tag_clean = true;
        for (int cycle = 0; cycle < 40 && pos < 200140; ++cycle) {
            const int64_t K = ROWS;
            if (!st.propose_allowed(pos, K)) { clean = false; break; }
            st.note_propose(pos, K);
            append(pos, K, 2);                                   // the block's rows (noise included)
            // Engine reality: verify commits a accepted proposals + 1 generated token = a+1
            // rows (the anchor), never zero. a cycles 0..7 so t spans 1..8.
            const int64_t t = 1 + cycle % K;
            append(pos, t, 1);
            st.note_append(pos, t);
            pos += t;
            const int64_t first = dflash_window_first(pos, W);
            for (int64_t c = first; c < pos; c += 128)          // sampled readable cells < pos
                if (pool[(size_t) dflash_ring_cell(c, RING)] != 1) tag_clean = false;
        }
        check(clean, "the engine loop's proposes stay inside confirmed coverage");
        check(tag_clean, "readable context cells below the anchor are never NOISE (contamination guard)");
        std::vector<int64_t> cells((size_t) RING, -1);
        for (int64_t c = 200000; c < pos; ++c) cells[(size_t) dflash_ring_cell(c, RING)] = c;
        bool congruent = true;
        for (int64_t s = 0; s < RING; ++s)
            if (cells[(size_t) s] >= 0 && dflash_ring_cell(cells[(size_t) s], RING) != s) congruent = false;
        check(congruent, "every stored cell sits in its congruent slot (positional addressing)");

        // Restore semantics: the counters come from the descriptor, not the live length.
        DFlashSnapshotMeta m{200000, 200012, RING, W, 262144};
        check(st.restore_allowed(m), "a matching descriptor with noise horizon is restorable");
        check(!st.restore_allowed(DFlashSnapshotMeta{200012, 200000, RING, W, 262144}),
              "appended < committed is refused");
        check(!st.restore_allowed(DFlashSnapshotMeta{200000, 200012, 1056, W, 262144}),
              "a descriptor from a foreign ring layout is refused");
        check(!st.restore_allowed(DFlashSnapshotMeta{-1, -1, RING, W, 262144}),
              "an absent descriptor is refused");
        check(!st.restore_allowed(DFlashSnapshotMeta{300000, 300008, RING, W, 262144}),
              "counters beyond capacity are refused");
        DFlashRingState fresh;
        fresh.ring = RING; fresh.window = W; fresh.max_rows = ROWS; fresh.capacity = 262144;
        check(fresh.restore(m), "restore persists the EXACT counters");
        check(fresh.committed_end == 200000 && fresh.appended_through == 200012,
              "the horizon keeps speculative writes beyond the confirm (bonus token stays outside)");
        check(fresh.context_retained(200000, ROWS), "restore at the confirmed end retains its window");
        check(!fresh.context_retained(200001, ROWS), "a resume past the confirmed end is refused");
        // The same geometry with a corrupted end (committed past what the image can back) must
        // fail at the propose/retention boundary, not read stale rows.
        fresh.appended_through = 400000;
        check(!fresh.context_retained(200000, ROWS),
              "a corrupted horizon marker rejects the restore's own window (no stale read)");
    }

    // ---- Paired capture boundaries (the checkpoint-pair lane).  A pair is legal only AT the
    // confirmed end with its window retained; its frozen counters keep that resume retained forever,
    // and a boundary the ring has already wrapped demotes to target-only at capture/advertisement.
    {
        const int64_t T = 100000;
        DFlashRingState st;
        st.ring = RING; st.window = W; st.max_rows = ROWS; st.capacity = 262144;
        st.note_append(0, T);   // a full confirmed prefill
        check(dflash_pair_capture_ok(st, T, ROWS), "a capture at the confirmed end is legal");
        check(!dflash_pair_capture_ok(st, T - 1, ROWS),
              "a capture off the confirmed end is refused: never pair unrelated target/draft positions");
        st.note_propose(T, ROWS);   // rejected speculation rows land on top of the confirmed end
        check(st.appended_through == T + ROWS && st.committed_end == T,
              "rejected rows advance the horizon only (appended_through > committed_end is valid state)");
        check(dflash_pair_capture_ok(st, T, ROWS), "a capture at the confirmed end with a noise horizon is legal");
        check(st.context_retained(T, ROWS), "appended_through > committed_end retains the checkpoint's own resume");

        // Window survival: the pair frozen at T, then the live ring runs a full wrap.  The live
        // horizon overwrites T's window; the FROZEN pair's counters keep T retained.
        const DFlashSnapshotMeta frozen{st.committed_end, st.appended_through, RING, W, 262144};
        check(frozen.appended_through > frozen.committed_end, "the frozen pair keeps the rejected-speculation rows");
        DFlashRingState live = st;
        for (int64_t p = T; p <= T + RING; p += 4) {
            live.note_propose(p, ROWS);
            live.note_append(live.committed_end, 4);   // the conversation advances past a full ring
        }
        check(!live.context_retained(T, ROWS), "after the ring wraps, the live horizon no longer retains T");
        check(!dflash_pair_capture_ok(live, T, ROWS), "a capture at T after the wrap is target-only (advertisement demotion)");
        DFlashRingState fresh2;
        fresh2.ring = RING; fresh2.window = W; fresh2.max_rows = ROWS; fresh2.capacity = 262144;
        check(fresh2.restore(frozen), "the pair restores its frozen counters verbatim");
        check(fresh2.context_retained(T, ROWS), "the restored pair retains the checkpoint's resume: no old-prefix reread");
        check(!fresh2.context_retained(T + 1, ROWS), "the pair refuses a resume past its captured confirmed end");

        // The cold mount (the serve path's answer to a draft miss): no pair, so the drafter's horizon is
        // SET to the resume point.  The counters are the guards' whole state, so the mount must be legal
        // from the first round on: propose at T, appends from T, and the window reads that follow are
        // all retained by the rule (nothing newer than T + rows has appended).
        DFlashRingState cold = live;
        cold.committed_end = cold.appended_through = T;
        check(cold.context_retained(T, ROWS), "the cold horizon retains its own resume");
        check(cold.propose_allowed(T, ROWS), "the first round at a cold mount proposes (its rows are stale, the verify decides)");
        check(cold.append_allowed(T, ROWS), "the cold horizon admits the appends at the resume");
        cold.note_append(T, ROWS);   // the window's rows commit as the request goes on
        check(cold.propose_allowed(T + ROWS, ROWS) && cold.append_allowed(T + ROWS, ROWS),
              "the refill proceeds as the request appends");
        check(cold.context_retained(T - 1, ROWS),
              "below the cold horizon the ring reads are the previous turn's: guards say retained, the verify decides");

        // The retention boundary follows the horizon exactly: the oldest resumable position at a
        // horizon H is H - ring + window - 1, one deeper is overwritten (a ring-wrap capture miss).
        DFlashRingState wrap;
        wrap.ring = RING; wrap.window = W; wrap.max_rows = ROWS; wrap.capacity = 262144;
        wrap.note_append(0, T);
        wrap.note_propose(T, ROWS);
        const int64_t oldest = wrap.appended_through - RING + W - 1;
        check(oldest == T + ROWS - RING + W - 1, "boundary identity: H - ring + window - 1 at the noise horizon H = T + rows");
        check(wrap.context_retained(oldest, ROWS), "the oldest retained resume captures legally");
        check(!wrap.context_retained(oldest - 1, ROWS), "one deeper reaches rows a newer append overwrote");

        // A snapshot extent is the clamped ring image at the checkpoint's own extent, never the
        // live token count: the pair at T writes the ring, the pair at 1000 parks the prefix.
        check(dflash_snapshot_extent(T, RING) == RING, "a deep checkpoint clamps the pair image to the ring");
        check(dflash_snapshot_extent(1000, RING) == 1000, "a short checkpoint's pair image is its own extent");
    }

    // STRATA_DF2_WINDOW (round 11, bench-only): the readable SWA window override. Default and
    // every invalid value keep the trained geometry; powers of two above it widen the window and
    // the ring capacity follows (the runtime sizes pools and the attention kernel from the
    // effective window - dflash2_effective_window is that one source of truth).
    check(dflash2_effective_window(2048, nullptr) == 2048, "unset knob keeps the trained window");
    check(dflash2_effective_window(2048, "") == 2048, "empty knob keeps the trained window");
    check(dflash2_effective_window(2048, "0") == 2048, "0 is off, not a widen-to-zero");
    check(dflash2_effective_window(2048, "2048") == 2048, "equal to the trained window is a no-op");
    check(dflash2_effective_window(2048, "1024") == 2048, "narrowing below the trained window is refused");
    check(dflash2_effective_window(2048, "3000") == 2048, "non-power-of-two is refused");
    check(dflash2_effective_window(2048, "abc") == 2048, "garbage is refused, not zero");
    check(dflash2_effective_window(2048, "4096") == 4096, "4096 widens the readable window");
    check(dflash2_effective_window(2048, "8192") == 8192, "8192 widens the readable window");
    check(dflash_ring_capacity(4096, ROWS, P) == 4160, "widened window: 4096+7 rounds up to 4160 cells (65 pages)");
    const uint64_t pools4096 = 5ull * (uint64_t) dflash_ring_capacity(4096, ROWS, P) * 8ull * 128ull * 2ull * 2ull;
    check(pools4096 == 85196800ull, "five FP16 pools at 4160 cells are exactly 85,196,800 bytes (~81 MiB, the mult-2 point)");

    // ---- Prompt-append elision (dflash_append_skip): with phys == ring the suffix
    // [rows - phys, rows) of one append is a full physical rotation, so the leading whole batches are
    // fused over cells a surviving batch rewrites.  skip stays 0 unless geometry, diagnostics and
    // the STRATA_DF_ELIDE override all agree.
    {
        using Policy = DFlashElidePolicy;
        // The artifact's page granule is 4 cells (qsa.hpp page_size), not this file's P = 64; with
        // ROWS = 8 the stock physical ring is dflash_ring_capacity(2048, ROWS, 4) = 2,056 cells.
        const int64_t PHYS = dflash_ring_capacity(2048, ROWS, 4);
        check(PHYS == 2056, "stock physical ring is 2,056 cells (514 x 4-cell pages)");
        const bool DIAG_OFF = true, DIAG_ON = false;
        // rows - phys thresholds.
        check(dflash_append_skip(PHYS, PHYS, PHYS, DIAG_OFF, Policy::Default) == 0, "rows-phys == 0: no elision");
        check(dflash_append_skip(PHYS + 4, PHYS, PHYS, DIAG_OFF, Policy::Default) == 0, "rows-phys == 4: below one batch");
        check(dflash_append_skip(PHYS + 8, PHYS, PHYS, DIAG_OFF, Policy::Default) == 8,
              "rows-phys == 8 skips exactly one batch (the named boundary)");
        for (int64_t extra = 9; extra <= 15; ++extra)
            check(dflash_append_skip(PHYS + extra, PHYS, PHYS, DIAG_OFF, Policy::Default) == 8,
                  "rows-phys 9..15 floors to the same 8-row batch");
        // Production-sized prompt appends.
        check(dflash_append_skip(16384, PHYS, PHYS, DIAG_OFF, Policy::Default) == 14328, "16384 rows skip 14,328");
        check(dflash_append_skip(14525, PHYS, PHYS, DIAG_OFF, Policy::Default) == 12464, "14525 rows skip 12,464");
        check(dflash_append_skip(80061, PHYS, PHYS, DIAG_OFF, Policy::Default) == 78000,
              "80061 rows skip 78,000 (suffix 2061 >= phys)");
        // Multi-append sum sanity: each chunk of one prompt elides a whole-batch suffix or nothing.
        for (int64_t off = 0; off < 80061; off += 8192) {
            const int64_t chunk = std::min<int64_t>(8192, 80061 - off);
            const int64_t s = dflash_append_skip(chunk, PHYS, PHYS, DIAG_OFF, Policy::Default);
            check(s % 8 == 0 && (s == 0 || chunk - s >= PHYS), "chunked append keeps a whole-batch suffix");
        }
        // Invariant loop over many rows: whole batches, inside rows, and any skip leaves one full
        // physical rotation.
        for (int64_t rows = 1; rows <= 40000; ++rows) {
            const int64_t s = dflash_append_skip(rows, PHYS, PHYS, DIAG_OFF, Policy::Default);
            check(s % 8 == 0 && s <= rows, "skip is a batch multiple inside rows");
            check(s == 0 || rows - s >= PHYS, "an elided suffix keeps one full physical rotation");
            check(rows >= PHYS + 8 || s == 0, "no elision below the first whole overwritten batch");
        }
        // Geometry gates: legacy (ring 0), and a capacity smaller than the ring (phys != ring).
        check(dflash_append_skip(16384, 0, PHYS, DIAG_OFF, Policy::Default) == 0, "ring <= 0 (legacy) never elides");
        check(dflash_append_skip(16384, 2112, 2056, DIAG_OFF, Policy::Default) == 0,
              "phys != ring (cap_ < ring) never elides");
        // STRATA_DF_ELIDE precedence, exactly as the runtime reads it.
        check(dflash_append_skip(16384, PHYS, PHYS, DIAG_OFF, Policy::Disabled) == 0, "override 0 never elides");
        check(dflash_append_skip(16384, PHYS, PHYS, DIAG_ON, Policy::Default) == 0,
              "default policy keeps the full loop when diagnostics are on");
        check(dflash_append_skip(16384, PHYS, PHYS, DIAG_ON, Policy::Force) == 14328,
              "override 1 forces the geometric skip even with diagnostics on");
        check(dflash_append_skip(16384, PHYS, PHYS, DIAG_OFF, Policy::Force) == 14328,
              "override 1 forces the geometric skip with diagnostics off too");
        check(dflash_append_skip(16384, 0, PHYS, DIAG_ON, Policy::Force) == 0, "override 1 never bypasses ring <= 0");
        check(dflash_append_skip(16384, 2112, 2056, DIAG_ON, Policy::Force) == 0,
              "override 1 never bypasses phys != ring");
    }

    // ---- Elision boundary rows: the skip rule at every edge of its gate.  The GPU differential
    // exercised one geometry only (ring 2056, appends 16384/16384/16384/14886), so these pin the
    // exact boundaries the rule turns on, on pure CPU.
    {
        using Policy = DFlashElidePolicy;
        const int64_t PHYS = dflash_ring_capacity(2048, ROWS, 4);
        const bool DIAG_OFF = true;
        check(dflash_append_skip(1000, PHYS, PHYS, DIAG_OFF, Policy::Default) == 0,
              "boundary: rows far below phys (1000 < 2056) never elides");
        check(dflash_append_skip(PHYS, PHYS, PHYS, DIAG_OFF, Policy::Default) == 0,
              "boundary: rows == phys rewrites nothing twice, skip 0");
        check(dflash_append_skip(PHYS + 7, PHYS, PHYS, DIAG_OFF, Policy::Default) == 0,
              "boundary: rows = phys+7 is one row short of a whole batch, skip 0");
        check(dflash_append_skip(PHYS + 8, PHYS, PHYS, DIAG_OFF, Policy::Default) == 8,
              "boundary: rows = phys+8 is the smallest eliding append, skip exactly 8");
        check(dflash_append_skip(PHYS + 12, PHYS, PHYS, DIAG_OFF, Policy::Default) == 8,
              "boundary: rows = phys+12 floors to 8 rows skipped (not 12, not 4)");
        check(dflash_append_skip(80061, 0, PHYS, DIAG_OFF, Policy::Default) == 0,
              "boundary: a legacy ring 0 pool never elides, however large the append");
        check(dflash_append_skip(PHYS + 1000, PHYS, PHYS, DIAG_OFF, Policy::Disabled) == 0,
              "boundary: STRATA_DF_ELIDE=0 disables elision at rows = phys+1000");
        // The property the change rests on: across a contiguous rows sweep through the first eliding
        // batch and past it, no skip ever eats into the surviving physical rotation.  Below phys
        // there is nothing to elide, so skip must stay 0 (rows - phys is negative there).
        int64_t sweep_min_skip = -1, sweep_max_skip = -1;
        for (int64_t rows = PHYS - 16; rows <= PHYS + 256; ++rows) {
            const int64_t s = dflash_append_skip(rows, PHYS, PHYS, DIAG_OFF, Policy::Default);
            check(s >= 0 && s % 8 == 0, "sweep: any skip is a whole non-negative batch count");
            if (rows < PHYS) check(s == 0, "sweep: rows below phys clamp the skip to 0");
            else {
                check(s <= rows - PHYS, "sweep: skip never exceeds the overwritten rows (rows - phys)");
                check(rows - s >= PHYS, "sweep: the surviving suffix always keeps one full physical rotation");
            }
            if (s > 0) {
                if (sweep_min_skip < 0) sweep_min_skip = s;
                sweep_max_skip = s;
            }
        }
        check(sweep_min_skip == 8 && sweep_max_skip == 256,
              "sweep: the first skip is one batch and the last is 256 rows (phys+256)");
        // phys == 8 IS reachable from legal arguments with the production 4-cell page granule:
        // window 5 with a 1-row block has union 5, which rounds up to one 8-cell page.  Check the
        // rule at its floor, where one elided batch is the whole rotation.
        const int64_t PHYS8 = dflash_ring_capacity(5, 1, 4);
        check(PHYS8 == 8, "phys 8 is reachable: window 5 + 1 row rounds up to one 8-cell page");
        check(dflash_append_skip(8, 8, 8, DIAG_OFF, Policy::Default) == 0,
              "phys-8 boundary: rows == phys == 8 never elides");
        check(dflash_append_skip(15, 8, 8, DIAG_OFF, Policy::Default) == 0,
              "phys-8 boundary: rows = phys+7 is still below one whole batch");
        check(dflash_append_skip(16, 8, 8, DIAG_OFF, Policy::Default) == 8,
              "phys-8 boundary: rows = 16 elides 8 and keeps exactly the whole 8-cell rotation");
        check(dflash_append_skip(20, 8, 8, DIAG_OFF, Policy::Default) == 8,
              "phys-8 boundary: rows = 20 floors 12 down to 8");
    }

    if (failures) {
        std::printf("dflash_ring_test: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("dflash_ring_test: all checks passed\n");
    return 0;
}
