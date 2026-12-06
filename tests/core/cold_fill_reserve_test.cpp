// tests/core/cold_fill_reserve_test.cpp - CPU checks for the STRATA_COLD_FILL reserve and cap
// (include/strata/core/cold_fill_reserve.hpp): the k=2 loan term, the lent-independent spare it buys,
// the cap==0 clamp and the arm-1 (fill-nothing) vs arm-2/3 (store NO CAP) asymmetry the clamp closes.
// The shape below is the measured one from the 2026-12-05 head-alias boot (usable 32746 MiB, ring
// 21 MiB, blob 2662400 B, stager floor 325 MiB, the final refill's loan 6667 MiB) - numbers the
// engine log prints, not numbers this test invented.  Pure host arithmetic, no device, no files, no
// links.
#include "strata/core/cold_fill_reserve.hpp"

#include <cstdint>
#include <cstdio>

using namespace strata::core::cold_fill_reserve;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

static constexpr uint64_t MiB = 1024 * 1024;
static constexpr uint64_t kUsableMiB = 32746;   // the pool's usable bytes
static constexpr uint64_t kRingMiB = 21;        // one ring per lending stage, at the largest blob
static constexpr uint64_t kBlob = 2662400;      // the largest blob (2.5390625 MiB)
static constexpr uint64_t kFloorMiB = 325;      // 4 leases x 32 threads at that blob, rounded up
static constexpr uint64_t kLentMiB = 6667;      // the loan the final refill had to re-acquire
static constexpr uint64_t kSpare = 2 * kBlob + kFloorMiB * MiB;   // 330.078 MiB, the k=2 identity

int main() {
    const uint64_t ring = kRingMiB * MiB;
    const uint64_t usable = kUsableMiB * MiB;

    // 1. The floor is UNCHANGED and stays a floor: 4 leases x 32 threads, rounded up.  The reserve is
    //    added to it; replacing it would leave 2 * blob = 5.08 MiB against a stager that needs 325.
    check(transient_floor_mib(kBlob) == kFloorMiB, "the stager floor is 4 x 32 blobs rounded up = 325 MiB");
    check(transient_floor_mib(0) == 0, "a zero blob has no floor");
    check(transient_floor_mib(MiB) == 128, "one MiB blobs: a 128 MiB floor");

    // 2. The reserve counts the loan TWICE - the loan out, and the fresh bytes the refill needs to take
    //    it back, because the lend destroyed the resident copies.  Counting it once was the defect.
    check(reserved_bytes(0, ring, kBlob) == ring + kBlob, "no loan: only ring + blob");
    check(reserved_bytes(100 * MiB, ring, kBlob) == 200 * MiB + ring + kBlob, "the loan term is exactly 2 * lent");
    check(reserved_bytes(kLentMiB * MiB, ring, kBlob) == (2 * kLentMiB + kRingMiB) * MiB + kBlob,
          "the measured reserve: 2 * 6667 + 21 MiB + blob");

    // 3. The cap on the measured shape, and the residency trade the commit message states.
    const uint64_t old_reserve = kLentMiB * MiB + ring + kBlob;   // the one-loan term this replaces
    const uint64_t new_reserve = reserved_bytes(kLentMiB * MiB, ring, kBlob);
    const uint64_t cap_old = fill_cap_bytes(usable, old_reserve, kFloorMiB, 0);
    const uint64_t cap_new = fill_cap_bytes(usable, new_reserve, kFloorMiB, 0);
    check(cap_old / MiB == 25730, "the old one-loan cap was 25730 MiB");
    check(cap_new / MiB == 19063, "the refill-priced cap is 19063 MiB");
    check(cap_new * 100 / cap_old == 74, "the cut is -25.9%: 74% of the old cap stays resident");
    check(fill_cap_bytes(usable, new_reserve, 0, 0) == cap_new + kFloorMiB * MiB,
          "the reserve is ADDED to the floor, it never replaces it");
    check(fill_cap_bytes(usable, new_reserve, kFloorMiB, 1024) == 1024 * MiB, "STRATA_COLD_FILL_MAX_MIB still caps");

    // 4. THE IDENTITY k = 2 BUYS: the spare at the refill's peak does not move with the loan, and it is
    //    2 * blob + floor = 330.078 MiB.  Swept two ways: every loan that FITS on the measured pool,
    //    and the brief's full 1 GiB..16.3 GiB range on a 64 GiB pool (a 16 GiB loan twice over does not
    //    fit a 32746 MiB pool at all - saturation, not the identity, is what bounds the sweep there).
    check(kSpare / MiB == 330 && kSpare % MiB == 81920, "2 * blob + floor = 330.078 MiB (the 330.08 figure)");
    for (uint64_t mib = 1024; mib <= 15000; mib += 512)
        check(spare_at_peak(usable, mib * MiB, ring, kBlob, kFloorMiB) == kSpare,
              "the k=2 spare is 330.078 MiB at every loan that fits this pool");
    const uint64_t big_usable = 64 * 1024 * MiB;
    for (uint64_t mib = 1024; mib <= 16691; mib += 1024)
        check(spare_at_peak(big_usable, mib * MiB, ring, kBlob, kFloorMiB) == kSpare,
              "the k=2 spare holds over the 1 GiB..16.3 GiB loan sweep");
    const uint64_t peak = usable - spare_at_peak(usable, kLentMiB * MiB, ring, kBlob, kFloorMiB);
    check((peak + MiB - 1) / MiB == 32416, "the refill's peak stays 32416 MiB of the 32746 usable");

    // 5. k = 1 IS the defect and k = 3 is an over-reserve: the coefficient is 2, not "as much as fits".
    check(spare_at_peak_k(usable, kLentMiB * MiB, ring, kBlob, kFloorMiB, 1) == 0,
          "k=1 at the measured loan leaves no spare at the refill's peak (the refusal)");
    check(spare_at_peak_k(usable, 100 * MiB, ring, kBlob, kFloorMiB, 1) == kSpare - 100 * MiB,
          "k=1's spare falls one MiB per MiB of loan: it is not lent-independent");
    check(spare_at_peak_k(big_usable, kLentMiB * MiB, ring, kBlob, kFloorMiB, 3) == kSpare + kLentMiB * MiB,
          "k=3 fits but reserves a third loan nobody needs (spare = lent + 330.078)");
    check(spare_at_peak_k(big_usable, 16691 * MiB, ring, kBlob, kFloorMiB, 3) - 16691 * MiB == kSpare,
          "k=3's spare moves with the loan, so it over-reserves");

    // 6. THE cap == 0 CLAMP and the asymmetry it closes.  The two fillers read the SAME 0 in opposite
    //    ways: the store as NO CAP AT ALL (pool_expert_store.cpp:267 - arms 2/3 then fill until the pool
    //    REFUSES), the arm-1 loop as FILL NOTHING.  The clamp hands neither of them a 0.
    check(cap_zero_means_no_cap(0), "the store reads a 0 max_bytes as NO CAP (arms 2/3 would fill to the refusal)");
    check(!cap_zero_means_no_cap(1), "a 1-byte cap is a cap to the store");
    check(cap_zero_fills_nothing(0), "arm 1 reads a 0 cap as fill-NOTHING");
    check(!cap_zero_fills_nothing(1), "a 1-byte cap is a cap to arm 1");
    check(!fill_may_run(0), "the clamp: a 0 cap fills nothing on EVERY arm, and 0 never reaches the store");
    check(fill_may_run(1) && fill_may_run(cap_new), "the clamp does not touch a cap that fits");
    check(fill_cap_bytes(usable, usable, kFloorMiB, 0) == 0, "reserved == usable clamps to a skipped fill");
    check(fill_cap_bytes(usable, usable + MiB, kFloorMiB, 0) == 0, "reserved > usable does not wrap");
    check(fill_cap_bytes(usable, usable - 512 * MiB, kFloorMiB + 1024, 0) == 0,
          "a slack that eats the whole cap clamps to 0 too");

    // 7. The threshold the clamp guards.  reserved_bytes() is the only reserve the engine can build, so
    //    the k=1 threshold is not a function call - it is the same equation at k=1, and it is exactly
    //    twice the shipped one: one loan zeroed the cap at 31.955 GiB, 2 * lent zeroes it at 15.978 GiB.
    const uint64_t thresh2 = ((kUsableMiB - kRingMiB) * MiB - kBlob) / 2;   // k=2: reserved == usable
    const uint64_t thresh1 = (kUsableMiB - kRingMiB) * MiB - kBlob;         // k=1: the old threshold
    check(thresh1 == 2 * thresh2, "the halving: the k=1 threshold is exactly twice the shipped one");
    check(thresh1 / MiB == 32722 && thresh2 / MiB == 16361,
          "the thresholds are 32722 MiB = 31.955 GiB and 16361 MiB = 15.978 GiB");
    check(fill_cap_bytes(usable, reserved_bytes(thresh2, ring, kBlob), 0, 0) == 0 && !fill_may_run(0),
          "at the shipped threshold the cap is 0 and the fill is skipped, not unbounded");
    check(fill_cap_bytes(usable, reserved_bytes(thresh2 - MiB, ring, kBlob), 0, 0) > 0,
          "one MiB below the threshold the cap is still positive");
    check(fill_cap_bytes(usable, reserved_bytes(6667 * MiB, ring, kBlob), kFloorMiB, 0) > 0 &&
              fill_cap_bytes(usable, reserved_bytes(5008 * MiB, ring, kBlob), kFloorMiB, 0) > 0,
          "the observed loans (4.89 / 6.64 GiB) still fill: the hazard is latent, not live");

    std::printf("cold_fill_reserve_test: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
