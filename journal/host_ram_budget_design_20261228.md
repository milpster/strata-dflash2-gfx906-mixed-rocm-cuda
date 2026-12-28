host RAM budget for the NemoChonk GGUF engine - implementation design
date 2026-12-28, repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge
citations: every line number below is a commit ef5d2de63d number, checked with "git show ef5d2de63d:<file>".
These are NOT current HEAD numbers: HEAD is 74d8132013, a probe commit that adds its own lines and rewrites
one comment block. The body cites the design base and never labels those numbers HEAD. To translate base
numbers to HEAD:
  nc_engine.cu     <=3717 +0 | 3718-4049 +8 | 4054 +7 | 4061-4426 +35 | 4427-5220 +42 | >=5221 +45
                   (base 4050-4053 and 4055-4060 are inside rewritten hunks: cite the range, not a line)
  nc_main.cpp      <=186 unchanged  | 187-943 +12  | 944-983 +13   | >=984 +27
  nc_engine.hpp    <=96 +0 | 97-430 +6 (new dflash2_probe_device_state) | 431-433 rewritten comment
                   (starts at HEAD :437, nothing cites it) | >=434 +7
                   (base :100-121 NcStats = HEAD :106-127; base :123-142 NcPlacementSummary = HEAD :129-148;
                   :42 unchanged)
  nc_gguf.hpp, nc_http_server.hpp and both CMakeLists files: genuinely unchanged, so those citations hold
scope: design only. No code was changed. All line numbers are nc_engine.cu unless a file is named.
Files cited: nc_engine.cu, nc_engine.hpp, nc_main.cpp, nc_gguf.hpp, nc_http_server.hpp, engine/CMakeLists.txt
and engine/src/nemochonk/pack/CMakeLists.txt.

0. what the operator asked for
   A fixed cap on host RAM used by routed-expert host arenas. Experts that fit in VRAM plus the cap stay
   resident; the rest are read on demand from the GGUF pread descriptor per lookup. Opt-in, fail closed,
   and with the flag unset the engine must behave and print exactly as today.

1. CLI
   flag: --host-experts-gb F      (name mirrors --vram-experts-gb; ncx uses --ram-gib, NemoChonk does not reuse it)
   default: -1 (unset). -1 = no budget = today's behaviour, byte identical.
   allowed values: exactly -1, or F > 0. F = 0, F < -1, NaN, inf, garbage are argument errors.
   unit: GiB (1024^3), same as --vram-experts-gb / --vram-reserve-gb.
   meaning: GLOBAL cap in bytes on the sum of every MoeLayerWeights::host_arena_bytes over all MoE layers,
   on all GPUs, including the MTP MoE layer. It is not per layer and not per GPU. See section 3.
   what it does NOT cap: the pinned and device staging buffers, the dense weights, the KV cache, per-call
   temporaries, the expert profile table. A budget of 24 GiB can therefore sit beside about 128 MiB of pinned
   staging plus the same in VRAM (4.7 computes it).

   the goal this serves: a working, speedy NemoChonk running beside Qwen4 on this 62 GiB box. With 24 GiB the
   host arena can hold every expert that is not in VRAM, so nothing has to be read from disk during a step
   (section 11 has the arithmetic and a worked command line). The placement order below exists for exactly that
   case: experts that must compute on the host come first, VRAM residents only take what is left.

   nc_engine.hpp, NcEngineOpts, next to vram_experts_cap_gib (nc_engine.hpp:42, HEAD :42, same line):
       double host_experts_cap_gib = -1.0;   // --host-experts-gb: GiB cap on the summed host expert arena, <0 = no cap

   nc_main.cpp help text, next to the --vram-experts-gb entry (nc_main.cpp:125, inside print_usage):
       "  --host-experts-gb F    Cap the host RAM expert arenas (all MoE layers together) in GiB; experts past
        the cap are read from the GGUF on demand (-1 = no cap, default)\n"

   nc_main.cpp parse, next to the --vram-experts-gb branch (nc_main.cpp:880, inside the argument loop):
       else if (a == "--host-experts-gb") {
           double v = 0.0;
           if (!parse_f64_safe(nx(), v)) {
               std::fprintf(stderr, "ERROR: --host-experts-gb needs a number of GiB (-1 = no cap), got '%s'\n", nx().c_str());
               return 2;
           }
           opts.host_experts_cap_gib = v;
       }
   with a new helper beside parse_f32_safe (nc_main.cpp:59-67), used instead of std::atof because atof cannot
   fail:
       bool parse_f64_safe(const std::string& s, double& out) {
           if (s.empty()) return false;
           errno = 0; char* end = nullptr;
           const double v = std::strtod(s.c_str(), &end);
           if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
           out = v; return true;
       }

   argument-level refusal, after the parse loop with the other cross-flag checks (nc_main.cpp:950-991), so the
   order of the flags does not matter, exit 2:
       if (opts.host_experts_cap_gib != -1.0 && !(opts.host_experts_cap_gib > 0.0)) {
           std::fprintf(stderr, "ERROR: --host-experts-gb needs a positive number of GiB, or -1 for no cap, got %g\n",
                        opts.host_experts_cap_gib);
           return 2;
       }
   messages, exit 2:
       "ERROR: --host-experts-gb needs a number of GiB (-1 = no cap), got 'X'"      (not a number / NaN / inf)
       "ERROR: --host-experts-gb needs a positive number of GiB, or -1 for no cap, got V"   (0, negative, <-1)

   refusals that need the model, exit 1 through the existing load path (nc_main.cpp:1050-1052
   prints ERROR loading engine and returns 1). These are stated as exit 1 on purpose, because the expert
   geometry (packed bytes per expert) only exists after the GGUF tensor table is parsed:
       budget smaller than every needed expert of the model (section 5, case B)
       --host-experts-gb with a safetensors checkpoint (section 5, case F)

   no auto mode. Operator asked for a fixed amount; an automatic keep-free-RAM mode (like ncx --ram-gib auto)
   is deliberately out of scope. One number, one meaning.

   interactions, all allowed, none refused:
       --vram-experts-gb  independent. Lowering it moves more experts into the host tier; whatever the host
                          budget cannot hold is streamed. The budget never borrows VRAM and never raises it.
       --gpus 2 / --peer-device  peer experts are never charged to the budget (they never get a host copy),
                           the peer slot count is unchanged (:2275-2276) and the in_peer exclusion
                           (:2305) still keeps them out of the arena.
       --promote N (N > 0)  allowed. A promoted overflow expert gets a VRAM slot and reads from the file, it
                          does not consume the host budget (section 4.6).
       --promote 0        allowed. Overflow experts stay streamed forever, nothing is ever promoted, and every
                          VRAM resident is Exempt from the arena (skip_host_for_vram), so phase 2 is empty.
       --elastic 1        unchanged and composes: the skip_host_for_vram condition at :2280-2281
                          is not replaced, the budget applies to whatever host set remains. HIP still refuses
                          --elastic earlier (:1198-1200), untouched.

2. today's shape (what the change sits on)
   host arena        MoeLayerWeights::host_arena + host_arena_bytes (nc_engine.cu:341-343), per MoE layer.
                     Sized and filled in two loaders: GGUF gguf_load_moe_experts_placed (:2260-2394) and
                     safetensors load_moe_experts_placed (:1700-1877).
   file path         NcGgufDir keeps one read-only fd per shard (:610-624) and read_raw does a
                     bounds-checked pread loop (:717-748). read_slice / read_tensor are const and safe to
                     call from several threads. gguf_read_one_expert (:2239-2258) reads one expert into a
                     caller buffer; for MXFP4 it reads into two temporaries and converts to OCP.
   accessors         host_w1_p / host_w1_s / host_w2_p / host_w2_s (:373-376, in MoeLayerWeights) return
                     host_arena.get() + slices[e].offset with no null or sentinel guard.
   consumers         decode per-token path :2795-2806 builds a CpuExpertGroup from those pointers and pushes
                     it into plan.cpu_groups; prefill path :2983-2996 does the same in 8-token groups; the
                     GPU cold-PCIe path :3200-3267 memcpy's from host_w1_p into a pinned stage; the LRU
                     promotion path :3309-3358 memcpy's from host_w1_p(cand) into h_promo_ring[ri]; the
                     load-time VRAM upload :2338-2344 (GGUF, memcpy at :2343) and :1812-1815 (safetensors,
                     memcpy at :1814) copy from
                     host_w1_p for every VRAM slot when !skip_host_for_vram.
   hot order         per layer, hot_counts comes from the merged expert profile
                     (impl_->eprof_counts, read at :5365-5366 and passed per layer at :5433-5435 as
                     hot_ptr). exp_order = iota(0..E-1) then std::stable_sort by hot_counts desc
                     (:2265-2270 GGUF, :1719-1724 safetensors): hottest first, ties in ascending expert
                     index, fully deterministic. nc_assign_vram_peer_slots then takes the head of that order
                     for VRAM and peer slots. This is the order the host budget must reuse.
   staging           h_promo_ring[8] pinned, one per GpuCtx, allocated only when promote_thresh > 0
                     (:5073-5078), each buffer max_eb_total bytes.
                     Cold stage (:5084-5161 in full), only when the 2 ms PCIe probe
                     passes and Tmax >= 32: per GpuCtx COLD_STAGE_BUFS = 2 buffers, and each of the two gets
                     four pinned host arrays (h_cold_stage[cslots*max_eb_total], h_cold_groups, h_cold_tok,
                     h_cold_wt, the latter three sized max_tk = Tmax * num_experts_per_tok, :5138-5144) and
                     four device arrays (d_cold_stage, d_cold_groups, d_cold_tok, d_cold_wt, :5145-5148), plus
                     two events per buffer. The host arrays are page-locked, so the cost is real RSS that
                     cannot be swapped out. Slot count clamp(32 MiB / max_eb_total, 4, 32) (:5137).
                     With --promote 0 and no cold stage, none of it exists today.

3. budget accounting (global, deterministic)
   One shared counter in Impl:
       struct NcHostBudget {
           bool     set = false;              // --host-experts-gb given
           uint64_t cap_b = 0, used_b = 0;   // cap in bytes, arena bytes already planned
           uint64_t host_only_experts = 0, host_only_resident = 0,   // phase 1 counts
           uint64_t vram_copy_experts = 0, vram_copy_resident = 0,   // phase 2 counts
           uint64_t host_only_resident_bytes = 0, vram_copy_resident_bytes = 0,
           uint64_t streamed_experts = 0, streamed_b = 0;            // phase 1 misses and their bytes
           int      layers_applied = 0;
           uint64_t remaining() const { return !set ? UINT64_MAX : (cap_b > used_b ? cap_b - used_b : 0); }
           void absorb(const NcHostArenaLayout& lay) {   // the only writer besides the ctor, called by the loader
               used_b += lay.arena_bytes;
               host_only_experts       += (uint64_t)lay.needed_host_only;
               host_only_resident      += (uint64_t)lay.resident_host_only;
               host_only_resident_bytes+= lay.resident_host_only_bytes;
               vram_copy_experts       += (uint64_t)lay.needed_vram_copy;
               vram_copy_resident      += (uint64_t)lay.resident_vram_copy;
               vram_copy_resident_bytes+= lay.resident_vram_copy_bytes;
               streamed_experts        += (uint64_t)(lay.needed_host_only - lay.resident_host_only);
               streamed_b              += lay.total_host_only_bytes - lay.resident_host_only_bytes;
               layers_applied          += 1;
           }
       };
   host_only_*  phase 1: experts with no VRAM slot and no peer slot (they must run on the host or stream)
   vram_copy_*  phase 2: VRAM-resident experts that today also get a host copy as the promotion source
   cap_b = (uint64_t)(opts.host_experts_cap_gib * 1073741824.0) when the flag is set and > 0, set = true.
   Ownership rule, one place: the loader is the only writer. It takes remaining(), plans (4), allocates, then
   calls absorb(layout), which adds its own arena_bytes and every per-phase count. The caller at :5447 keeps
   accumulating host_arena_bytes into total_ram_bytes for the existing report and MUST NOT touch host_budget, so
   used_b cannot be counted twice and no caller has to recompute a total from a vector.
   The loop at :5378-5451 walks GPUs in order, blocks in order and pushes the MTP layer last (:5390), so the
   sequence is fixed and the split of the budget over the layers is reproducible run to run. A layer may take
   the whole remainder; later layers then stream. This is deliberate and reported (section 8): ranking experts
   across layers is not meaningful (each layer's experts are separate parameters) and cross-layer profile
   ranking is out of scope for this change.

4. placement
   New CUDA-free header engine/include/strata/nemochonk/nc_host_expert_budget.hpp holds the whole decision so
   an offline test can run it (section 7). Contents:

   struct NcHostExpertClass {
       enum Kind : uint8_t { HostOnly = 0,   // no VRAM slot, no peer slot: runs on the host or streams
                             VramCopy = 1,   // has a VRAM slot and today also gets a host copy (promotion source)
                             Exempt   = 2 }; // peer expert, or VRAM slot with skip_host_for_vram: never in the arena
   };
   VramCopy exists only when promote_thresh > 0 and not every expert fits in VRAM+peer: with --promote 0 the
   existing skip_host_for_vram rule (:2280-2281) already marks every VRAM resident Exempt, so phase 2 is empty
   and the budget covers host-only experts only. The classification reuses that rule verbatim; it does not
   change it.
   struct NcHostExpertSizes { uint64_t total, w1_packed, w1_scale, w2_packed; };   // one per expert, bytes
   struct NcHostArenaLayout {
       std::vector<uint64_t> w1_off, s1_off, w2_off, s2_off;   // SIZE_MAX = not resident
       std::vector<uint8_t> resident;
       uint64_t arena_bytes = 0;
       // per-phase counts and bytes, both totals and residents, so no caller has to recompute them
       int needed_host_only = 0,    resident_host_only = 0,    needed_vram_copy = 0,    resident_vram_copy = 0;
       uint64_t total_host_only_bytes = 0, resident_host_only_bytes = 0,
                total_vram_copy_bytes = 0, resident_vram_copy_bytes = 0;
   };
   streamed_host_only = needed_host_only - resident_host_only, and its bytes are
   total_host_only_bytes - resident_host_only_bytes. Both derive from the layout, never from a caller local.
   NcHostArenaLayout nc_plan_host_arena(const std::vector<NcHostExpertSizes>& size,   // index = expert
                                        const std::vector<uint8_t>& klass,          // NcHostExpertClass::Kind
                                        const std::vector<int>& hot_order,          // exp_order, hottest first
                                        uint64_t budget_bytes,                      // UINT64_MAX = no cap
                                        uint64_t align = 64);

   algorithm, exact - two phases, host-only experts always win:
     a. If no expert is HostOnly or VramCopy, return an all-SIZE_MAX layout with arena_bytes 0. No refusal for
        an empty needed set (see 5, case A).
     b. phase 1, HostOnly experts, in hot_order: if align_up(cursor, align) + size[e].total fits in
        budget_bytes, select e and advance the cursor; else skip e and keep going (skip-if-not-fit).
        This phase comes first because these experts have nowhere else to run: an expert that misses the
        arena computes on the CPU pool or, with a budget, streams from the GGUF per lookup.
     c. phase 2, VramCopy experts, in hot_order, against what phase 1 left: same rule, same skip-if-not-fit.
        These have a VRAM slot already; the host copy only saves a file read when the LRU later evicts them and
        then needs them (4.6). Losing them costs speed on eviction churn, never correctness.
        Rationale for the order: without it, hot order mixes both classes, hot VRAM experts take arena bytes,
        and the experts that must run on the host are pushed into streaming even though the budget would have
        held every one of them (section 11: 24 GiB holds all 7672 host-only experts with 0.12 GiB left over).
     d. skip-if-not-fit is chosen over stop-at-cap because expert sizes vary (mixed K-quant and MXFP4 in one
        model) and stopping would leave a hole no smaller later expert can use. FileExpertSource does the same
        (engine/src/core/expert_source.cpp:4421-4434). Ties in hot_order keep ascending expert index, because
        exp_order is std::stable_sort over iota (:2265-2270), so the result is deterministic with and without a
        profile.
     e. assign offsets in ascending expert index over the selected set (never in hot order), so that with
        budget_bytes >= the full needed size the produced offsets are byte-for-byte today's layout, including
        the 64-byte alignment at :2315. Expert 0, when selected, keeps offset 0; that is valid because
        residency is decided by the sentinel SIZE_MAX, not by 0.
        w1_off = cursor; s1_off = w1_off + w1_packed; w2_off = s1_off + w1_scale;
        s2_off = w2_off + w2_packed; cursor = align_up(cursor + total, 64).
     f. every non-selected expert, and every Exempt expert, gets SIZE_MAX in all four offset fields.
        This covers peer experts and skip_host_for_vram VRAM residents too: their offsets used to be 0
        (:2305-2307, safetensors :1753-1755), which aliases expert 0's real slice. No consumer reads them
        today (each is guarded by the same in_peer / in_vram predicate), so writing SIZE_MAX changes no
        behaviour, and it makes a wrong read impossible instead of silently returning expert 0.

   4.1 accessors stay the only place with a null rule (nc_engine.cu:373-376)
       const uint8_t* host_w1_p(int e) const {
           const auto& s = slices[(size_t)e];
           if (!host_arena || s.w1_off == SIZE_MAX) return nullptr;
           return host_arena.get() + s.w1_off;
       }
       host_w1_s / host_w2_p / host_w2_s identical with s1_off / w2_off / s2_off. host_w1_s and host_w2_s keep
       their existing nullptr for K-quant (fmt != MXFP4), which is already checked at every use.
       NEVER pread inside a getter: a getter is called from the shape of the routing plan and must not block
       or allocate. All file reads go through the explicit helpers in 4.2.
       New predicate on MoeLayerWeights, used by every consumer instead of pointer sniffing:
           bool host_resident(int e) const {
               return host_arena && slices[(size_t)e].w1_off != SIZE_MAX;
           }

   4.2 one blob helper, used at every host_w1_p touch site that needs bytes
       bool read_expert_blob(const MoeLayerWeights& m, int e, uint8_t* dst, std::string& err,
                          bool count_stats = true) const {
           if (m.host_resident(e)) { std::memcpy(dst, m.host_w1_p(e), m.eb.total()); return true; }
           try {
               if (!gguf_read_one_expert(m, e, cfg_, dst, err)) return false;
           } catch (const std::bad_alloc&) {
               err = "out of memory reading expert " + std::to_string(e) + " from the GGUF ("
                     + std::to_string(m.eb.total() >> 20) + " MiB blob)";
               return false;
           }
           if (count_stats) {
               stats_.host_file_streams += 1;
               stats_.host_file_stream_bytes += m.eb.total();
           }
           return true;
       }
       (Impl member, next to gguf_read_one_expert :2239.) It reproduces the exact bytes a resident slice holds:
       gguf_read_one_expert already writes the packed OCP layout for MXFP4 and the raw K-quant layout, so a
       streamed expert and a resident expert are bit identical, which is what the parity test in section 7
       checks.

       why the try/catch is not decoration: for MXFP4 gguf_read_one_expert allocates two std::vector<uint8_t>
       per call (:2247, sized raw_w1 and raw_w2) for the block-format read it then converts. On a 3.19 MiB
       expert that is a transient of the same order as the expert itself, every streamed expert, at request
       time. A throw would escape a bool-returning API and take down the request with an uncaught exception
       instead of a named error, so the catch is part of the mechanism, not a nicety. It is also the only
       request-time reader of the file, so the two NcStats counters in it count exactly the streamed reads
       (section 8). It is not the only reader: the loader's fill loop calls gguf_read_one_expert directly and
       does not touch these counters, which is why the report does not use them for load figures.

       format guard (fail closed, no silent CPU fallback): the resident cold path only accepts MXFP4 or
       K-quant slices (:2932 tests m.slices[0].fmt), and a streamed expert reaches the GPU staging kernel, so
       the same restriction must be asserted for the streamed set rather than assumed. In read_expert_blob's
       non-resident branch, before the read:
           const ExpertFmt f = m.slices[(size_t)e].fmt;
           if (f != ExpertFmt::MXFP4 && f != ExpertFmt::KQUANT) {
               err = "expert " + std::to_string(e) + ": format cannot be streamed with --host-experts-gb";
               return false;
           }
       No expert can be non-resident today with any other format (the loaders set the format per model, MXFP4
       or K-quant, :2224-2230), so this guard never fires on a supported model and refuses instead of computing
       a wrong number on an unsupported one.
       A CPU fallback was rejected: it would silently change which engine path a streamed expert takes, and the
       whole point of the budget is one predictable path.

   4.3 GGUF loader change (gguf_load_moe_experts_placed, :2260-2394)
       before the offset loop, right after nc_assign_vram_peer_slots (:2286-2289):
           std::vector<NcHostExpertSizes> hs((size_t)E);
           std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
           for (int e = 0; e < E; ++e) {
               hs[(size_t)e] = {m.eb.total(), m.eb.w1_packed, m.eb.w1_scale, m.eb.w2_packed};
               klass[(size_t)e] = (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram))
                                  ? NcHostExpertClass::Exempt
                                  : (in_vram[(size_t)e] ? NcHostExpertClass::VramCopy
                                                        : NcHostExpertClass::HostOnly);
           }
           const uint64_t left = host_budget.remaining();   // UINT64_MAX when no cap
           const NcHostArenaLayout lay = nc_plan_host_arena(hs, klass, exp_order, left, 64);
       then the offset loop (:2302-2315) becomes a plain copy of lay, and:
           m.host_arena_bytes = lay.arena_bytes;
           if (lay.arena_bytes > 0) {
               try { m.host_arena.reset(new uint8_t[(size_t)lay.arena_bytes]); }
               catch (const std::bad_alloc&) {
                   err = "host expert arena allocation of " + std::to_string(lay.arena_bytes >> 20) +
                         " MiB failed; lower --host-experts-gb";
                   return false;
               }
           }
           host_budget.absorb(lay);   // the loader is the only writer (section 3)
       the parallel host fill loop (:2320-2336) skips on !lay.resident rather than on the old predicate (the
       excluded branches at :2305-2307 no longer write 0: the HostExpertSlice default is already SIZE_MAX), and
       the VRAM upload loop (:2338-2344) no longer assumes host_w1_p is non-null: a VRAM slot whose host
       slice is past the budget is read through read_expert_blob into the existing 16-expert stage, so the
       format guard, the bad_alloc catch and the single reader are the same as everywhere else. The resident
       branch keeps today's direct memcpy, so the default path adds no copy:
            for (int s = 0; s < m.vram_slots; ++s) {
                const int e = m.slot_to_expert[(size_t)s];
                const uint8_t* src = m.host_w1_p(e);            // nullptr when not resident (4.1)
                if (src == nullptr) {
                    std::string lerr;
                    if (!read_expert_blob(m, e, load_stage.data(), lerr, /*count_stats=*/false)) {
                        err = lerr; return false;
                    }
                    src = load_stage.data();
                }
                NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), src, m.eb.total(), cudaMemcpyHostToDevice));
           }
       load_stage is the existing 16-expert staging vector of the skip_host_for_vram branch (:2347,
       used at :2348-2367); it is declared one scope up so both branches can use it.
       This is the site Oracle 3 named: with --promote > 0 a VRAM-resident expert also needs a host slice,
       and that slice may be past the budget.

       is phase 2 needed at all for correctness? No. A VramCopy expert whose host slice is missing is still
       correct: if it is evicted it becomes a streamed expert and the two reads that follow (next use, or the
       re-promotion) come from read_expert_blob. Phase 2 exists to keep the eviction/promotion cycle cheap, and
       under a 24 GiB budget it is not exercised at all, because phase 1 uses 23.88 GiB and VRAM experts keep
       their copy as long as it fits (section 11). Concretely, with the budget set and !skip_host_for_vram, an
       expert may now be VRAM-resident and host-null, which is why the upload loop must branch (above) instead
       of assuming a slice.

   4.4 safetensors loader
       The flag is GGUF only: load() refuses it for a safetensors checkpoint (section 5, case F), right after
       impl_->is_gguf is set (:4318), before any expert allocation. The twin loader (:1700-1877)
       therefore never sees a budget: it keeps its code path, its ordering and its sizing unchanged.
       One sentinel rule for both loaders, deliberately: the excluded branch of the safetensors twin
       (:1753-1755) gets the same treatment as the GGUF one (:2305-2307) and writes SIZE_MAX into w1_off /
       s1_off / w2_off / s2_off instead of the current 0. Its fill loop already skips exactly those experts
       (:1782), so that part needs no edit. This is required for consistency, not optional: the new
       host_resident(e) predicate (4.1) reads SIZE_MAX, so leaving 0 in the safetensors excluded slices would
       make host_resident() true for a peer or skip_host_for_vram expert whenever the arena is non-null, i.e. a
       silent behaviour change in the default (flag-unset) path. The change is guarded by the pre-existing
       in_peer / in_vram predicates and no consumer reads an excluded slice today, so it is a
       no-behaviour-change edit, reviewed as such.
       Recorded as a deliberate limit, not an oversight: the on-demand read mechanism in 4.5 is built on the
       GGUF pread descriptor, and a safetensors reader with per-expert pread would be a separate device.

   4.5 on-demand fetch
       One mechanism for every T, reusing the cold-PCIe staging that already exists, so there is exactly one
       code path for streamed experts and it is the GPU path, not the CPU path (parity, section 7):
       - planning: an expert whose slice is not resident is pushed into plan.cold_pcie instead of a
         CpuExpertGroup. Decode, the else branch at :2793-2812:
             } else {
                 stats.cpu_expert_misses++;
                 if (m.host_resident(e)) {
                     <the existing CpuExpertGroup block, :2795-2806, unchanged>
                 } else {
                     plan.cold_pcie.push_back({e, {{0, wt}}});   // token 0, this weight
                 }
                 <the existing promote-candidate block, :2807-2811, unchanged>
             }
         Prefill, the per-expert bucket loop at :2976-2999: today the PCIe decision at :2978 already sends
         a bucket to plan.cold_pcie when use_pcie_cold and the format matches, and otherwise builds CPU groups.
         With a budget the test becomes: if !m.host_resident(e) push the bucket into plan.cold_pcie regardless
         of use_pcie_cold (the overflow must run somewhere), else keep the existing :2978 decision verbatim.
         The bucket is already std::vector<std::pair<int32_t,float>>, the same element type plan.cold_pcie
         expects, so no copy or conversion is needed in either path.
       - gate :2929-2932 stays exactly as it is for resident cold experts, and overflow experts bypass it by
         being appended to plan.cold_pcie in the planning step above, not by relaxing the gate:
             const bool use_pcie_cold = (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_tc_ok(g.sm_version) &&
                                        !m.pinned_mxfp4_no_host && !m.slices.empty() &&
                                        (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
         (:2929-2932; m.slices[0].fmt, not a per-expert fmt, so a mixed-format layer would be judged by
         expert 0. The streamed set is guarded per expert in read_expert_blob instead, 4.2.)
         and in the execution loop at :3200-3267 the source line :3218 becomes:
             std::string rerr;
             if (!read_expert_blob(m, e, h_stage_base + off, rerr)) { err = rerr; return false; }
         instead of std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total()).
         The gate on nc_tc_ok is a performance gate for resident cold experts; overflow experts are admitted
         regardless, because the grouped MXFP4 and K-quant kernels are compiled on HIP too (only the wmma
         variance is NVIDIA-only). This keeps the design usable on this box's gfx906 (nc_tc_ok is false there).
       - ordering and safety: the read happens after cudaEventSynchronize(g.ev_cold_compute[buf]) at the top
         of the batch loop (:3209) and before the cudaMemcpyAsync on g.copy_stream, so no read ever runs into
         a buffer the GPU still reads. The pinned stage is only touched by the inference thread, which is
         serialised per request (the HTTP server accepts and serves one connection at a time,
         nc_http_server.hpp:782-790, the accept loop), so a per-GpuCtx stage is thread safe without a lock.
       - one consumer for both shapes: plan.cold_pcie is executed in finish_moe_routed (:3200-3267) regardless of
         use_grouped_gpu, so the decode (T = 1, non-grouped) branch needs no separate mechanism: it pushes
         {e, {{0, wt}}} and the same loop stages, uploads and runs it with max_cg >= 1. Hard guard: that loop
         steps by g.cold_stage_slots, so if plan.cold_pcie is non-empty while g.cold_stage_slots == 0 the call
         fails closed with "expert <e> is streamed but no cold staging buffer exists" instead of looping forever.
         Load guarantees the buffers (4.7), so this guard is defensive only.
       - decode cost: a non-resident decode expert costs two preads (w1, w2) plus, for MXFP4, two conversion
         temporaries (gguf_read_one_expert :2248-2250), all synchronous on the inference thread. It is not
         interruptible: a STOP or client disconnect is honoured at the next request boundary, not inside a
         read. Stated in risk R1.
         This path is the fallback, not the plan: with the two-phase order (4 b-c) and a 24 GiB budget on the
         NemoChonk slot count, it never runs in a step, because phase 1 covers every host-only expert (11). It
         only runs when the budget is deliberately smaller than the host-only total.

   4.6 promotion of an overflow expert (:3309-3358)
       :3341 becomes
           std::string perr;
           if (!read_expert_blob(m, cand, g.h_promo_ring[ri], perr)) { err = perr; return false; }
       after the existing event query at :3319, so the ring slot is free before it is written. Nothing is
       written into host_arena: promotion never grows the budget. The victim scan and the slot bookkeeping at
       :3319-3356 are unchanged: the victim slot is released, the promoted expert gets a VRAM slot at
       commit (:2618-2631) and its host slice stays non-resident. When the promoted expert is later evicted
       (expert_to_slot back to -1) it returns to the streamed set and is read from the file again. A victim
       that was itself an overflow expert needs no special case, it simply loses its slot and streams.
       The case phase 2 decides: a VRAM expert that was never given a host slice (budget ran out in phase 2, or
       only because it was hot at load) is evicted, then promoted again. :3341 reads it from the GGUF into
       h_promo_ring exactly as for any overflow expert, so the cycle stays correct with no host copy. That is
       the answer to "do we still need phase 2 for promote>0": no, only for its speed.

   4.7 guaranteed staging (Oracle 5)
       - promotion ring: unchanged rule and unchanged line (:5073-5078), only when promote_thresh > 0. With
         --promote 0 it does not exist and nothing may assume it.
       - cold stage, the part that needs care. Today the whole allocation sits inside one gate at base
         :5084-5085 (Tmax >= 32 && nc_tc_ok && max_eb_total > 0 && !blocks.empty()), with the PCIe probe
         deciding enable_cold_stage inside it (:5085-5134) and cold_min_t 32/512. Three consequences the flag
         must handle explicitly, not by widening the gate:
           (a) the flag needs the stage at any T, including T = 1, and on HIP where nc_tc_ok is false;
           (b) forcing the stage through the same gate also forces the probe to be skipped, which changes the
               resident-cold perf path on NVIDIA: with the flag on and T >= 32, resident cold experts would
               take the PCIe path with cold_min_t still 32 (:5083) without any bandwidth measurement. That is
               a behaviour change of the default flags, so the structure must separate them;
           (c) the existing code silently disables the stage when an allocation fails: :5148-5152 sets
               ok_cold = false and clears err, :5157 then skips the assignment, and the run continues with no
               stage at all. That is exactly the silence that must become a refusal when the flag is set.
         concrete structure, replacing the single gate with two decisions:
             // 1) perf path exactly as today, untouched, including the probe and cold_min_t
             const bool hw_ok = (Tmax >= 32 && nc_tc_ok(g.sm_version) && impl_->max_eb_total > 0 &&
                                 !impl_->blocks.empty());
             bool enable_cold_stage = false;
             int  cold_min_t = 32;
             if (hw_ok) { ...existing pcie_cold_mode / peer_device / probe block, :5085-5134, verbatim... }
             // 2) the overflow path: a stage is mandatory when a budget is set and anything can overflow
             const bool forced = (opts_.host_experts_cap_gib > 0.0) && !enable_cold_stage;
             if (forced && pcie_cold_mode == 0) { err = "...STRATA_PCIE_COLD_PREFILL=0 with --host-experts-gb..."; return false; }
             if (forced) { enable_cold_stage = true; cold_min_t = 32; }
             // 3) allocation, one block, unchanged sizes and failure handling, with the failure now fatal
             //    when opts_.host_experts_cap_gib > 0
         so the probe still runs and still prints its line on this box's NVIDIA paths, cold_min_t is unchanged
         for the perf path, and the env override is honoured by a refusal instead of a silent CPU fallback.
         On HIP the hw_ok gate is false, the probe does not run and its print does not appear: the observable
         difference with the flag set is exactly the new staging buffers, which the report line names.
       - slot count: the existing clamp has an undefined-behaviour trap once the floor depends on the model.
         std::clamp(x, lo, hi) with lo > hi is UB, and num_experts_per_tok can exceed 32, so:
             const int floor_sl = std::max(4, cfg_.num_experts_per_tok);
             const int cslots   = std::min(std::max((int)((32ULL << 20) / impl_->max_eb_total), floor_sl), 32);
         is used instead: never UB, and one decode step (num_experts_per_tok experts) needs no second batch.
         A model with more than 32 experts per token therefore batches twice per step; that is bounded and
         correct, and the alternative (a larger stage) is a size trade the next GPU window can measure.
       - failure: when the flag is set, an allocation failure in :5136-5160 is a load refusal with the buffer
         name in the message, not ok_cold = false. Silence here means every overflow expert has nowhere to run.
       - cost when the flag is set, stated accurately (the old draft said one buffer of 32 MiB; it is two of
         each, and the host ones are page-locked so they count as unswappable RSS):
           per GpuCtx, COLD_STAGE_BUFS = 2, each buffer:
             pinned  h_cold_stage[bi] = cslots * max_eb_total                     (~32 MiB at the clamp)
             pinned  h_cold_groups/tok/wt = max_tk * (sizeof(GpuExpertGroup) + 4 + 4)
             device  d_cold_stage/groups/tok/wt, the same byte counts as their host twins
           so roughly 2 * (32 MiB pinned + ~32 MiB VRAM + max_tk * 48 B) per GPU: GpuExpertGroup is 40 B
           plus the tok and wt words (4 + 4). At the 3.18694 MiB expert and 8 experts per token with Tmax = 8
           the max_tk term is about 12 KiB, so the stage dominates: roughly 64 MiB pinned and 64 MiB VRAM per
           GPU. The arena cap does not cover it and the report line does not pretend it does (section 8;
           index 18 in section 12).

   4.8 CUDA graph capture
       No host read may enter a capture. pre_dispatch (:6023-6071) only enqueues queue_moe_router and
       queue_moe_shared, neither of which touches a host arena slice, and the capture itself
       (run_segment :1026-1045, used at :6071-6075) never contains a read. Every new read lives in
       sync_and_dispatch_moe (which begins with cudaEventSynchronize(g.ev_router), a host wait that could never
       be captured) or in finish_moe_routed (after the capture has ended). The planner runs once at load, not
       per step. So --cuda-graph stays usable with a budget, and a streamed expert inside a graph segment is
       impossible by construction rather than by care.

5. fail-closed matrix
   A  flag set, nothing needs a host slice (all experts in VRAM+peer, or --promote 0 with all in VRAM):
      no HostOnly and no VramCopy expert, layout all SIZE_MAX, arena_bytes 0, no refusal, no staging needed but
      allocated (cheap), report line says 0 host-only, 0 vram copies, 0 streamed.
      Note the staging is still allocated, because the need is decided per GPU at load and an empty needed set
      there is a legitimate configuration, not a reason to fight the report.
   B  flag set, budget < the smallest expert that has to be resident-or-streamed (phase 1), model wide:
      The HostOnly set only exists once vram_slots and peer_vram_slots are known (slots_per_layer at
      :5402-5408, peer sizing at :5351-5359), and the per-expert split comes from nc_assign_vram_peer_slots
      (:2286, inside the loader). The refusal therefore cannot sit before the placement loop: by :5429 the
      dense weights, the KV caches and the MTP dense weights (:4704-5021) and the expert pools are allocated.
      B1 (chosen) inside the per-GPU MoE loop, on the line after slots_per_layer and peer_slots_per_layer are
         final (:5402-5408 and :5351-5359) and before that GPU's first gguf_load_moe_experts_placed call (:5439).
         SUPERSEDED by section 13 (2026-12-28): the rule below compares the cap with the model-wide smallest
         needed expert, never remaining(); an exhausted remainder plans zero resident experts and streams. The
         text below is kept as the history of the design decision, not as the current rule.
         It is exact and needs no slot assignment, because the class split is the loader's own rule (:2280-2281):
             const int  peer_sl  = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
             const bool skip_hfv = (g.elastic_exp_vmm.chunks() == 0) &&
                                   ((slots_per_layer + peer_sl >= cfg_.num_experts) || (opts.promote_thresh <= 0));
             if (!skip_hfv && !gpu_moes.empty()) {   // with skip_hfv every expert is exempt: nothing needed
                 uint64_t min_eb = UINT64_MAX;       // gpu_moes already holds the MTP layer (:5390)
                 for (auto& pr : gpu_moes) min_eb = std::min<uint64_t>(min_eb, pr.first->eb.total());
                 if (host_budget.remaining() < min_eb) {
                     err = nc_host_budget_zero_fit_error(host_budget.cap_b, host_budget.remaining(), min_eb);
                     // 7.2 case 4 pins the planner contract; the refusal states cap, remaining and min_eb,
                     // so a later GPU with an empty remainder refuses honestly instead of claiming that the
                     // whole budget is below one expert
                 }
             }
         Two reasons this is exact rather than a guess: with skip_hfv false no expert is exempt, so the needed
         set is non-empty and its smallest member is the smallest expert of the MoE layers on this GPU; with
         skip_hfv true the needed set is empty and the budget must not be refused (case A). Because the budget is
         global and spent in load order, remaining() (cap_b - used_b, section 3) is the honest number, not cap_b:
         a later GPU with nothing left refuses cleanly instead of loading an arena of zero bytes.
         (Both sentences are superseded by section 13: a later GPU with nothing left plans all-sentinel offsets and
         streams through the cold pread, with no arena to allocate and no refusal.)
         No host arena for this GPU exists at the moment of the check: it sits before the loader's arena new, so a
         refusal has nothing to free and load() unwinds through the existing error path (nc_main.cpp:1050-1052,
         exit 1). The same holds for the staging refusal in 4.7 and for the safetensors refusal in case F.
      B2 (equivalent, coarser, not chosen) one check before the placement loop with the model-wide bound
         vram_slots_per_moe + peer_slots_per_layer < num_experts and the global smallest expert; it cannot see
         the elastic case per GPU and it has to recompute the loader's predicate, so it only duplicates B1.
   C  flag set, some layers fit and later layers do not: not an error, that is the overflow. Reported.
   D  pread failure at load time (resident fill :2319-2336, VRAM upload :2338-2344): existing behaviour,
      err = pread message, load returns false, exit 1.
   E  pread failure at request time (decode, prefill, promotion): read_expert_blob returns false, the error
      propagates as a failed forward (section 6), the request aborts with the pread message. Never a silent
      wrong number: the failing expert contributes nothing and the forward returns false.
   F  safetensors checkpoint: load() refuses right after impl_->is_gguf is set (:4318 sets it, :4319-4325
      open the checkpoint), before any expert work:
          err = "--host-experts-gb needs a GGUF checkpoint; this model is safetensors";
      exit 1.
   G  allocation failure: std::bad_alloc on new uint8_t[arena] is caught (4.3) and turned into an error; the
      staging allocation failure is a load refusal (4.7). No partial arena is kept.
   H  --promote > 0 and an overflow expert is promoted: allowed, reads from the file into h_promo_ring, takes a
      VRAM slot, does not enter the arena. On later eviction it streams again (4.6).
   I  NVMe read error, short read, shard missing: read_raw already bounds-checks and reports
       "pread failed on GGUF shard ..." (nc_gguf.hpp:734, in the pread loop at :730-736); that message
       reaches the request error.
   J  invalid argument values: exit 2 at parse (section 1).

6. error channel and request abort (Oracle 7)
   Both MoE phases are void today: sync_and_dispatch_moe (:2687) and finish_moe_routed (:3152). Change both to
       bool sync_and_dispatch_moe(..., std::string& err);
       bool finish_moe_routed(..., std::string& err);
   and propagate at the three call sites:
       MTP :3396-3397   if (!sync_and_dispatch_moe(...)) return false;  (run_mtp_batch is already void: give it
                        a std::string& err out-parameter and propagate into run_mtp_step and its callers
                        :6139-6146, :6287, :6465-6495)
       prefill/decode :6093-6096   if (!...) { err = ...; return false; }   // before cur_pos_ += chunk (:6111)
   Because a failed read can happen after the chunk already wrote KV and GDP rows, forward_input_impl records
   a poisoned state before returning, using the RAII poisoning pattern of the DFlash2 ForwardFailure guard at
   :5924-5934 (the forward_failed flag at :5694-5698 is reuse_prefix's read of a session flag, not the
   pattern to copy):
       impl_->forward_poisoned = true;   // plus the failing position in the message
   Every later forward_* call fails immediately with
       "engine state poisoned by a failed expert read at position N; reset_state() and prefill again"
   Where the check sits, exactly:
       trunk (prefill and decode): sync_and_dispatch_moe / finish_moe_routed are called at :6093-6096,
       before cur_pos_ += chunk at :6111, so a failure returns false with the position untouched.
       MTP: run_mtp_step / run_mtp_batch are called at :6139-6146, AFTER that increment, so "abort before
       advance" does not hold there. The MTP path relies on the poison instead: step_mtp_impl checks
       forward_poisoned at its top (beside the tap gate at :6213, which is the same "refuse before side effects"
       slot) and returns false, and every later forward refuses too.
       reset_state() (:5567) clears the flag (it already resets KV and GDP), so recovery is one explicit reset.
       This never fires today, so the unset path gains no behaviour.

7. tests
   7.1 CUDA-free header: engine/include/strata/nemochonk/nc_host_expert_budget.hpp
       nc_parse_host_experts_gb(const std::string&, double&, std::string&)  -> -1 or > 0 accepted, else message
       nc_plan_host_arena(...)                                             -> layout (4)
       nc_host_budget_report_line(...)                                     -> std::string, exact wording
       nc_host_budget_below_one_expert(uint64_t cap_b, uint64_t min_eb_model)     -> bool (section 13)
       nc_host_budget_zero_fit_error(uint64_t cap_b, uint64_t min_eb)              -> std::string (section 13
            dropped the remaining_b argument, so the message names the cap and the expert, never a remainder)
   7.2 C++ host test: engine/tests/nemochonk/test_host_expert_budget.cpp
       Registered twice, exactly like test_prefill_chunk:
         engine/CMakeLists.txt host section (pattern at :1639-1648)
             if(NOT TARGET test_host_expert_budget AND
                EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/nemochonk/test_host_expert_budget.cpp")
               add_executable(test_host_expert_budget tests/nemochonk/test_host_expert_budget.cpp)
               target_include_directories(test_host_expert_budget PRIVATE include)
               target_compile_features(test_host_expert_budget PRIVATE cxx_std_20)
               target_link_libraries(test_host_expert_budget PRIVATE strata_warnings)
               add_test(NAME test_host_expert_budget COMMAND test_host_expert_budget)
             endif()
         engine/src/nemochonk/pack/CMakeLists.txt -> nemochonk_add_test(test_host_expert_budget) beside the
         other always-available entries (:315-322).
       cases:
         1  budget = full needed bytes: offsets byte-equal today's ascending-index 64-byte layout, expert 0 at
            offset 0, no SIZE_MAX anywhere
         2  budget caps: only the hot head is resident, the tail is SIZE_MAX
         3  skip-if-not-fit: a big hot expert that does not fit is skipped and a smaller colder one fills the
            hole
         4  zero-fit planner output: nothing fits, every offset SIZE_MAX, arena_bytes 0, resident_count 0
            (the planner accepts it and the loader accepts it too: a later GPU or layer whose remainder is small
            plans this layout and streams. The loader refuses only a cap below the model-wide smallest needed
            expert, 5 B1 as amended by section 13)
         5  hot order: ties keep ascending expert index; the order is identical with and without a profile
            (no profile = 0..E-1)
         6  exempt (peer, vram+skip) never charged and always SIZE_MAX
         7  variable sizes: layer sum <= budget, cursors aligned to 64
         8  empty needed set: no refusal, empty layout
         9  parse: -1 accepted, 0/negative/NaN/inf/garbage refused with the message
         10 report line text for a known layout (pins the wording)
         11 two-phase priority: all host-only experts are resident before any VramCopy expert gets a byte; a
            host-only expert never loses to a hotter VramCopy expert
         12 24 GiB fit: 7672 host-only experts of 3.18694 MiB need 23.88 GiB, all resident, overflow 0, and
            only the leftover 0.12 GiB goes to VramCopy experts
         13 a tighter budget that cannot hold all host-only experts spends nothing on VramCopy experts and
            reports the streamed remainder
       NC unit-test target nc_unit_test (engine/src/nemochonk/CMakeLists.txt:226-239) gains the same planner
       checks through the header so a single-GPU nc_unit_test run covers the helper as well.
   7.3 pytest: tests/terminal/test_nemochonk_host_expert_budget_flag.py, same shape as
       tests/terminal/test_nemochonk_tensorfold_flag.py (compiles a tiny driver against the header and RUNS it,
       then pins the wiring in the sources):
         helper cases 1-13 above, for real; then source pins:
           nc_main.cpp contains the --host-experts-gb parse branch using parse_f64_safe, and the after-loop
           refusal with return 2
           nc_engine.hpp has host_experts_cap_gib = -1.0; nc_main.cpp print_usage mentions -1 = no cap
           nc_engine.cu: accessors guard on SIZE_MAX, read_expert_blob exists, the VRAM upload at :2343
           calls it with count_stats=false, the cold source line :3218 calls it, the promote line :3341
           calls it, the staging force block and the report print both sit inside an
           if (opts.host_experts_cap_gib > 0.0) guard, and the flag never appears in the safetensors
           loader (load_moe_experts_placed, :1700-1877); the refusal sits right after is_gguf is set
           (:4318)
   7.4 what cannot be host tested, needs the next GPU window:
         streaming correctness per expert (streamed vs resident GPU result identical)
         the cold stage allocation and the forced path on this box's gfx906, where nc_tc_ok is false on HIP
         promotion of an overflow expert and its later eviction
         end to end: a run with --host-experts-gb <small> producing a coherent reply, and the memory
         (RSS, VRAM, swap) figures that go with any speed claim, per the box rules
         default parity: a run without the flag, compared byte for byte against the current build's output
         for the same prompt and seed

8. reporting
   One line, stderr, only when the flag is set, printed with the other load lines (:5526-5560, the block
   that ends at :5559), after them and inside the same quiet guard, as its own if:

     [nc] Host expert budget: 24.00 GiB | host-only 7672/7672 resident (23.88 GiB) | vram copies 38/6664
          (0.12 GiB, promotion source) | arena 24.00 GiB total | streamed 0 experts (0.00 GiB)

   Fields, in this order: budget GiB (the cap given); phase 1 residents / phase 1 total and their GiB; phase 2
   residents / phase 2 total and their GiB; arena GiB actually allocated, which is the sum of every
   host_arena_bytes over all layers, so it is what the process really maps and what the cap actually limited;
   streamed count and streamed GiB (the expert bytes that will be read on demand). New NcPlacementSummary
   fields (nc_engine.hpp:123-142, HEAD :129-148): host_budget_set, host_budget_gib, host_host_only_experts,
   host_host_only_resident, host_vram_copy_experts, host_vram_copy_resident, host_streamed_experts,
   host_streamed_gib.

   Overflow is reported, never silent: streamed > 0 in the line above is the overflow count. A budget that
   leaves nothing overflowing prints 0 and that is the intended 24 GiB case.
   Unchanged: the Loaded line (:5532) and the per-GPU/Total lines (:5537-5559), including expert_ram_gib
   (:5455), which keeps meaning "bytes actually allocated in host arenas" and therefore already reflects a
   budget. With the flag unset no new line is printed and no existing line changes, so default output stays
   byte identical.

   Counters for measurement, NcStats (nc_engine.hpp:100-121, HEAD :106-127) plus reset():
      uint64_t host_file_streams = 0;        // one per expert blob read at request time
      uint64_t host_file_stream_bytes = 0;
   They are not printed by any existing path (no bench column, no stats line change), so the bench and
   stats output stay byte identical; they exist for the next GPU window and for the tests.

9. exact touch list
   engine/include/strata/nemochonk/nc_host_expert_budget.hpp   new, CUDA free (planner, parse, messages, report)
   engine/src/nemochonk/nc_engine.hpp
      :42   NcEngineOpts::host_experts_cap_gib = -1.0
      :100-121  NcStats host_file_streams / host_file_stream_bytes + reset (:115-120)   [HEAD :106-127]
      :123-142  NcPlacementSummary host_budget_* fields                               [HEAD :129-148]
   engine/src/nemochonk/nc_engine.cu
      :341-343  MoeLayerWeights: host_resident(e) predicate
      :373-376  four accessors: null on !host_arena or SIZE_MAX
      :1700-1877 safetensors loader: no budget path (flag refused at :4318). The excluded branch
                (:1753-1755) changes 0 -> SIZE_MAX so the sentinel rule is the same in both loaders; its
                fill skip (:1782) already matches and is untouched
      :316-322  HostExpertSlice defaults w1_off/s1_off/w2_off/s2_off = SIZE_MAX, so a slice nobody placed is
                never readable by accident; both loaders' excluded branches then stop writing 0
                (GGUF :2305-2307, safetensors :1753-1755)
      :2239-2258 read_expert_blob added beside gguf_read_one_expert
      :2260-2394 planner replaces the offset loop (klass per expert from in_peer / in_vram / skip_host_for_vram);
                bad_alloc guard; per-phase budget accounting; resident fill skips on !resident; VRAM upload via
                read_expert_blob with a shared 16-expert stage
      :2618-2631 commit_moe_promotions unchanged
      :2687, :3152  both become bool + std::string& err
      :2793-2811 decode: else branch, resident -> CpuExpertGroup (:2795-2806), else plan.cold_pcie
      :2976-2999 prefill: same branch (the PCIe decision at :2978, the CPU groups at :2981-2997)
      :3200-3267 :3218 read via read_expert_blob
      :3309-3358 :3341 read via read_expert_blob, never into arena
      :3361-3410 run_mtp_batch / run_mtp_step gain err out-param
      :4318 (impl_->is_gguf = is_gguf_path, the refusal goes right after it) safetensors refusal
      :4880 / :4946 / :4997 / :5006 the dense-only MoE loader calls (GGUF :4880 and :4997, safetensors :4946
                and :5006); the min_needed pre-check sits later, in the per-GPU placement loop (5 B1)
      :5073-5078 promo ring unchanged (gated on promote_thresh > 0 at :5073)
      :5084-5161 cold stage: perf gate and probe kept verbatim (:5084-5135), the forced path added after it,
                slot floor = num_experts_per_tok without std::clamp UB, allocation failure is a refusal
      :5390 (MTP layer last), :5433-5435 (hot_ptr per layer), :5438-5440 (both loader calls), :5447
                (total_ram_bytes), :5449 (end of the loop); the loader itself owns host_budget (section 3)
      :5530-5560 existing prints unchanged (Loaded :5532, per-GPU and Total :5537-5559); the new line is a
                separate if after them
      :5924-5934 the poisoning pattern to copy (ForwardFailure); :5694-5698 is reuse_prefix reading a session
                flag, not the pattern
      :6093-6096 propagate false before cur_pos_ += chunk (:6111); set forward_poisoned
   engine/src/nemochonk/nc_main.cpp
      :39-67   parse_f64_safe, modelled on parse_i32_safe (:39) and parse_f32_safe (:59-67)
      :125-186 help text (the --vram-experts-gb entry at :125 inside print_usage is the neighbour to copy)
      :880-899 parse branch area (the --vram-experts-gb branch at :880 is the neighbour to copy)
      :950-991 after-loop refusals (model dir :950-954, cross-flag blocks :955-991), exit 2
   engine/CMakeLists.txt                 test_host_expert_budget registration (:1639-1648 pattern)
   engine/src/nemochonk/pack/CMakeLists.txt   nemochonk_add_test(test_host_expert_budget)
   engine/src/nemochonk/nc_unit_test.cpp     planner checks via the header
   engine/tests/nemochonk/test_host_expert_budget.cpp   new
   tests/terminal/test_nemochonk_host_expert_budget_flag.py   new

10. risks and open questions for Oracle
   R1  A synchronous pread per streamed expert puts NVMe latency straight into the decode step (two preads per
       expert, no overlap with the mixer). Correct but slow; a read-ahead pool or an async ring is a follow-up
       gated on a measurement, not part of this change. On this box the OS page cache will hold a small model's
       overflow set, so a first measurement must name cache state.
   R2  The budget is spent layer by layer in load order, so early MoE layers take their host-only experts and
       a late layer can find the budget gone. The two-phase order fixes the within-layer priority (section 4),
       not the cross-layer one; cross-layer ranking mixes separate parameter sets and is out of scope. Confirm a
       layer-by-layer split is acceptable, and note that at 24 GiB it does not bite, because every host-only
       expert of every layer fits.
   R3  Overflow experts now run on the GPU staging path instead of the CPU pool. This is the parity choice, but
       it changes the CPU/GPU overlap profile at a small T and can be slower than CPU when PCIe is the
       bottleneck. The cold-stage probe's bandwidth gate is bypassed for them.
   R4  Writing SIZE_MAX into the offsets of peer and skip_host_for_vram experts changes internal values that
       today are 0. Every reader was audited (:2305, :2343, :3218, :3341, :2799, :2987) and none reads them
       unguarded, but the change should be reviewed as "no behaviour change" rather than assumed.
   R5  Cold stage floor of num_experts_per_tok raises pinned memory when the flag is set: COLD_STAGE_BUFS = 2
       pinned buffers plus 2 device buffers (4.7). On the 3.18694 MiB expert with 8 experts per token that is
       about 64 MiB pinned and 64 MiB VRAM per GPU, unchanged by Tmax. Confirm the floor against
       "slots >= 1, batch twice at decode", which halves the pinned cost and adds a second staged batch.
   R6  Poisoning on a failed read is a new failure surface in code the unset path also runs (the flag never
       trips it). Review that the flag really cannot be set by any other route.
   R7  make -1 the only "off" spelling, or also accept "auto"/"off"? The design says numbers only, so that a
       typo cannot silently mean "no limit".
   R8  open question: should the report line also appear in --info? Design says no: --info does not load expert
       weights and cannot know the placement.
   R9  the 24 GiB coexistence figures (3.18694 MiB per expert, 14336 slots, 6664 VRAM, Qwen4 16.35 GiB RSS +
       1.44 GiB swap, 62.15 GiB RAM) are operator numbers from earlier windows. They must be re-measured in the
       GPU window before any claim is written, per the box's measurement rules: a speed claim never travels
       without its memory cost, and the game/Qwen4 coexistence profile is the venue the claim is judged in.
   R10 phase 2 makes the arena hold a duplicate of VRAM-resident weights when budget allows (today that is the
       default with --promote > 0, so nothing changes at 24 GiB). It is worth confirming that we want the
       duplicate at all rather than always streaming on eviction: dropping it would free 0.12 GiB here and up to
       20.7 GiB on a wider host budget, at the price of one pread pair per promotion.

11. target case: NemoChonk beside Qwen4 on this box
   11.1 the arithmetic (operator figures, to be re-measured in the GPU window, not assumed)
     expert size        3.18694 MiB packed per expert
     expert slots       14336 = every routed expert of every MoE layer
     VRAM slots         6664 (2 cards after dense + KV + scratch, --vram-experts-gb auto)
     host-only slots    14336 - 6664 = 7672, which is 7672 x 3.18694 MiB = 23.88 GiB
     So a budget of 24 GiB holds every host-only expert with 0.12 GiB left, and nothing streams during a step.
     With phase order 4 b-c that is exactly what happens: phase 1 takes 23.88 GiB and leaves 0.12 GiB, which
     phase 2 spends on 38 of the 6664 VRAM experts. Without the phase order, hot order would spend arena bytes
     on hot VRAM experts and push host-only experts into streaming, which is the needless overflow this
     design avoids.

   11.2 engine footprint beside Qwen4
     engine = host arena + about 2.0 GiB of everything else (dense, KV, scratch, staging, pinned rings)
     budget 24 GiB  ->  engine about 26.0 GiB
     Qwen4          ->  16.35 GiB RSS + 1.44 GiB swap  =  17.8 GiB
     total          ->  about 43.7 GiB of 62.15 GiB RAM, leaving about 18 GiB MemAvailable
     Well above any floor used on this box, and the reason 24 GiB is the number to demonstrate.

   11.3 worked command line, zero overflow
     strata-nemochonk --model <gguf> --serve --port 8009 \
         --host-experts-gb 24 --promote 3 --vram-experts-gb -1 --gpus 2 --peer-device 1
     expected load report, one line:
       [nc] Host expert budget: 24.00 GiB | host-only 7672/7672 resident (23.88 GiB) | vram copies 38/6664
            (0.12 GiB, promotion source) | arena 24.00 GiB total | streamed 0 experts (0.00 GiB)
     all 14336 experts placed (6664 VRAM + 7672 host), streamed 0, so no decode step touches the disk and
     the GPU staging path in 4.5 never runs. Per-layer detail is not printed; the sum is what the cap bounds.

   11.4 does phase 2 still matter for promote>0 correctness
     No. A VramCopy expert without a host slice is correct at every point: while resident it is read from VRAM,
     when evicted it streams, and when promoted again it is read from the GGUF into h_promo_ring (4.6). Phase 2
     only removes that read from the eviction/promotion cycle. With 24 GiB it is 38 experts, so the cycle is
     cheap anyway; with a tighter budget phase 2 disappears and promotion pays one pread pair per promote.

   11.5 what a smaller budget costs (the same command with --host-experts-gb 12)
     phase 1 fills 12 GiB with the hottest 3856 host-only experts (12 GiB / 3.18694 MiB), the other 3816
     host-only experts stream and phase 2 gets nothing, so every step that routes to a streamed expert does
     two preads. The report line says so in its streamed field, so an operator sees the cost before running a
     benchmark.

   11.6 what the 24 GiB line does NOT include (honest accounting)
     the cap covers host_arena_bytes only. The engine's real RSS also carries the pinned staging (4.7: about
     64 MiB pinned per GPU with the flag on), the dense weights and KV cache on the device, and the per-call
     read temporaries. 11.2 accounts for that as the ~2.0 GiB "everything else", so the doubling does not
     happen: arena 24.0 + 2.0 = 26.0 GiB, which is what the MemAvailable figure uses.

12. index against the Oracle pre-review constraints
   1  global cap            section 3, 1 (summed over every host_arena_bytes, MTP layer included)
   2  hot order/ties        section 4 b-e, 7.2 cases 5 and 11 (two-phase priority)
   3  load upload helper    section 4.3 (helper named read_expert_blob; reuses the 16-expert load stage)
   4  promote path          section 4.6
   5  guaranteed staging    section 4.7, 5G
   6  null guards/branches  section 4.1, 4.2 (format guard), 4.3, 4.5, 9
   7  error channel         section 6
   8  request abort         section 4.5 (synchronous, not interruptible), 5E
   9  thread safety         section 4.5 (pread is const and offset safe; per-call temporaries; no buffer held
                            across an event wait)
   10 peer handling         section 1, 4.3
   11 vram-experts-gb       section 1
   12 promote accounting    section 4.6, 5H
   13 elastic               section 1 (condition at :2280-2281 kept, HIP refusal at :1198-1200 untouched)
   14 safetensors           section 4.4, 5F
   15 zero-resident rule    section 5A / 5B
   16 exit codes and strtod section 1
   17 bad_alloc             section 4.3, 5G
   18 scope of the cap      section 1
   19 reporting             section 8
   20 parity                section 4.5, 7.4
   21 CUDA graph            section 4.8
   22 pure helpers + tests  section 7.1-7.3
   23 planner properties    section 4 a-f, 7.2 cases 1-7 and 11-13
   operator addendum        section 11 (coexistence with Qwen4, worked 24 GiB case, phase-2 answer)

13. amendment 2026-12-28 14:40 - the zero-fit refusal is about the cap, never the remainder
    hardware evidence
      out/nemochonk_window_20261228/legB_RESULT_refused_at_load.txt (window 20261228-nemochonk-budget-probe)
      boot 2026-12-28 13:56:15, --host-experts-gb 12, ctx 393216, 2 GPUs, binary sha fbb6f6b2...; boot_exit=1
      after 35 s, engine stderr in run/nemochonk-probe-8010.log:
        ERROR loading engine: --host-experts-gb: the host expert arena budget is too small for this model
        (cap 12.00 GiB, 0.00 GiB left, smallest needed expert 0.00 GiB); raise it or leave it unset
      Both figures print 0.00 GiB at %.2f, i.e. each is under about 5 MiB.

    root cause
      Section 5 B1 above put the refusal at "host_budget.remaining() < min_eb" with min_eb of the GPU being
      placed. remaining() is cap_b - used_b, and used_b is global and spent in GPU load order, so GPU 0's
      loader (gguf_load_moe_experts_placed) spent the whole 12 GiB cap first and GPU 1 then saw
      remaining() < its smallest expert and refused. Every finite cap therefore failed on two GPUs whenever
      the first GPU had more host-only experts than the cap could hold, which is exactly the configuration
      the flag exists for. The overflow mechanism (sentinel SIZE_MAX slices, read_expert_blob cold pread) was
      never reached, so 5 B1's "a later GPU with nothing left refuses cleanly" turned the feature's normal
      mode into a load error and contradicted section 1 ("budget smaller than every needed expert of the
      model") and section 11.5 ("phase 1 fills 12 GiB ... about 3816 stream, report streamed > 0").

    corrected rule
      The load refuses only when the cap cannot hold even one needed expert of the model, i.e.
      cap_b < min_eb over the WHOLE model. A GPU or layer whose share of the cap is already spent is not an
      error: it plans zero resident host experts (all four offsets SIZE_MAX, arena_bytes 0, resident_count 0)
      and its host-only experts stream through read_expert_blob on demand. The refusal message no longer names
      a remainder, because a remainder is not part of the rule.

    exact new code
      engine/include/strata/nemochonk/nc_host_expert_budget.hpp:212
        inline bool nc_host_budget_below_one_expert(uint64_t cap_b, uint64_t min_eb_model) {
            return min_eb_model != 0 && cap_b < min_eb_model;
        }
      the message helper lost its remaining_b parameter:
        nc_host_budget_zero_fit_error(uint64_t cap_b, uint64_t min_eb) ->
          "--host-experts-gb: the host expert arena budget is too small for this model
           (cap %.2f GiB, smallest needed expert %.2f GiB); raise it or leave it unset"
      engine/src/nemochonk/nc_engine.cu:5630-5645 computes host_min_eb_all once, before the GPU loop, over
      every MoE block's eb.total() and the MTP layer's:
        uint64_t host_min_eb_all = 0;
        if (impl_->host_budget.set) { for each block with ffn == FfnKind::MOE ... min; if (impl_->mtp.loaded) min }
      and the per-GPU check at :5697-5711 keeps only the empty-needed-set guard:
        if (!skip_hfv && nc_host_budget_below_one_expert(impl_->host_budget.cap_b, host_min_eb_all)) {
            err = nc_host_budget_zero_fit_error(impl_->host_budget.cap_b, host_min_eb_all);
            return false;
        }
      remaining() is still only the planner's budget (loader :2396 host_left = host_budget.remaining()), which
      is the intended behaviour: it decides residency, never a refusal.

    checked, unchanged by this amendment
      zero-remaining layer allocates no arena and fills nothing: the loader allocates only under
      "if (lay.arena_bytes > 0)" (:2420) and runs the fill loop under the same guard (:2432); host_arena stays
      null, so host_w1_p/host_resident are false for every expert and no host slice is populated wrongly.
      VRAM upload still happens for that GPU's slots: src == nullptr takes read_expert_blob into the 16-expert
      load stage (:2461-2470), so the VRAM copy is correct with no arena.
      staging stays guaranteed: host_budget_stage (:5364) is independent of the budget's remaining bytes and
      forces the cold stage whenever the flag is set and max_eb_total > 0, so a fully streamed layer has a
      stage (its hard guard at :3160 stays defensive).
      report line and counters stay exact: absorb() sums needed/resident/streamed from each layout, and a
      streamed layer now contributes resident 0 and streamed = its host-only count, so the printed
      "streamed N experts" is the true overflow. Determinism is unchanged: the model-wide minimum and the
      GPU/layer order are both fixed.
      the unset path is untouched: host_min_eb_all stays 0, the check is skipped, no new allocation, no new
      print.

    tradeoff deliberately kept (minimal fix)
      The cap is still spent in load order, so GPU 0 fills it hot-first and a later GPU streams everything it
      owns. At 12 GiB on this box that is GPU 0 ~3856 resident and GPU 1 all streamed, not a per-GPU split.
      A fairer split (per-GPU share of the cap) would put fewer experts on GPU 0 and some resident on GPU 1;
      it changes the hot order across separate parameter sets, is a placement policy decision, and is not part
      of this fix. The report line names the result (host-only residents, streamed count), so the cost is
      visible before any benchmark.

    tests added or updated for this amendment
      engine/tests/nemochonk/test_host_expert_budget.cpp
        case 14 refusal rule with a synthetic 3194 MiB example expert (not a model figure): cap 1 GiB refuses,
                 cap == min_eb does not, 12 and 24 GiB do not, min_eb 0 never refuses; the message names the cap
                 and the expert and no longer says "left"
        case 15 exhausted remainder: remaining 0 and remaining = min_eb - 1 both give arena 0, resident 0,
                 every offset SIZE_MAX, streamed = E (the exact 2026-12-28 shape)
        case 16 global sequence over 28 MoE layers of 512 experts at 12 GiB: layers fill until nothing is
                 left, every later layer streams with no refusal, used <= cap, resident + streamed = needed,
                 resident_bytes + streamed_bytes = the full expert bytes, and the report line prints those sums
      engine/src/nemochonk/nc_unit_test.cpp: same planner checks plus remaining 0 and the refusal rule
      tests/terminal/test_nemochonk_host_expert_budget_flag.py
        runs the refusal rule with the same synthetic 3194 MiB example expert (cap 1024/3194 MiB -> refuse;
         3194/3194 and 12288/3194 MiB -> accept; min_eb 0 -> accept),
        a layer that finds nothing left plans all sentinels, and pins the new source shape
          (nc_host_budget_below_one_expert(impl_->host_budget.cap_b, host_min_eb_all) inside the check,
          "remaining()" absent from that block, host_min_eb_all computed before the GPU loop over FfnKind::MOE
          and the MTP layer); it also drops the old "0.50 GiB left" and "left" pins.


14. amendment 2026-12-28 - --host-total-gb: a fixed cap on the engine's total planned host memory
    why
      The operator asked for a FIXED host RAM reservation independent of what the model needs, like q38fn.
      q38fn's reservation is a systemd-run --user --scope with MemoryMax/MemoryMin/MemorySwapMax (total RSS,
      model-independent); the engine's --memory-limit-mib only exports a smaller available and never fails an
      allocation. The --host-experts-gb flag caps only the summed expert host arenas (nc_engine.cu:2273-2297
      at the design base), not the process: leg B r2 measured an arena of 12.00 GiB with engine VmHWM 14.49 GiB
      (+2.49 GiB: token_embd 816 MiB, pinned staging, host transients). An arena cap therefore cannot promise a
      fixed host budget. The new flag is opt-in and does not redefine --host-experts-gb; with it unset the
      default path is byte-identical.

    CLI
      flag: --host-total-gb F      (default -1 = off; -1 or F > 0 only, same value rule as the arena cap)
      meaning: GLOBAL cap in bytes on the engine's total planned host memory: the summed expert host arena plus
      every non-arena host allocation the loader makes. The expert arena cap is DERIVED from what the non-arena
      allocations leave, so total host use cannot exceed F regardless of model shape. If --host-experts-gb is
      also given, the smaller of the two arena caps wins. If only --host-total-gb is given, it alone derives the
      arena (no separate arena flag needed).
      nc_engine.hpp:44   double host_total_cap_gib = -1.0;
      nc_main.cpp help next to --host-experts-gb (print_usage), parse arm after --vram-reserve-gb (:923-933),
      after-loop value check next to the arena check (:1069-1077), exit 2 on a bad value.
      nc_engine.cu:4577 refuses --host-total-gb on a safetensors checkpoint, same as the arena cap.

    what counts (planned non-arena host bytes, all from the loader's own computed sizes)
      fixed slack        nc_host_total_slack_bytes = 256 MiB (hpp:201), charged once at load start
                         (nc_engine.cu:4550). Documented, not measured per model: glibc malloc arenas and
                         free-list fragmentation, thread stacks (fill pool and CPU pool), page tables, and the
                         small run-time vectors the planner cannot size ahead of time.
      token embedding    tok_emb_raw bytes: vocab_size * row_bytes from the GGUF TensorInfo (or vocab*dim*2 for
                         safetensors), charged at nc_engine.cu:4841/4848.
      pinned staging     h_emb_stage (Tmax*H*2) and h_streams_bridge (Tmax*R*H*4), charged :4975-4976.
      per-GPU pinned     h_topk_ids/wts, h_latent_in/cpu, h_w1/s1/w2/s2_ptrs, h_task_tok/wt, h_groups,
                         h_router_d2h (sd2h_cap), h_task_pkt, h_group_pkt, h_latent_cpu_ring[CPU_OUT_RING],
                         charged per GPU at :5078.
      promotion ring     PROMO_RING * max_eb_total per GPU, charged :5362-5363.
      cold stage         COLD_STAGE_BUFS * (cslots*max_eb_total + max_tk*sizeof(GpuExpertGroup) +
                         max_tk*4 + max_tk*4) per GPU, charged :5458.
      peer context       peer pinned buffers when --peer-device is set, charged :5655.
      load transient     16 * max_eb_total (the 16-expert batch stage or the per-thread read buffers, one at a
                         time, freed before serving), charged at the planning point :5733.
      CPU pool buffers   CpuMxfp4Pool::inter_buf_, tls_out_, kq_x_q8_, kq_inter_q8_, sk_x_q8_ (grown on the
                         first CPU expert group, nc_cpu_mxfp4.cpp:1035-1057), charged at the planning point
                         :5737-5738 from nc_host_cpu_pool_bytes (hpp:210) with Tmax, K, L, I and the pool's
                         thread count (--cpu-threads or nc_auto_cpu_threads). Maxima over one chunk: n_tokens
                         <= Tmax, grouped tokens <= Tmax*K; the K-quant and S_K caches are both charged because
                         the expert format is only known after the layers load (upper bound). Block sizes are
                         pinned by static_assert in nc_cpu_mxfp4.cpp:607-609 (40 B, 128 B).
      suffix tables      SuffixDrafter hash tables + history when --lookup > 0, charged :5739-5742 from
                         SuffixDrafter::host_bytes (suffix_drafter.cpp:1805), capacity = max(max_ctx, 16384),
                         cap = next_pow2(2*capacity), two Slot tables (48 B/slot) under the v2 default.
      prefix checkpoints up to kMaxCheckpoints (4) snapshots: per GDP layer q/k/v conv + ssm state, saved last
                         hidden row, token vectors (<= max_ctx each, twice with MTP), charged :5749-5751 from
                         nc_host_prefix_checkpoint_bytes (hpp:222).
      host KV            does NOT exist on this engine: the KV cache is device-only (alloc_dsa_cache,
                         dev_alloc/VMM). Excluded and stated in the header.
      dense weights      device-only (gguf_upload_linear / upload_linear). Excluded.
      excluded, named in the header: the mmproj encoder host tensors (only with --mmproj, sized from a second
      GGUF), the DFlash2 draft host-mapped buffers (only with --dflash2-dir, planned inside the draft module),
      and the DFlash2 multi-GPU tap staging buffer (capture opt-in on a pair without peer access, allocated
      lazily at request time). With any of those opt-ins the planned total is a lower bound; the systemd
      scope's MemoryMax is the hard bound.

    derivation and refusal
      Every host allocation site calls NcHostBudget::charge(bytes, what, err) BEFORE allocating
      (nc_engine.cu:2299-2310): with a total cap set, a charge that would push total_used_b past total_cap_b
      refuses with nc_host_total_exceeded_error (hpp:288), naming the allocation, its size, the cap and what is
      already planned. At the planning point (nc_engine.cu:5732-5756, after the non-arena charges and before
      the GPU loop that allocates the arena):
        non_arena_b = total_used_b
        derived = nc_host_total_arena_cap(total_cap_b, non_arena_b, cap_b, experts_set)   (hpp:265)
                = min(explicit arena cap if set, max(0, total_cap_b - non_arena_b))
        binding_total = !experts_set || derived <= explicit arena cap
        cap_b = derived
      The arena planner then spends cap_b (remaining() is the min of the arena remainder and the total
      remainder). The load refusal (nc_engine.cu:5838-5844) uses the existing one-expert rule
      (nc_host_budget_below_one_expert) on the derived cap and picks nc_host_total_zero_fit_error (hpp:274,
      naming total cap, planned non-arena, derived arena and smallest expert) when the total cap binds, else
      the existing arena message. The report line (hpp:303-330, print site nc_engine.cu:5992) appends
      " | total X.XX / Y.XX GiB" (planned total / total cap) only when a total cap is set; the unset line is
      byte-identical to the pinned one. The cold stage is also forced when only --host-total-gb is set
      (host_total_stage, nc_engine.cu:5433), because the derived arena can stream.

    tests added
      engine/tests/nemochonk/test_host_expert_budget.cpp cases 18-23 (total value rule/parse, derivation
        including 12 GiB - 2.5 GiB = 9.5 GiB and both-flags-smaller and underflow-to-0, total zero-fit message,
        exceeded message, report suffix and unset byte-identity, per-request host buffer sizes): 23 cases OK.
      engine/src/nemochonk/nc_unit_test.cpp: the same total-cap checks and the per-request buffer helper checks
        in the host budget block.
      tests/terminal/test_nemochonk_host_expert_budget_flag.py: driver modes totalvalue/totalcap/totalzerofit/
        totalexceeded/reporttotal/poolbytes/cpbytes, 10 new cases (value rule, derivation, both refusals, report
        suffix, parse and validation placement, help text, header option, charge sites and derivation placement,
        header helpers and slack documentation, per-request charges, named exclusions).
