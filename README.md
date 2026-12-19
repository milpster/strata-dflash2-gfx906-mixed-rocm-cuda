<h1 align="center">Strata · gfx906 mixed-GPU fork</h1>

<p align="center"><sub>A fork of <a href="https://github.com/Niko1221/Strata">upstream Strata</a> ·
MIT · fork-only code lives here, upstream stays the base</sub></p>

**What this fork is, in one table:**

| | |
| --- | --- |
| **Upstream Strata** | Runs large AI models on one PC by spreading them over the graphics card, RAM and SSD. Desktop app, terminal app, OpenAI/Anthropic-compatible server. |
| **What this fork adds** | An AMD **gfx906** engine that is built and run, a **second NVIDIA card** that carries experts beside it, a **conversation cache that survives a restart**, gfx906 guards, and a **HIP-side DFlash2** drafter. |
| **Base** | upstream `54828c7efb` (6 Nov 2026), the tail of the 0.2.11 line |
| **Runs on** | AMD Radeon VII / MI50-class cards (gfx906) as the engine; optionally an NVIDIA card as the expert helper |
| **Maturity** | helper path: correctness validated on a real rig, **no end-to-end speedup measured yet** |

## Fork vs upstream

| Capability | Upstream Strata | This fork | Where |
| --- | --- | --- | --- |
| **Expert helper on a second NVIDIA card** | none | `strata-expert-helper`: a CUDA process that owns that card's expert VRAM and computes routed experts for the engine over a local socket. The engine shares no memory with it and maps no CUDA runtime. | grep `expert_helper` over the whole tree: **15 files here, 0 at the base and 0 at upstream's tip**; [docs/MIXED_GPU_HELPER.md](docs/MIXED_GPU_HELPER.md) |
| **Mixed AMD + NVIDIA runtime** | one vendor per machine | AMD engine keeps its device, the NVIDIA card serves expert rows and the drafter; two channels so prompt and decode do not queue behind each other | [docs/MIXED_GPU_HELPER.md](docs/MIXED_GPU_HELPER.md#two-channels-opt-in) |
| **Conversation cache** | RAM | RAM **and a disk tier**: park, restore after a restart, streaming reuse, and the skip reasons reported | [src/core/conversation_disk_cache.cpp](src/core/conversation_disk_cache.cpp), [docs/DETAILS.md](docs/DETAILS.md#conversation-cache) |
| **DFlash2 drafter** | CUDA, a SYCL port in the base, an Inkling2 HIP path at the tip | a **gfx906 HIP port** of the DFlash2 drafter (`dflash_inco`) and its runtime, for the Qwen3.8-Flash-Next path | [docs/DFLASH2_INCO.md](docs/DFLASH2_INCO.md), [src/core/dflash_runtime.cpp](src/core/dflash_runtime.cpp) |
| **gfx906 (Radeon VII)** | a build option | the target the engine is run on, with its own guards: VRAM low-line, swap-in depth, finite-row checks, read-once | include/strata/core/{vram_guard,swapin_depth,finite_rows,read_once}.hpp |
| **Host RAM pool** | managed pool | plus relief: drops helper-held expert pairs on request - 4,116 of 4,116 pairs, 6.24 GiB handed back | [bench/ab-v0210/out/RESULTS-relief-fix.md](bench/ab-v0210/out/RESULTS-relief-fix.md) |

Every fork feature is opt-in. No setup, preset or launch plan starts a helper on its own.

## How it relates to upstream

| | |
| --- | --- |
| **Base commit** | `54828c7efb`, 6 Nov 2026 - the last commit of upstream's 0.2.11 line, the tree layout with `src/ include/ serve/` |
| **Upstream today** | same product, restructured tree (`app/ engine/ terminal/`), newer serving and model work |
| **Port to that tree** | staged on branch `port-0218`: it builds and its lane and default test pairs pass with the devices hidden - **it has never been booted** |
| **Upstream fixes** | upstream's own PRs are ported into this tree's serve path after measurement, so this tree carries fixes its base commit does not have |
| **Divergence** | fork files only: the expert helper, the disk cache, the DFlash2 HIP path, the gfx906 guards. Everything else is upstream's |

## How it performs

Measured on this fork's own rig: **2x Radeon VII (gfx906) as the engine, one RTX 3080 as the optional helper,
62 GiB RAM, 262,144-token context.** Numbers from other machines: [community benchmarks](docs/COMMUNITY_BENCHMARKS.md).

| What | Result |
| --- | --- |
| A 239,663-token prompt | read in 814.6 s (**294.2 tokens/s**), 0 non-finite rows, answered |
| A conversation reused in the same run | 240,158 tokens reused + 18 read in **393 ms** |
| A conversation restored after a restart | 239,641 tokens from disk in **32.7 s** |
| One agent session on one boot | 138 requests, largest prompt 100,291 tokens, `timeouts=0 fallbacks=0` |
| The NVIDIA helper | 1,972 expert rows verified, 0 timeouts, 0 fallbacks - **34.68 tokens/s without the helper against 33.40 with it: no speedup yet** |
| RAM handed back by the pool relief | 4,116 of 4,116 expert pairs (6.24 GiB) |

What it does not do yet: the helper adds card capacity and a second compute path, not speed. It is a
prototype: one rig, opt-in, NVIDIA-only.

## Who it's for

| You have | What you get |
| --- | --- |
| **An AMD Radeon VII / MI50-class card (gfx906)** | an engine that is built, run and measured on that silicon, with the guards and fixes it needed |
| **An AMD engine and a spare NVIDIA card** | the expert helper: the NVIDIA card carries routed experts beside the AMD engine, and the engine survives the helper being late, absent or killed |
| **Long conversations and restarts** | a disk conversation cache: 239,641 tokens back in 32.7 s instead of a full re-read |
| **You want the serving and cache work first** | the fork's cache, streaming and pool changes, with the measurements that decided each default |

If you have no AMD card and no interest in the mixed path, upstream Strata is the shorter road.

## How does it work

| Part | Job |
| --- | --- |
| Graphics card | attention, routers, KV cache, and the experts asked most often |
| RAM | every expert, and a pool that can hand memory back |
| Processor | the experts the card does not hold, computed beside it |
| SSD | the n-gram lookup table, and here also parked conversations |
| **NVIDIA card (this fork)** | the experts the engine hands to the helper |

The base explanation: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md), [docs/DETAILS.md](docs/DETAILS.md#how-it-works).

## Build and run

| Want | Do |
| --- | --- |
| The NVIDIA helper | `cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_EXPERT_HELPER=ON` then `cmake --build build-cuda --target strata-expert-helper strata -j2` |
| The mixed pair | helper first, then the engine with `--expert-helper-socket`; the order matters and is documented |
| The gfx906 engine | `-DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906` |
| The DFlash2 drafter | `./setup.sh --setup --drafter dflash2 --dflash2-quant q8` |
| The whole procedure | [docs/MIXED_GPU_HELPER.md](docs/MIXED_GPU_HELPER.md#start-it-by-hand-stop-it-by-hand) |

## Docs

| I want | Go to |
| --- | --- |
| The mixed path, channel by channel | [docs/MIXED_GPU_HELPER.md](docs/MIXED_GPU_HELPER.md) |
| The DFlash2 drafter | [docs/DFLASH2.md](docs/DFLASH2.md) · [docs/DFLASH2_INCO.md](docs/DFLASH2_INCO.md) |
| Cache, context, API, switches | [docs/DETAILS.md](docs/DETAILS.md#conversation-cache) |
| Numbers from other machines | [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md) |
| Upstream's own speed tables (not this fork's) | [docs/MODELS.md](docs/MODELS.md#speed-on-your-own-pc) |
| The upstream product, install and models | [docs/INSTALL.md](docs/INSTALL.md) · [docs/MODELS.md](docs/MODELS.md) |
| How to contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |
| The facts behind this page | [AGENTS.md](AGENTS.md) · [docs/AI_REFERENCE.md](docs/AI_REFERENCE.md) |

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (one line per public supporter, newest last; copy a line and change the GitHub name in all four places) -->
<a href="https://github.com/ryan4yin"><img src="https://github.com/ryan4yin.png?size=96" width="48" height="48" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://github.com/themactep.png?size=96" width="48" height="48" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://github.com/macintog.png?size=96" width="48" height="48" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://github.com/bisonbet.png?size=96" width="48" height="48" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://github.com/vizv.png?size=96" width="48" height="48" alt="vizv" title="vizv"></a>
<!-- supporters:end -->

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a> · <a href="docs/MEDIA_KIT.md">media kit</a>.</sub>
