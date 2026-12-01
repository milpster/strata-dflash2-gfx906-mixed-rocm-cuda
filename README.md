<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="apps/host/public/brand/strata-lockup-dark.svg">
    <img src="apps/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> ·
  <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> ·
  <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> ·
  <a href="README.pl.md">Polski</a>
</p>

**Strata runs large AI models on your own computer.** A big model normally needs a server with hundreds of
gigabytes of graphics memory. Strata makes it fit on one PC by sharing the work across the graphics card, the
processor, the RAM and the SSD.

It comes in four parts, and you pick the ones you want:

| Part | What it is |
| --- | --- |
| **Desktop app** | A window with chat, files, a live preview and a monitor of your PC. One installer per system. |
| **Terminal app** | `strata launch` sets up a model, serves it and watches it. Made for scripts and AI agents. |
| **Server** | OpenAI- and Anthropic-compatible API on `http://127.0.0.1:8080`, so your coding tools can use the model. |
| **Engine** | The C++/CUDA/HIP/SYCL/Metal inference engine. Downloaded for your graphics card; no compiler needed. |

Strata's code is free and open source (MIT). Models and some parts have their own licenses.

![The Strata app: chat, files and a live preview in one window](docs/media/app-chat.png)

## What's new

- **DeepSeekV4.1-Flash-1017 in the app and the Terminal.** A very large model on a 12 GB card with 46 GB of
  RAM. Three ISTA-DAS sizes (239, 257 and 274 GB), a **Faster** or **Full quality** choice, 8K context by
  default and longer contexts up to 1M (not tested past 256K). NVIDIA RTX 30, 40 and 50 (Windows, Linux),
  Radeon AI PRO R9700 (Linux), Ryzen AI Max (Windows) and Apple Silicon with 64 GB or more (text only).
  [Model page](docs/MODELS.md#deepseek-v41-flash)
- **Pictures are on by default.** Qwen3.8-Flash-Next and Qwen3.6-35B-A3B read images, and so does DeepSeek
  V4.1-Flash. Under 24 GB of graphics memory the picture reader runs on the processor (about 3 s for a
  300-token picture on 8 cores); on a bigger card it runs on the card (0.1-0.5 s). `--vision off` turns it off.
  [Images](docs/DETAILS.md#images-vision)
- **Qwen3.6-35B-A3B**, a smaller model from the same maker: 35 billion parameters, 3 billion active per token,
  32 to 52 GB of RAM, reads pictures and serves several requests at once. [Model page](docs/MODELS.md#qwen36-35b-a3b)
- **Faster on small cards and Radeons.** On an RTX 3060 12 GB (Qwen IQ3_XXS, five paired runs) a story answer
  went from 46.2 to 53.1 tokens/s and code from 45.7 to 62.5. On one Radeon AI PRO R9700 (IQ3_S) decode at a
  32K context went from 64.9 to 85.1 tokens/s. [Release notes](docs/release-notes-0.2.7.md)
- **Two or more cards, with a role each.** Give every card **Main**, **Helper** or **Off**. On a layer split the
  first word after a 32K prompt arrived in 27.7 s instead of 141.8 s on two RTX A4000.
  [Multi-GPU](docs/MULTI_GPU.md)
- **Your coding tools in one command.** `strata connect` sets up Claude Code, Codex CLI, OpenCode, oh-my-pi,
  pi.dev, Hermes Agent, OpenClaw and DeepSeek Harness, and checks that each one really works.
  [Tools](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect)
- **A bigger chat page.** Saved chats with search, editing a question, rewinding and branching, maths with
  LaTeX, and a sandboxed preview of the HTML and SVG the model writes. [Web page](docs/DETAILS.md#the-web-page-chat-images-monitor-about)

## How it performs

A token is about three quarters of a word. **Writes answers** is how fast the reply appears in a short chat;
**reads your prompt** is how fast the model takes in what you send. Every number names the machine and model
it was measured on.

**Qwen3.8-Flash-Next, on two ordinary PCs** (ISTA-DASLab packs; a 32K prompt; measured on engine 0.1.26, the
Q2_0 row on 0.1.36 - newer engines are faster on some cards, and these tables were not re-measured in full for
the current release):

| Size | Writes answers · RTX 5070 12 GB | Writes answers · RX 9070 XT 16 GB | Reads a 32K prompt · RTX 5070 | Reads · RX 9070 XT |
| --- | ---: | ---: | ---: | ---: |
| **Q2_0** | 94 tokens/s | 60 tokens/s | 2,650 tokens/s | 1,160 tokens/s |
| **IQ2_XS** | 79 tokens/s | 52 tokens/s | 2,090 tokens/s | 1,110 tokens/s |
| **IQ3_XXS** | 62 tokens/s | - | 1,750 tokens/s | - |
| **IQ3_S** | 53 tokens/s | - | 1,620 tokens/s | - |
| **Coder** (IQ1_M) | 55 tokens/s | 44 tokens/s | 2,180 tokens/s | 1,420 tokens/s |

The RTX 5070 PC is a Ryzen 5 7600 with 64 GB of RAM; the RX 9070 XT PC a Ryzen 9 3900X with 47 GB of RAM on
Linux. A card with more VRAM is faster: every extra gigabyte holds about 700 more experts on the card. Sizes,
memory needs and per-card AMD results: [MODELS.md](docs/MODELS.md#pick-by-memory),
[AMD_HIP.md](docs/AMD_HIP.md).

**DeepSeekV4.1-Flash-1017** (ISTA-DAS 2.00 bpw, Strata 0.2.4, before the Faster/Full quality choice):

| Hardware | Writes answers | Reads an 8K prompt |
| --- | ---: | ---: |
| RTX 5070 12 GB, Ryzen 5 7600, 64 GB RAM | about 5 tokens/s (code) | 231 tokens/s |
| RTX 3060 12 GB, 46 GB RAM | 6 to 9 tokens/s | about 103 tokens/s |
| 4x Radeon AI PRO R9700 | about 31 tokens/s, 55 to 69 with DSpark | about 360 tokens/s (557 at 32K) |

**Qwen3.6-35B-A3B**, UD-Q4_K_XL, decode only: 117.8 tokens/s on a Radeon AI PRO R9700 (32 GB); 59.7 tokens/s
on an RTX 3060 12 GB with most experts on the processor. [QWEN36.md](docs/QWEN36.md)

Measured on a machine like yours? Add it: [community benchmarks](docs/COMMUNITY_BENCHMARKS.md) explains the
standard benchmark (`strata bench run`) and the report format anyone can compare with.

Strata also has an opt-in prototype that hands decode and verification work to a **second, NVIDIA card beside an
AMD engine**. It is validated on a real 2x Radeon VII + RTX 3080 machine - 1,972 correct rows returned over six
samples, no timeouts, no fallbacks, and no end-to-end speedup yet
([docs/MIXED_GPU_HELPER.md](docs/MIXED_GPU_HELPER.md)).

## Who it's for

| You are | What you get |
| --- | --- |
| **Someone who wants a window and a chat** | One installer for your system. Pick a model from a list that says whether it fits. Chat, attach pictures, watch speed and memory in the Monitor. No terminal, no compiler. |
| **Someone who lives in the terminal, or runs agents** | `strata launch` with `--plan`, `--preset` and `--output json`; `strata connect` for coding tools; `strata launch --status` and `--stop`. An MCP server lets an AI assistant install, start and stop Strata. |
| **A developer or contributor** | A source checkout, one engine per backend (CUDA, HIP, SYCL, Metal, CPU), a measured speed and quality discipline, benchmark reports, and [CONTRIBUTING.md](CONTRIBUTING.md). |

Supported hardware, in short: NVIDIA GeForce RTX 20 / 30 / 40 / 50, AMD Radeon RX 7000 / 9000 and Radeon AI PRO
R9700, Intel Arc (Linux), Apple Silicon (M1 or newer), AMD Ryzen AI Max, and NVIDIA DGX Spark. The full list with
each card's guide: [docs/INSTALL.md](docs/INSTALL.md#what-you-need).

## Install

### Desktop app

**[Download Strata for Windows, Linux or Mac](https://github.com/Niko1221/Strata/releases/latest)**

There is one installer for each system: `Strata-<version>-windows-x64-setup.exe`,
`Strata-<version>-linux-x86_64.AppImage` and `Strata-<version>-macos-arm64.dmg`. On Windows and Linux the
installer carries no engine: on first start the app shows the engine for your graphics card, with one
**Download** button, or installs a file you already have. The Mac file keeps its small Metal engine inside.
[Installer help](docs/INSTALL.md#the-app)

### Terminal app

**Linux / Mac**

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then see what would happen before anything is downloaded, and start:

```sh
strata launch --plan --family qwen --model q2_0
strata launch --family qwen --model q2_0 --yes --no-tui
```

`--no-tui` leaves the server running in the background. `strata launch --status` shows what is serving,
`strata launch --show-key` prints the API key, and `strata launch --stop` stops it.
Every option: [TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md).

### Which model?

Prefer **ISTA-DASLab**, then **Unsloth**, then **Gyro** (a memory-saving option, currently slower), then other
providers - when a compatible pack fits. The installer can preselect something else on some memory sizes, so read
its plan and name the family you want.

| Your RAM | Take |
| --- | --- |
| 32 GB | Coder (coding), or Q2_0 / IQ2_XS with a 24 GB card |
| 48 GB | IQ2_XS, or Q2_0 for the fastest |
| 64 GB | IQ2_XS, IQ3_XXS or IQ3_S; every size fits, IQ3_S is the best |
| 96 GB or more | IQ3_S, or Unsloth's UD-IQ4_XS |

Sizes, downloads and what fits where: [docs/MODELS.md](docs/MODELS.md#pick-by-memory).

## How does it work

<p align="center"><img src="docs/media/how-it-works.svg" width="860" alt="The model's 24,576 experts: the busiest on the graphics card, all of them in RAM, a lookup table on the SSD"></p>

- **The model is a team of 24,576 small specialists ("experts")**, and each word needs only 10 of them.
- **Your graphics card** keeps the few thousand experts that are asked most often, and learns which ones while
  you chat. **Your RAM** holds every expert. **Your processor** works on the ones the card does not have, at the
  same time as the card works on its own.
- **Guess, then check.** A small helper built into the model guesses the next few words and the big model checks
  them all at once. The helper only guesses - the model decides every word - so the answer is the same, 1.6-1.8x
  sooner.
- **Long texts are read in big pieces**, up to 8,192 tokens at a time, and follow-up messages read only what is new.

The long version: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md), [the details](docs/DETAILS.md#how-it-works) and the
[paper](docs/paper/Strata-Paper.pdf).

## One door per question

| I want | Go to |
| --- | --- |
| To install or update | [INSTALL.md](docs/INSTALL.md) |
| A model that fits my PC | [MODELS.md](docs/MODELS.md#pick-by-memory) |
| The API, settings and switches | [DETAILS.md](docs/DETAILS.md) · [API](docs/DETAILS.md#using-it) |
| My card's guide | [AMD_HIP.md](docs/AMD_HIP.md) · [MAC.md](docs/MAC.md) · [INTEL_ARC.md](docs/INTEL_ARC.md) · [MULTI_GPU.md](docs/MULTI_GPU.md) · [OLDER_GPUS.md](docs/OLDER_GPUS.md) |
| Numbers from other machines | [COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md) |
| Something went wrong | [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) |
| To let an AI set it up | [AI_SETUP.md](docs/AI_SETUP.md) · [MCP server](docs/MCP_SERVER.md) |
| The facts behind this page | [AI_REFERENCE.md](docs/AI_REFERENCE.md) |
| To build from source or contribute | [SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md) · [CONTRIBUTING.md](CONTRIBUTING.md) |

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
