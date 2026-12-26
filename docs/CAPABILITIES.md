# Which model runs on which hardware

This page is built by `tools/capability_table.py` from [docs/data/capabilities.json](data/capabilities.json) and the package names of release v0.2.37 ([docs/data/release.json](data/release.json)). Do not edit it by hand.

- **Packaged**: the engine packages in the release for that hardware. Read from the release's file names.
- **Supported**: what these docs commit to. *untested* means a package exists and nothing is claimed.
- **Measured**: where numbers for that combination are published. Empty means none are published; it does not mean the combination fails.

App and Terminal 0.2.37, Control and engines 0.1.89; these packages stay at 0.1.59: DeepSeek engines linux-x86_64-cuda-cuda13, linux-x86_64-hip-rx9070, macos-arm64-metal, windows-x86_64-cuda-cuda13, windows-x86_64-hip-rdna3; these packages stay at 0.1.84: engines linux-aarch64-cuda-cuda13, linux-x86_64-cuda-cuda12, linux-x86_64-cuda-cuda13, linux-x86_64-hip-halo, linux-x86_64-hip-rx6000, linux-x86_64-hip-rx7900, linux-x86_64-hip-rx9070, linux-x86_64-sycl, windows-x86_64-cuda-cuda12, windows-x86_64-cuda-cuda13, windows-x86_64-hip-rdna2, windows-x86_64-hip-rdna3, windows-x86_64-hip-rx9070, windows-x86_64-hip-strixpoint, windows-x86_64-sycl; these packages stay at 0.1.85: engines macos-arm64-metal; these packages stay at 0.1.87: NemoChonk engines linux-aarch64-cuda-cuda13, linux-x86_64-cuda-cuda12, linux-x86_64-cuda-cuda13, linux-x86_64-hip-rx6000, linux-x86_64-hip-rx7900, macos-arm64-metal, windows-x86_64-cuda-cuda12, windows-x86_64-cuda-cuda13, windows-x86_64-hip, windows-x86_64-sycl. App, Control and engine versions differ on purpose.

## At a glance

| Model | NVIDIA on Windows | NVIDIA on Linux | NVIDIA DGX Spark | AMD on Windows | AMD on Linux | Intel Arc on Linux | Intel Arc on Windows | Apple silicon |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](#qwen38) | yes | yes | yes | yes | yes | yes | untested | yes |
| [Qwen3.6-35B-A3B](#qwen36) | yes | yes | untested | yes | yes | no | no | no |
| [NemoChonk-Nano-95B-A7B](#nemochonk) | untested | yes | untested | untested | untested | no | untested | untested |

<a id="qwen38"></a>

## Qwen3.8-Flash-Next

Model guide: [MODELS.md](MODELS.md#qwen38-flash-next).

| Hardware | Packaged | Supported | Limits | Measured |
| --- | --- | --- | --- | --- |
| NVIDIA on Windows | `cuda-cuda12`, `cuda-cuda13` | supported | - | [README](../README.md) speed table; [DETAILS.md](DETAILS.md) |
| NVIDIA on Linux | `cuda-cuda12`, `cuda-cuda13` | supported | - | [DETAILS.md](DETAILS.md) |
| NVIDIA DGX Spark | `cuda-cuda13` | supported: GB10 | - | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| AMD on Windows | `hip-rdna2`, `hip-rdna3`, `hip-rx9070`, `hip-strixpoint` | supported: RX 6000, 7000 and 9000, Ryzen AI Max | - | [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md); [AMD_HIP.md](AMD_HIP.md) |
| AMD on Linux | `hip-halo`, `hip-rx6000`, `hip-rx7900`, `hip-rx9070` | supported: RX 6000, 7000 and 9000, Radeon AI PRO R9700, Ryzen AI Max | RX 6000 is validated differently from the newer cards ([AMD_HIP.md](AMD_HIP.md)). | [AMD_HIP.md](AMD_HIP.md); [STRIX_HALO.md](STRIX_HALO.md) |
| Intel Arc on Linux | `sycl` | supported: Arc A-series and B-series | Linux only (Ubuntu 24.04 or newer); the model is prepared for the card first, with per-card limits ([INTEL_ARC.md](INTEL_ARC.md)). | [INTEL_ARC.md](INTEL_ARC.md) |
| Intel Arc on Windows | `sycl` | package present, untested | A Windows Intel package ships, but no run of this engine on Windows is documented; only `strata-inkling` is documented there ([INTEL_ARC.md](INTEL_ARC.md#windows)). | - |
| Apple silicon | `metal` | supported: M1 or newer, macOS 15 or newer | On macOS 15 the Qwen engine reads prompts more slowly (about 10x on our measurement) because a macOS 26 feature is off ([MAC.md](MAC.md#limits-this-version)). | [MAC.md](MAC.md#measured-m5-max-128-gb) (M5 Max, 128 GB) |

<a id="qwen36"></a>

## Qwen3.6-35B-A3B

Model guide: [QWEN36.md](QWEN36.md).

| Hardware | Packaged | Supported | Limits | Measured |
| --- | --- | --- | --- | --- |
| NVIDIA on Windows | `cuda-cuda12`, `cuda-cuda13` | supported | - | [QWEN36.md](QWEN36.md) |
| NVIDIA on Linux | `cuda-cuda12`, `cuda-cuda13` | supported | - | [QWEN36.md](QWEN36.md) |
| NVIDIA DGX Spark | `cuda-cuda13` | package present, untested | The engine package is the same one; no page states a Qwen3.6 run on the Spark. | - |
| AMD on Windows | `hip-rdna2`, `hip-rdna3`, `hip-rx9070`, `hip-strixpoint` | supported | - | [QWEN36.md](QWEN36.md) |
| AMD on Linux | `hip-halo`, `hip-rx6000`, `hip-rx7900`, `hip-rx9070` | supported | - | [QWEN36.md](QWEN36.md) |
| Intel Arc on Linux | none | does not run | The Intel Arc engine does not run this family ([QWEN36.md](QWEN36.md)). | - |
| Intel Arc on Windows | none | does not run | The Intel Arc engine does not run this family ([QWEN36.md](QWEN36.md)). | - |
| Apple silicon | none | does not run | The Mac engine does not run this family ([QWEN36.md](QWEN36.md)). | - |

<a id="nemochonk"></a>

## NemoChonk-Nano-95B-A7B

Model guide: [NEMOCHONK.md](NEMOCHONK.md).

| Hardware | Packaged | Supported | Limits | Measured |
| --- | --- | --- | --- | --- |
| NVIDIA on Windows | `cuda-cuda12`, `cuda-cuda13` | package present, untested | A Windows CUDA package ships; no run on Windows is published ([NEMOCHONK.md](NEMOCHONK.md)). | - |
| NVIDIA on Linux | `cuda-cuda12`, `cuda-cuda13` | supported | Only an NVIDIA Linux run is published: [[2026-12-17 benchmark](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md)] on 2x RTX 3090 at 280 W. No other card on Linux is documented. | [2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md) (2x RTX 3090, 512 to 256K) |
| NVIDIA DGX Spark | `cuda-cuda13` | package present, untested | An aarch64 CUDA package ships; no run on a DGX Spark is published. | - |
| AMD on Windows | `hip` | package present, untested | A Windows HIP package ships; no run is published ([NEMOCHONK.md](NEMOCHONK.md)). | - |
| AMD on Linux | `hip-rx6000`, `hip-rx7900` | package present, untested | Linux HIP packages ship for RX 6000 and RX 7900; no run is published ([NEMOCHONK.md](NEMOCHONK.md)). | - |
| Intel Arc on Linux | none | does not run | The release has no Intel Arc Linux package for this family. | - |
| Intel Arc on Windows | `sycl` | package present, untested | A Windows SYCL package ships; no run is published ([NEMOCHONK.md](NEMOCHONK.md)). | - |
| Apple silicon | `metal` | package present, untested | A Metal package ships; no run on Apple silicon is published ([NEMOCHONK.md](NEMOCHONK.md)). | - |
