# Zero-Frontier (`zero-frontier`)

**Clean-room multi-console desktop compatibility and GPU translation runtime foundation for Xbox Series (`GDK` / `PE32+`) and PlayStation (`Orbis` / `Prospero` `ELF64`) — built in zero-dependency Rust, formally verified [Tbench Zero](https://github.com/Tbench-AI/zero) (`.zero`) GPU kernels, and Python.**

> **Strict Clean-Room & Legal Boundary:** `zero-frontier` is an experimental systems & GPU translation research runtime (inspired by clean-room compatibility layers such as Wine/Proton, `shadPS4`, and `larp-frontier`). **It contains zero console firmware/BIOS files, zero cryptographic keys, zero DRM circumvention routines, and zero copyrighted game code or assets.** Encrypted console containers (`SELF`, `XVD`) are explicitly detected and refused by `zf-loader`; only unencrypted homebrew or legally user-owned/decrypted executables are accepted.

---

## Why Rust + Tbench Zero (`.zero`) + Python?

Traditional console translation layers hand-write thousands of lines of single-vendor HLSL/GLSL compute passes for surface deswizzling, HDR10 tonemapping, late-latch frame warp, spatial sharpening, and 3D audio downmixing — leaving out-of-bounds tile math, integer overflows, and `NaN`/division-by-zero shader faults unchecked until runtime driver crashes (TDRs).

**Zero-Frontier** splits the stack across three specialized layers:

| Layer | Language | Responsibility | Verification Guarantee |
|---|---|---|---|
| **Core Runtime, Loader, ABI, HLE & Shader IR** | **Rust** (`std`-only, **0 external crates**) | `PE32+` (`x86_64` GDK) & `ELF64` (`x86_64` Orbis/Prospero) parsing, MS x64 <-> SysV AMD64 calling-convention bridge, W^X virtual memory arena, traversal-proof VFS, RDNA2 `gfx10` -> SPIR-V 1.3 lowering | Memory-safe Rust ownership + deterministic W^X & path-sandbox invariants |
| **Console-to-Desktop GPU & Audio Compute Kernels** | **[Tbench Zero](https://github.com/Tbench-AI/zero) (`.zero`)** | `untile_sw4kb`, `frame_warp`, `hdr_tonemap_pq`, `cas_sharpen`, `audio_spatial_mix` compiled ahead-of-time to **Vulkan SPIR-V (`.comp`)**, **Apple Metal 3.1 (`.metal`)**, **NVIDIA CUDA (`.cu`)**, **AMD ROCm HIP (`.hip`)**, and **strict-FP C11 (`.c`/`.h`)** | **30/30 Z3 (`z3 5.5.0`) formal proofs** (`5 kernels x 6 targets`) with replayable `.smt2` certificates |
| **Differential Verification & AI Shader Harness** | **Python** (`pytest`) | Audits `.verify.json` & `.smt2` proof bundles, runs differential numerical parity checks against `tbench-zero` simulation, and drives end-to-end CLI regression tests | `< 1e-5` IEEE-754 binary32 parity across randomized tile/HDR/audio workloads |

---

## Architecture

```text
  Unencrypted Guest Binary (Xbox GDK PE32+ or PlayStation Orbis/Prospero ELF64)
        │
        ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │ 1. zf-loader (Clean-Room Image Parser & DRM Refusal Gate)            │
  │    • Rejects encrypted SELF / XVD containers                         │
  │    • Parses PE32+ sections/imports/relocs & ELF64 PT_LOAD/PT_DYNAMIC │
  └───────────────────────────────┬──────────────────────────────────────┘
                                  │
                                  ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │ 2. zf-abi + zf-hle (Cross-ABI Thunks & High-Level OS Emulation)      │
  │    • Bridges MS x64 (RCX,RDX,R8,R9 + 32B shadow) <-> SysV AMD64      │
  │    • Enforces W^X 16KiB/64KiB guest pages & traversal-proof /app0 VFS│
  │    • Dispatches xgameruntime/kernelx/d3d12_xs & libkernel/SceVideoOut│
  └───────────────────────────────┬──────────────────────────────────────┘
                                  │
                                  ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │ 3. zf-shader + zf-gpu + zf-zero-kernels (Unified Render/Audio Graph) │
  │    • Decodes RDNA2 gfx10 (SOPP/VOP1/VOP2/EXP) -> SPIR-V 1.3 binary   │
  │    • Executes Z3-verified Tbench Zero (.zero) GPU/SIMD compute passes│
  │      [untile_sw4kb] -> [hdr_tonemap_pq] -> [frame_warp]              │
  │                     -> [cas_sharpen]    +  [audio_spatial_mix]       │
  └──────────────────────────────────────────────────────────────────────┘
```

---

## Z3-Verified Tbench Zero Kernels (`kernels/*.zero`)

All five kernels are verified across **`vulkan:spirv`**, **`metal:apple`**, **`cuda:sm90`**, **`cuda:sm100`**, **`hip:gfx942`**, and **`cpu:c11`**, with generated shaders, C11 static library sources, Go/PyTorch/Rust bindings, and replayable `.smt2` Z3 proof certificates checked into [`crates/zf-zero-kernels/generated/`](crates/zf-zero-kernels/generated/):

| Kernel | Console Subsystem | Z3 Proof Invariants | Emitted Targets |
|---|---|---|---|
| [`untile_sw4kb.zero`](kernels/untile_sw4kb.zero) | Unified-memory `8x8` Morton micro-tile surface deswizzler | Exact 3D tile `[TH, TW, 64]` & 2D `[H, W]` bounds (`Z1001`), overflow-free Morton bit math (`Z1002`) | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`hdr_tonemap_pq.zero`](kernels/hdr_tonemap_pq.zero) | Linear HDR10 -> ACES Filmic & perceptual display curve | Denominator `>= 0.14 > 0` (`Z1301`), `sqrt` domain `>= 0.0` (`Z1302`), up to 8K (`N <= 33,554,432`) | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`frame_warp.zero`](kernels/frame_warp.zero) | Late-latch motion-vector sub-pixel asynchronous frame warp | 5-tap stencil bounds (`Z1001`), neighborhood `[mn, mx]` anti-ghosting clamp | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`cas_sharpen.zero`](kernels/cas_sharpen.zero) | 5-tap FidelityFX-style Contrast-Adaptive Spatial Sharpening | Non-zero contrast ratio & filter denominator `>= 0.5` (`Z1301`), `sqrt` safety (`Z1302`) | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`audio_spatial_mix.zero`](kernels/audio_spatial_mix.zero) | 4-channel console spatial audio stereo downmix & soft-clipper | `exp(-2*x)` clamped `<= 32.0 <= 88.0` overflow-free (`Z1302`), output strictly in `(-1, 1)` | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |

---

## Workspace Crates

- **`crates/zf-core`** — Automatic host hardware capability detection (`AVX2`/`AVX-512`/`NEON`, Vulkan/Metal target selection), DualSense + Xbox Impulse controller normalization, FIPS 180-4 SHA-256, and microsecond flight-recorder telemetry.
- **`crates/zf-abi`** — Cross-ABI register frame normalizer and `x86_64` machine-code thunk emitter bridging Microsoft x64 (`RCX, RDX, R8, R9` + 32B shadow space) and System V AMD64 (`RDI, RSI, RDX, RCX, R8, R9` + FreeBSD `SYSCALL` `CF` errno semantics).
- **`crates/zf-loader`** — Bounds-checked `PE32+` and `ELF64` executable parser, import/dynamic table resolver, and encrypted `SELF`/`XVD` clean-room refusal gate.
- **`crates/zf-hle`** — W^X (`Write XOR Execute`) virtual page allocator, traversal-proof `/app0` & `G:\` VFS sandbox, and Xbox GDK / PlayStation Orbis-Prospero HLE import & syscall dispatcher.
- **`crates/zf-shader`** — RDNA2 (`gfx10`) 32/64-bit instruction decoder (`SOPP`, `VOP1`, `VOP2`, `EXP`), SPIR-V 1.3 binary module emitter, and SHA-256 pipeline cache.
- **`crates/zf-zero-kernels`** — Zero-copy 16-byte-aligned Rust FFI (`AlignedBuffer<T>`) statically linked against `zero build` C11 outputs, plus embedded Vulkan/Metal/CUDA/HIP verified shader catalog.
- **`crates/zf-gpu`** — Unified multi-console render/audio graph executing command streams end-to-end and exporting deterministic RGB24 `P6` PPM frames.
- **`crates/zf-cpu`** — Clean-room `x86_64` user-space guest execution engine with `W^X` (`NX`) enforcement, Xbox Series GDK `PE32+` IAT thunk trapping, PlayStation `ELF64` FreeBSD `SYSCALL` dispatch, and built-in playable controller-driven Xbox & PlayStation test executables.
- **`crates/zf-studio`** — Zero-dependency **Desktop Emulator Studio GUI** (`zero-frontier ui` or double-clicking `zero-frontier.exe`), streaming live `x86_64`-rendered HDR frames to a borderless desktop window with physical Xbox / PS5 DualSense controller support (Gamepad API + WASD/Virtual Pad).
- **`apps/zero-frontier-cli`** — `zero-frontier` desktop executable (`ui`, `doctor`, `kernels`, `inspect`, `gen-sample`, `play-test`, `run-demo`).

---

## Quickstart

### 1. Build & Run Rust Workspace Tests

```bash
cargo build --workspace --release
cargo test --workspace
```

### 2. Inspect Host Hardware & Verified Zero GPU Kernels

```bash
./target/release/zero-frontier doctor
./target/release/zero-frontier kernels
```

### 3. Run Clean-Room Xbox Series GDK & PlayStation Prospero Frame Demos

```bash
./target/release/zero-frontier run-demo --platform xbox --width 128 --height 72 --dump-ppm xbox_demo.ppm
./target/release/zero-frontier run-demo --platform ps5  --width 128 --height 72 --json
```

### 4. Re-Verify `.zero` Kernels with Z3 & Run Python Differential Harness

```bash
zero check kernels/untile_sw4kb.zero --target all
pytest -v
```

---

## Roadmap & Honest Current Scope

`zero-frontier` `v0.1.0` establishes the clean-room multi-console loader, MS x64 <-> SysV AMD64 ABI bridge, W^X HLE memory/VFS kernel, initial RDNA2 `gfx10` -> SPIR-V 1.3 compute subset, and the 5 Z3-verified Tbench Zero post-processing/untiling/audio kernels. Executing commercial AAA console titles requires expanding `zf-shader` across full DXIL / PSSL / AGC graphics pipelines, binding live Vulkan 1.3 swapchains (`VK_KHR_dynamic_rendering`), and broadening `zf-hle` thread/synchronization coverage. Contributions are welcome!

## License

Apache-2.0. See [LICENSE](LICENSE).
