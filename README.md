# Zero-Frontier (`zero-frontier` v0.3.0)

**Clean-room multi-console 3D desktop compatibility runtime and Emulator Studio GUI for Xbox Series (`GDK` / `PE32+`) and PlayStation (`Orbis` PS4 / `Prospero` PS5 `ELF64`) — built in zero-dependency Rust, formally verified [Tbench Zero](https://github.com/Tbench-AI/zero) (`.zero`) GPU kernels, and Python.**

> **Strict Clean-Room & Legal Boundary:** `zero-frontier` is an experimental systems & GPU translation research runtime (inspired by clean-room compatibility layers such as Wine/Proton, `shadPS4`, and `larp-frontier`). **It contains zero console firmware/BIOS files, zero cryptographic keys, zero DRM circumvention routines, and zero copyrighted game code or assets.** Encrypted console containers (`SELF`, `XVD`) are explicitly detected and refused by `zf-loader`; only unencrypted homebrew or legally user-owned/decrypted executables are accepted.

---

## What's New in `v0.3.0`

- **3D Depth-Buffered (`Z-Buffer`) Console Rasterizer & `ZF3D` Command Packet ABI (`zf-gpu`, `zf-cpu`)** — Guest `PE32+` (`d3d12_xs.dll!D3D12Submit3DScene`) and `ELF64` (`libSceAgcDriver!sceAgcSubmit3DScene`, `SYSCALL #603`) titles submit dynamic 3D vertex/index buffers and 6-DoF camera matrices directly from guest `W^X` RAM. Perspective-projected, frustum-culled, floating-point `Z-buffer` triangles + neon edge glow + per-pixel 3D world-to-previous-camera motion vectors feed straight into the Z3-verified `.zero` HDR/Frame-Warp/CAS/Audio pipeline.
- **`x86_64` + `SSE2` (`XMM0..XMM15`) Floating-Point Guest CPU (`zf-cpu`)** — Full 128-bit `XMM0..XMM15` register file executing `MOVSS`, `ADDSS`, `SUBSS`, `MULSS`, `DIVSS`, `CVTSI2SS`, `CVTTSS2SI`, `UCOMISS`, `XORPS`, `CMOVcc`, `SETcc`, `TEST`, and SIB `REX.X` addressing with strict `NX` (`W^X`) enforcement.
- **Persistent Multi-Frame `ConsoleSession` VM with Save State / Load State (`zf-cpu`, `zf-hle`)** — Stateful multi-frame console execution with deterministic `ConsoleStateSnapshot` (`F5` Save State / `F9` Load State / Hard Reset) across mapped guest RAM, OS/VFS handles, and `XMM` registers.
- **Two Built-In Widescreen (`128x72`) 3D Playable Titles + External `.exe` / `.elf` ROM Booting** — Includes **Xbox Series X|S — 3D Starfighter (`PE32+`)** and **PlayStation 5 — 3D Cyber Arena (`ELF64`)**, plus one-click **"Boot ROM (.exe / .elf)"** in the Desktop Emulator Studio GUI and `zero-frontier run <rom-path> --frames N` on the CLI.
- **Upgraded Desktop Emulator Studio GUI (`zf-studio`)** — Dynamic widescreen `<canvas>` scaling, WebAudio harmonic synthesizer synchronized to guest 3D audio pitch, live `SSE2 XMM0` & 3D triangle debugger, HTML5 Gamepad API (Xbox + DualSense USB/Bluetooth) + keyboard controls, and Save/Load State hotkeys (`F5` / `F9`).

---

## Why Rust + Tbench Zero (`.zero`) + Python?

Traditional console translation layers hand-write thousands of lines of single-vendor HLSL/GLSL compute passes for surface deswizzling, HDR10 tonemapping, late-latch frame warp, spatial sharpening, and 3D audio downmixing — leaving out-of-bounds tile math, integer overflows, and `NaN`/division-by-zero shader faults unchecked until runtime driver crashes (TDRs).

**Zero-Frontier** splits the stack across three specialized layers:

| Layer | Language | Responsibility | Verification Guarantee |
|---|---|---|---|
| **Core Runtime, Loader, ABI, HLE, `x86_64`+`SSE2` VM & 3D Graph** | **Rust** (`std`-only, **0 external crates**) | `PE32+` (`x86_64` GDK) & `ELF64` (`x86_64` Orbis/Prospero) parsing, MS x64 <-> SysV AMD64 bridge, `W^X` memory + Save/Load State, `x86_64`+`SSE2` interpreter, 3D `Z-buffer` rasterizer, RDNA2 `gfx10` -> SPIR-V 1.3 lowering, Studio GUI | Memory-safe Rust ownership + deterministic `W^X`, Save-State replay & path-sandbox invariants |
| **Console-to-Desktop GPU & Audio Compute Kernels** | **[Tbench Zero](https://github.com/Tbench-AI/zero) (`.zero`)** | `untile_sw4kb`, `frame_warp`, `hdr_tonemap_pq`, `cas_sharpen`, `audio_spatial_mix` compiled ahead-of-time to **Vulkan SPIR-V (`.comp`)**, **Apple Metal 3.1 (`.metal`)**, **NVIDIA CUDA (`.cu`)**, **AMD ROCm HIP (`.hip`)**, and **strict-FP C11 (`.c`/`.h`)** | **30/30 Z3 (`z3 5.5.0`) formal proofs** (`5 kernels x 6 targets`) with replayable `.smt2` certificates |
| **Differential Verification & End-to-End ROM Harness** | **Python** (`pytest`) | Audits `.verify.json` & `.smt2` proof bundles, runs differential numerical parity checks against `tbench-zero` simulation, and drives multi-frame 2D & 3D `PE32+`/`ELF64` CLI regression tests | `< 1e-5` IEEE-754 binary32 parity across randomized tile/HDR/audio workloads |

---

## Architecture

```text
  Unencrypted Guest ROM (Xbox Series GDK PE32+ .exe or PlayStation Orbis/Prospero ELF64 .elf)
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
  │ 2. zf-cpu + zf-abi + zf-hle (Persistent x86_64 + SSE2 Console VM)    │
  │    • Executes x86_64 + SSE2 (XMM0..XMM15) inside W^X virtual pages   │
  │    • Bridges MS x64 IAT thunks <-> SysV AMD64 FreeBSD SYSCALLs       │
  │    • Deterministic ConsoleSession Save State / Load State snapshots  │
  └───────────────────────────────┬──────────────────────────────────────┘
                                  │
                                  ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │ 3. zf-gpu + zf-shader + zf-zero-kernels (3D Z-Buffer & Zero Graph)   │
  │    • Perspective 3D triangle Z-buffer + 3D camera motion vectors     │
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
| [`frame_warp.zero`](kernels/frame_warp.zero) | Late-latch 3D motion-vector sub-pixel asynchronous frame warp | 5-tap stencil bounds (`Z1001`), neighborhood `[mn, mx]` anti-ghosting clamp | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`cas_sharpen.zero`](kernels/cas_sharpen.zero) | 5-tap FidelityFX-style Contrast-Adaptive Spatial Sharpening | Non-zero contrast ratio & filter denominator `>= 0.5` (`Z1301`), `sqrt` safety (`Z1302`) | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`audio_spatial_mix.zero`](kernels/audio_spatial_mix.zero) | 4-channel console spatial audio stereo downmix & soft-clipper | `exp(-2*x)` clamped `<= 32.0 <= 88.0` overflow-free (`Z1302`), output strictly in `(-1, 1)` | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |

---

## Workspace Crates

- **`crates/zf-core`** — Automatic host hardware capability detection (`AVX2`/`AVX-512`/`NEON`, Vulkan/Metal target selection), DualSense + Xbox Impulse controller normalization, FIPS 180-4 SHA-256, and microsecond flight-recorder telemetry.
- **`crates/zf-abi`** — Cross-ABI register frame normalizer and `x86_64` machine-code thunk emitter bridging Microsoft x64 (`RCX, RDX, R8, R9` + 32B shadow space) and System V AMD64 (`RDI, RSI, RDX, RCX, R8, R9` + FreeBSD `SYSCALL` `CF` errno semantics).
- **`crates/zf-loader`** — Bounds-checked `PE32+` and `ELF64` executable parser, import/dynamic table resolver, and encrypted `SELF`/`XVD` clean-room refusal gate.
- **`crates/zf-hle`** — `W^X` (`Write XOR Execute`) virtual page allocator, Save/Load State memory snapshots, traversal-proof `/app0` & `G:\` VFS sandbox, and Xbox GDK / PlayStation Orbis-Prospero HLE import & syscall dispatcher.
- **`crates/zf-shader`** — RDNA2 (`gfx10`) 32/64-bit instruction decoder (`SOPP`, `VOP1`, `VOP2`, `EXP`), SPIR-V 1.3 binary module emitter, and SHA-256 pipeline cache.
- **`crates/zf-zero-kernels`** — Zero-copy 16-byte-aligned Rust FFI (`AlignedBuffer<T>`) statically linked against `zero build` C11 outputs, plus embedded Vulkan/Metal/CUDA/HIP verified shader catalog.
- **`crates/zf-gpu`** — Perspective-projected depth-buffered (`Z-buffer`) 3D triangle rasterizer with per-pixel 3D camera motion vectors + unified Zero render/audio graph exporting deterministic RGB24 `P6` PPM frames.
- **`crates/zf-cpu`** — Clean-room `x86_64` + `SSE2` (`XMM0..XMM15`) user-space guest execution engine, stateful `ConsoleSession` VM with Save/Load State, and built-in 2D & 3D playable Xbox Series GDK (`PE32+`) and PlayStation 5 (`ELF64`) executables.
- **`crates/zf-studio`** — Zero-dependency **3D Desktop Emulator Studio GUI** (`zero-frontier ui` or double-clicking `zero-frontier.exe`), supporting external `.exe`/`.elf` ROM booting, `F5`/`F9` Save/Load State, WebAudio synth, live `SSE2 XMM0` telemetry, and physical Xbox / DualSense controllers.
- **`apps/zero-frontier-cli`** — `zero-frontier` desktop executable (`ui`, `run`, `doctor`, `kernels`, `inspect`, `gen-sample`, `play-test`, `run-demo`).

---

## Quickstart

### 1. Launch the 3D Desktop Emulator Studio GUI

```bash
cargo run --release -- ui
# Or double-click zero-frontier.exe on Windows!
```

### 2. Export & Run Standalone 3D Xbox Series (`PE32+`) & PS5 (`ELF64`) ROMs

```bash
./target/release/zero-frontier gen-sample xbox-3d xbox_starfighter.exe
./target/release/zero-frontier gen-sample ps5-3d  ps5_cyber_arena.elf

./target/release/zero-frontier run xbox_starfighter.exe --frames 12 --lx 0.85 --btn 1 --dump-ppm xbox_3d.ppm
./target/release/zero-frontier run ps5_cyber_arena.elf  --frames 12 --lx -0.75 --btn 1 --json
```

### 3. Build, Test & Verify `.zero` Z3 Proofs

```bash
cargo test --workspace
zero check kernels/untile_sw4kb.zero --target all
pytest -v
```

---

## Roadmap & Honest Current Scope

`zero-frontier` `v0.3.0` provides a clean-room multi-console `PE32+`/`ELF64` loader, MS x64 <-> SysV AMD64 ABI bridge, `W^X` HLE OS/memory kernel with deterministic Save/Load State, `x86_64` + `SSE2` (`XMM0..XMM15`) user-space guest execution, a depth-buffered (`Z-buffer`) 3D command-packet rasterizer, 5 Z3-verified Tbench Zero GPU/audio compute passes, and an interactive Desktop Emulator Studio GUI. Running commercial retail AAA titles requires full `AVX2` guest JIT/AOT translation, complete DXIL / PSSL / AGC graphics shader compilation to live Vulkan 1.3 swapchains (`VK_KHR_dynamic_rendering`), multi-threaded HLE synchronization primitives, and legally user-decrypted retail game dumps. Contributions are welcome!

## License

Apache-2.0. See [LICENSE](LICENSE).
