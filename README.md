# Zero-Frontier (`zero-frontier` v0.4.0)

**Clean-room multi-console 3D desktop compatibility runtime and Emulator Studio GUI for Xbox Series (`GDK` / `PE32+`) and PlayStation (`Orbis` PS4 / `Prospero` PS5 `ELF64`) — built in zero-dependency Rust, formally verified [Tbench Zero](https://github.com/Tbench-AI/zero) (`.zero`) GPU kernels, and Python.**

> **Strict Clean-Room & Legal Boundary:** `zero-frontier` is an experimental systems & GPU translation research runtime (inspired by clean-room compatibility layers such as Wine/Proton, `shadPS4`, and `larp-frontier`). **It contains zero console firmware/BIOS files, zero cryptographic keys, zero DRM circumvention routines, and zero copyrighted game code or assets.** Encrypted console containers (`SELF`, `XVD`) are explicitly detected and refused by `zf-loader`; only unencrypted homebrew or legally user-owned/decrypted executables are accepted.

---

## What's New in `v0.4.0`

- **6th Z3-Verified Tbench Zero GPU Kernel — `taa_resolve.zero` (`36/36` Z3 Formal Proofs)** — FSR2/PSSR-style 9-tap soft-AABB neighborhood variance-clamped Temporal Anti-Aliasing with motion-vector velocity attenuation (`1 / (1 + 0.15 * |mv|^2)`), raising the verified kernel suite to **36/36 Z3 target proofs (`6 kernels x 6 targets`)** with replayable `.smt2` proof certificates.
- **Sutherland-Hodgman 3D Near-Plane (`z_near`) Clipping & Perspective-Correct `(u/z, v/z)` UV Textures (`ZFTX`)** — Triangles straddling behind the camera clip smoothly against `Z_NEAR_CLIP = 0.20` into 1–2 triangles without popping, and sample a procedural HDR console texture atlas (`tex_id` `1..=3`: starfighter hull armor & glowing seams, holo-portal plasma chevrons, and perspective runway deck with centerline strobe).
- **Sandboxed Console VFS Guest File I/O (`G:\` & `/app0`)** — Traversal-proof open file descriptor table supporting Xbox GDK (`kernelx.dll!CreateFileA`, `ReadFile`, `GetFileSizeEx`, `CloseHandle`) and PlayStation Orbis/Prospero (`libkernel!sceKernelOpen/Read/Close`, FreeBSD `sys_open #5`, `sys_read #3`, `sys_close #6`) plus `--game-dir <dir>` mounting.
- **Portable `.zfsave` Binary Save-State Serialization (`ZFSAVE04`)** — Full VM persistence across `W^X` guest RAM regions, OS/VFS file handles, 128-bit `SSE2 XMM0..XMM15` registers, and TAA temporal history buffers (`--save-state` / `--load-state` on CLI + one-click **Export/Import `.zfsave`** and **PNG Shot** in Studio GUI).
- **Expanded Packed 4-Lane `SSE` SIMD & `160x96` Widescreen Textured 3D Titles** — Added `MOVUPS`, `MOVAPS`, `ADDPS`, `SUBPS`, `MULPS`, `DIVPS`, `MINPS`, `MAXPS`, `SQRTPS`/`SQRTSS`, `CDQE`, `CQO`, `NOT`/`NEG`/`MUL` (`F7`), and `PUSH imm8/imm32` to `GuestCpuX64`, powering upgraded `160x96` widescreen textured 3D Xbox Series X|S (`PE32+`) and PS5 (`ELF64`) titles.

---

## Why Rust + Tbench Zero (`.zero`) + Python?

Traditional console translation layers hand-write thousands of lines of single-vendor HLSL/GLSL compute passes for surface deswizzling, HDR10 tonemapping, late-latch frame warp, temporal anti-aliasing, spatial sharpening, and 3D audio downmixing — leaving out-of-bounds tile math, integer overflows, and `NaN`/division-by-zero shader faults unchecked until runtime driver crashes (TDRs).

**Zero-Frontier** splits the stack across three specialized layers:

| Layer | Language | Responsibility | Verification Guarantee |
|---|---|---|---|
| **Core Runtime, Loader, ABI, HLE, `x86_64`+`SSE2` VM & 3D Graph** | **Rust** (`std`-only, **0 external crates**) | `PE32+` (`x86_64` GDK) & `ELF64` (`x86_64` Orbis/Prospero) parsing, MS x64 <-> SysV AMD64 bridge, `W^X` memory + `.zfsave` snapshots, `x86_64`+`SSE2` interpreter, near-plane clipped UV `Z-buffer` rasterizer, RDNA2 `gfx10` -> SPIR-V 1.3 lowering, Studio GUI | Memory-safe Rust ownership + deterministic `W^X`, `.zfsave` replay & VFS path-sandbox invariants |
| **Console-to-Desktop GPU & Audio Compute Kernels** | **[Tbench Zero](https://github.com/Tbench-AI/zero) (`.zero`)** | `untile_sw4kb`, `frame_warp`, `taa_resolve`, `hdr_tonemap_pq`, `cas_sharpen`, `audio_spatial_mix` compiled ahead-of-time to **Vulkan SPIR-V (`.comp`)**, **Apple Metal 3.1 (`.metal`)**, **NVIDIA CUDA (`.cu`)**, **AMD ROCm HIP (`.hip`)**, and **strict-FP C11 (`.c`/`.h`)** | **36/36 Z3 (`z3 5.5.0`) formal proofs** (`6 kernels x 6 targets`) with replayable `.smt2` certificates |
| **Differential Verification & End-to-End ROM Harness** | **Python** (`pytest`) | Audits `.verify.json` & `.smt2` proof bundles, runs differential numerical parity checks against `tbench-zero` simulation, and drives multi-frame 2D & 3D `PE32+`/`ELF64` + `.zfsave` CLI regression tests | `< 1e-5` IEEE-754 binary32 parity across randomized tile/HDR/TAA/audio workloads |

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
  │    • Executes scalar & packed 4-lane SSE2 inside W^X virtual pages   │
  │    • Bridges MS x64 IAT thunks <-> SysV AMD64 FreeBSD SYSCALLs       │
  │    • Sandboxed G:\ & /app0 VFS file I/O + portable .zfsave snapshots │
  └───────────────────────────────┬──────────────────────────────────────┘
                                  │
                                  ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │ 3. zf-gpu + zf-shader + zf-zero-kernels (ZFTX 3D + 36/36 Z3 Graph)   │
  │    • Near-plane 3D triangle clipper + perspective (u/z, v/z) Z-buffer│
  │    • Decodes RDNA2 gfx10 (SOPP/VOP1/VOP2/EXP) -> SPIR-V 1.3 binary   │
  │    • Executes Z3-verified Tbench Zero (.zero) GPU/SIMD compute passes│
  │      [untile_sw4kb] -> [hdr_tonemap_pq] -> [frame_warp]              │
  │                     -> [taa_resolve] -> [cas_sharpen] + [audio_mix]  │
  └──────────────────────────────────────────────────────────────────────┘
```

---

## Z3-Verified Tbench Zero Kernels (`kernels/*.zero`)

All six kernels are verified across **`vulkan:spirv`**, **`metal:apple`**, **`cuda:sm90`**, **`cuda:sm100`**, **`hip:gfx942`**, and **`cpu:c11`**, with generated shaders, C11 static library sources, Go/PyTorch/Rust bindings, and replayable `.smt2` Z3 proof certificates checked into [`crates/zf-zero-kernels/generated/`](crates/zf-zero-kernels/generated/):

| Kernel | Console Subsystem | Z3 Proof Invariants | Emitted Targets |
|---|---|---|---|
| [`untile_sw4kb.zero`](kernels/untile_sw4kb.zero) | Unified-memory `8x8` Morton micro-tile surface deswizzler | Exact 3D tile `[TH, TW, 64]` & 2D `[H, W]` bounds (`Z1001`), overflow-free Morton bit math (`Z1002`) | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`hdr_tonemap_pq.zero`](kernels/hdr_tonemap_pq.zero) | Linear HDR10 -> ACES Filmic & perceptual display curve | Denominator `>= 0.14 > 0` (`Z1301`), `sqrt` domain `>= 0.0` (`Z1302`), up to 8K (`N <= 33,554,432`) | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`frame_warp.zero`](kernels/frame_warp.zero) | Late-latch 3D motion-vector sub-pixel asynchronous frame warp | 5-tap stencil bounds (`Z1001`), neighborhood `[mn, mx]` anti-ghosting clamp | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`taa_resolve.zero`](kernels/taa_resolve.zero) | FSR2/PSSR-style 9-tap soft-AABB variance-clamped Temporal AA | 9-tap `3x3` bounds (`Z1001`), `sqrt` variance `>= 0` (`Z1302`), velocity denominator `>= 1.0` (`Z1301`) | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`cas_sharpen.zero`](kernels/cas_sharpen.zero) | 5-tap FidelityFX-style Contrast-Adaptive Spatial Sharpening | Non-zero contrast ratio & filter denominator `>= 0.5` (`Z1301`), `sqrt` safety (`Z1302`) | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |
| [`audio_spatial_mix.zero`](kernels/audio_spatial_mix.zero) | 4-channel console spatial audio stereo downmix & soft-clipper | `exp(-2*x)` clamped `<= 32.0 <= 88.0` overflow-free (`Z1302`), output strictly in `(-1, 1)` | `.comp`, `.metal`, `.sm90.cu`, `.sm100.cu`, `.gfx942.hip`, `.c` |

---

## Quickstart

### 1. Launch the 3D Desktop Emulator Studio GUI

```bash
cargo run --release -- ui
# Or double-click zero-frontier.exe on Windows!
```

### 2. Export, Run & Persist Standalone Textured 3D Xbox Series (`PE32+`) & PS5 (`ELF64`) ROMs

```bash
./target/release/zero-frontier gen-sample xbox-3d xbox_starfighter.exe
./target/release/zero-frontier gen-sample ps5-3d  ps5_cyber_arena.elf

./target/release/zero-frontier run xbox_starfighter.exe --frames 12 --lx 0.85 --btn 1 --taa 0.75 --save-state slot1.zfsave --dump-ppm xbox_3d.ppm
./target/release/zero-frontier run xbox_starfighter.exe --load-state slot1.zfsave --frames 6 --lx -0.75 --json
```

### 3. Build, Test & Verify `.zero` Z3 Proofs

```bash
cargo test --workspace
zero check kernels/taa_resolve.zero --target all
pytest -v
```

---

## Roadmap & Honest Current Scope

`zero-frontier` `v0.4.0` provides a clean-room multi-console `PE32+`/`ELF64` loader, MS x64 <-> SysV AMD64 ABI bridge, `W^X` HLE OS/VFS kernel with portable `.zfsave` Save/Load State files, scalar & packed 4-lane `x86_64` + `SSE2` (`XMM0..XMM15`) user-space guest execution, a near-plane clipped perspective-UV `Z-buffer` 3D rasterizer (`ZFTX`), 6 Z3-verified Tbench Zero GPU/audio compute passes (`36/36` formal target proofs), and an interactive Desktop Emulator Studio GUI. Running commercial retail AAA titles requires full `AVX2` guest JIT/AOT translation, complete DXIL / PSSL / AGC graphics shader compilation to live Vulkan 1.3 swapchains (`VK_KHR_dynamic_rendering`), multi-threaded HLE synchronization primitives, and legally user-decrypted retail game dumps. Contributions are welcome!

## License

Apache-2.0. See [LICENSE](LICENSE).
