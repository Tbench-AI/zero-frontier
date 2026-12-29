"""Differential numerical models & Z3 proof-bundle auditor for Zero-Frontier."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

EXPECTED_KERNELS: tuple[str, ...] = (
    "untile_sw4kb",
    "hdr_tonemap_pq",
    "cas_sharpen",
    "frame_warp",
    "taa_resolve",
    "audio_spatial_mix",
)

EXPECTED_TARGETS: tuple[str, ...] = (
    "cuda:sm90",
    "cuda:sm100",
    "hip:gfx942",
    "metal:apple",
    "vulkan:spirv",
    "cpu:c11",
)


def audit_generated_proof_bundle(repo_root: str | Path) -> dict[str, Any]:
    """Audits every compiled `.zero` kernel's `.verify.json`, `.abi.json`, shaders, and `.smt2` proofs."""
    root = Path(repo_root)
    gen_dir = root / "crates" / "zf-zero-kernels" / "generated"
    proofs_dir = gen_dir / "proofs"

    summary: dict[str, Any] = {
        "kernels_checked": 0,
        "verified_target_pairs": 0,
        "smt2_certificates": 0,
        "details": {},
    }

    for k in EXPECTED_KERNELS:
        verify_path = gen_dir / f"{k}.verify.json"
        abi_path = gen_dir / f"{k}.abi.json"
        if not verify_path.is_file() or not abi_path.is_file():
            raise FileNotFoundError(f"Missing verification or ABI manifest for `{k}` in {gen_dir}")

        verify_data = json.loads(verify_path.read_text(encoding="utf-8"))
        reports = verify_data.get("reports", [])
        by_target = {r["target"]: r for r in reports}

        for tgt in EXPECTED_TARGETS:
            if tgt not in by_target:
                raise AssertionError(f"Kernel `{k}` missing target `{tgt}` in {verify_path}")
            st = by_target[tgt]["status"]
            if st not in ("VERIFIED", "VERIFIED_CONDITIONAL"):
                raise AssertionError(f"Kernel `{k}` target `{tgt}` not verified: {st}")
            summary["verified_target_pairs"] += 1

        for ext in (".comp", ".metal", ".sm90.cu", ".sm100.cu", ".gfx942.hip", ".c", ".h"):
            artifact = gen_dir / f"{k}{ext}"
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty emitted backend artifact: {artifact}")

        smt_files = list(proofs_dir.glob(f"{k}.*.smt2"))
        if not smt_files:
            raise FileNotFoundError(f"No replayable Z3 `.smt2` proof certificates emitted for `{k}`")

        summary["kernels_checked"] += 1
        summary["smt2_certificates"] += len(smt_files)
        summary["details"][k] = {
            "targets": list(by_target.keys()),
            "smt2_count": len(smt_files),
        }

    return summary


def ref_untile_sw4kb(th: int, tw: int, tiled_3d: list[list[list[float]]]) -> list[list[float]]:
    """Reference 8x8 Morton micro-tile deswizzler -> [H, W] linear image."""
    h, w = th * 8, tw * 8
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            tx, ty = x // 8, y // 8
            lx, ly = x % 8, y % 8
            m = (
                (lx & 1)
                | ((ly & 1) << 1)
                | (((lx >> 1) & 1) << 2)
                | (((ly >> 1) & 1) << 3)
                | (((lx >> 2) & 1) << 4)
                | (((ly >> 2) & 1) << 5)
            )
            out[y][x] = float(tiled_3d[ty][tx][m])
    return out


def ref_hdr_tonemap_pq(exposure: float, hdr_in: list[float]) -> list[float]:
    """Reference ACES filmic + perceptual sqrt gamma display mapper."""
    out: list[float] = []
    for raw in hdr_in:
        v = max(float(raw), 0.0) * float(exposure)
        num = v * (2.51 * v + 0.03)
        den = v * (2.43 * v + 0.59) + 0.14
        mapped = min(max(num / den, 0.0), 1.0)
        out.append(math.sqrt(mapped))
    return out


def ref_cas_sharpen(sharpness: float, img: list[list[float]]) -> list[list[float]]:
    """Reference 5-tap Contrast-Adaptive Spatial Sharpening."""
    h = len(img)
    w = len(img[0])
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            c = min(max(float(img[y][x]), 0.0), 1.0)
            if 0 < x < w - 1 and 0 < y < h - 1:
                n = min(max(float(img[y - 1][x]), 0.0), 1.0)
                s = min(max(float(img[y + 1][x]), 0.0), 1.0)
                wv = min(max(float(img[y][x - 1]), 0.0), 1.0)
                e = min(max(float(img[y][x + 1]), 0.0), 1.0)
                mn = min(c, n, s, wv, e)
                mx = max(c, n, s, wv, e)
                headroom = max(min(mn, 1.0 - mx), 0.0)
                ratio = min(max(headroom / (mx + 0.001), 0.0), 1.0)
                amp = math.sqrt(ratio)
                wt = -0.125 * float(sharpness) * amp
                denom = 1.0 + 4.0 * wt
                val = (c + wt * (n + s + wv + e)) / denom
                out[y][x] = min(max(val, 0.0), 1.0)
            else:
                out[y][x] = c
    return out


def ref_frame_warp(
    dt: float,
    prev_frame: list[list[float]],
    mv_x: list[list[float]],
    mv_y: list[list[float]],
) -> list[list[float]]:
    """Reference sub-pixel optical-flow frame warp with neighborhood anti-ghosting clamp."""
    h = len(prev_frame)
    w = len(prev_frame[0])
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            c = min(max(float(prev_frame[y][x]), 0.0), 1.0)
            if 0 < x < w - 1 and 0 < y < h - 1:
                n = min(max(float(prev_frame[y - 1][x]), 0.0), 1.0)
                s = min(max(float(prev_frame[y + 1][x]), 0.0), 1.0)
                wv = min(max(float(prev_frame[y][x - 1]), 0.0), 1.0)
                e = min(max(float(prev_frame[y][x + 1]), 0.0), 1.0)
                mn = min(c, n, s, wv, e)
                mx = max(c, n, s, wv, e)
                gx = 0.5 * (e - wv)
                gy = 0.5 * (s - n)
                pred = c - float(dt) * (float(mv_x[y][x]) * gx + float(mv_y[y][x]) * gy)
                out[y][x] = min(max(pred, mn), mx)
            else:
                out[y][x] = c
    return out


def ref_taa_resolve(
    alpha: float,
    curr_frame: list[list[float]],
    history_frame: list[list[float]],
    mv_x: list[list[float]],
    mv_y: list[list[float]],
) -> list[list[float]]:
    """Reference 9-tap soft-AABB neighborhood-clamped Temporal Anti-Aliasing."""
    h = len(curr_frame)
    w = len(curr_frame[0])
    out = [[0.0] * w for _ in range(h)]
    a = float(alpha)
    for y in range(h):
        for x in range(w):
            c = min(max(float(curr_frame[y][x]), 0.0), 1.0)
            h_raw = min(max(float(history_frame[y][x]), 0.0), 1.0)
            if 0 < x < w - 1 and 0 < y < h - 1:
                n = min(max(float(curr_frame[y - 1][x]), 0.0), 1.0)
                s = min(max(float(curr_frame[y + 1][x]), 0.0), 1.0)
                wv = min(max(float(curr_frame[y][x - 1]), 0.0), 1.0)
                e = min(max(float(curr_frame[y][x + 1]), 0.0), 1.0)
                nw = min(max(float(curr_frame[y - 1][x - 1]), 0.0), 1.0)
                ne = min(max(float(curr_frame[y - 1][x + 1]), 0.0), 1.0)
                sw = min(max(float(curr_frame[y + 1][x - 1]), 0.0), 1.0)
                se = min(max(float(curr_frame[y + 1][x + 1]), 0.0), 1.0)
                mn_cross = min(c, n, s, wv, e)
                mx_cross = max(c, n, s, wv, e)
                mn_box = min(mn_cross, nw, ne, sw, se)
                mx_box = max(mx_cross, nw, ne, sw, se)
                mn = 0.5 * (mn_cross + mn_box)
                mx = 0.5 * (mx_cross + mx_box)
                h_clamped = min(max(h_raw, mn), mx)
                vx = float(mv_x[y][x])
                vy = float(mv_y[y][x])
                speed2 = max(vx * vx + vy * vy, 0.0)
                eff_alpha = a / (1.0 + 0.15 * speed2)
                blended = (1.0 - eff_alpha) * c + eff_alpha * h_clamped
                out[y][x] = min(max(blended, 0.0), 1.0)
            else:
                ba = 0.5 * a
                out[y][x] = min(max((1.0 - ba) * c + ba * h_raw, 0.0), 1.0)
    return out


def ref_audio_spatial_mix(
    master_gain: float,
    surround_gain: float,
    bed_4ch: list[list[float]],
) -> list[list[float]]:
    """Reference 4-channel spatial audio stereo downmix & sigmoid soft-clipper."""
    out: list[list[float]] = []
    for fl, fr, ctr, sur_in in bed_4ch:
        center = 0.70710678 * float(ctr)
        sur = float(surround_gain) * float(sur_in)
        raw_l = float(master_gain) * (float(fl) + center + 0.5 * sur)
        raw_r = float(master_gain) * (float(fr) + center - 0.5 * sur)
        cl = min(max(raw_l, -16.0), 16.0)
        cr = min(max(raw_r, -16.0), 16.0)
        sl = 2.0 / (1.0 + math.exp(-2.0 * cl)) - 1.0
        sr = 2.0 / (1.0 + math.exp(-2.0 * cr)) - 1.0
        out.append([sl, sr])
    return out
