"""End-to-end Z3 proof audit & differential numerical test suite for Zero-Frontier."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from zero_frontier_harness import (  # noqa: E402
    EXPECTED_KERNELS,
    EXPECTED_TARGETS,
    audit_generated_proof_bundle,
    ref_audio_spatial_mix,
    ref_cas_sharpen,
    ref_frame_warp,
    ref_hdr_tonemap_pq,
    ref_taa_resolve,
    ref_untile_sw4kb,
)


def test_all_zero_kernels_z3_proof_bundles() -> None:
    report = audit_generated_proof_bundle(REPO_ROOT)
    assert report["kernels_checked"] == len(EXPECTED_KERNELS) == 6
    assert report["verified_target_pairs"] == len(EXPECTED_KERNELS) * len(EXPECTED_TARGETS) == 36
    assert report["smt2_certificates"] >= 36


def test_differential_parity_against_tbench_zero_simulator() -> None:
    try:
        from tbench_zero.frontend import parse_zero_file
        from tbench_zero.interpreter import simulate_kernel
    except ImportError:
        pytest.skip("tbench_zero package not installed in active Python interpreter")

    rng = random.Random(20261229)

    # 1. untile_sw4kb
    mod_untile = parse_zero_file(REPO_ROOT / "kernels" / "untile_sw4kb.zero")
    th, tw = 2, 3
    h, w = th * 8, tw * 8
    tiled_3d = [
        [[round(rng.uniform(0.0, 10.0), 4) for _ in range(64)] for _ in range(tw)]
        for _ in range(th)
    ]
    tiled_flat = [v for row in tiled_3d for tile in row for v in tile]
    out_flat = [0.0] * (h * w)
    simulate_kernel(
        mod_untile.kernels[0],
        {"TH": th, "TW": tw, "H": h, "W": w, "tiled": tiled_flat, "linear": out_flat},
    )
    expected_2d = ref_untile_sw4kb(th, tw, tiled_3d)
    expected_flat = [v for r in expected_2d for v in r]
    assert max(abs(a - b) for a, b in zip(out_flat, expected_flat)) < 1e-6

    # 2. hdr_tonemap_pq
    mod_hdr = parse_zero_file(REPO_ROOT / "kernels" / "hdr_tonemap_pq.zero")
    hdr_vals = [rng.uniform(-0.5, 12.0) for _ in range(64)]
    hdr_out = [0.0] * 64
    simulate_kernel(
        mod_hdr.kernels[0],
        {"N": 64, "exposure": 1.25, "hdr_in": hdr_vals, "display_out": hdr_out},
    )
    hdr_ref = ref_hdr_tonemap_pq(1.25, hdr_vals)
    assert max(abs(a - b) for a, b in zip(hdr_out, hdr_ref)) < 1e-5

    # 3. cas_sharpen
    mod_cas = parse_zero_file(REPO_ROOT / "kernels" / "cas_sharpen.zero")
    img_2d = [[rng.uniform(0.0, 1.0) for _ in range(12)] for _ in range(10)]
    img_flat = [v for r in img_2d for v in r]
    cas_out = [0.0] * 120
    simulate_kernel(
        mod_cas.kernels[0],
        {"H": 10, "W": 12, "sharpness": 0.75, "img": img_flat, "out": cas_out},
    )
    cas_ref = [v for r in ref_cas_sharpen(0.75, img_2d) for v in r]
    assert max(abs(a - b) for a, b in zip(cas_out, cas_ref)) < 1e-5

    # 4. frame_warp
    mod_fw = parse_zero_file(REPO_ROOT / "kernels" / "frame_warp.zero")
    mvx_2d = [[rng.uniform(-2.0, 2.0) for _ in range(12)] for _ in range(10)]
    mvy_2d = [[rng.uniform(-2.0, 2.0) for _ in range(12)] for _ in range(10)]
    fw_out = [0.0] * 120
    simulate_kernel(
        mod_fw.kernels[0],
        {
            "H": 10,
            "W": 12,
            "dt": 0.5,
            "prev_frame": img_flat,
            "mv_x": [v for r in mvx_2d for v in r],
            "mv_y": [v for r in mvy_2d for v in r],
            "warped": fw_out,
        },
    )
    fw_ref = [v for r in ref_frame_warp(0.5, img_2d, mvx_2d, mvy_2d) for v in r]
    assert max(abs(a - b) for a, b in zip(fw_out, fw_ref)) < 1e-5

    # 4b. taa_resolve
    mod_taa = parse_zero_file(REPO_ROOT / "kernels" / "taa_resolve.zero")
    hist_2d = [[rng.uniform(0.0, 1.0) for _ in range(12)] for _ in range(10)]
    taa_out = [0.0] * 120
    simulate_kernel(
        mod_taa.kernels[0],
        {
            "H": 10,
            "W": 12,
            "alpha": 0.82,
            "curr_frame": img_flat,
            "history_frame": [v for r in hist_2d for v in r],
            "mv_x": [v for r in mvx_2d for v in r],
            "mv_y": [v for r in mvy_2d for v in r],
            "resolved": taa_out,
        },
    )
    taa_ref = [v for r in ref_taa_resolve(0.82, img_2d, hist_2d, mvx_2d, mvy_2d) for v in r]
    assert max(abs(a - b) for a, b in zip(taa_out, taa_ref)) < 1e-5

    # 5. audio_spatial_mix
    mod_aud = parse_zero_file(REPO_ROOT / "kernels" / "audio_spatial_mix.zero")
    bed_2d = [[rng.uniform(-1.5, 1.5) for _ in range(4)] for _ in range(48)]
    aud_out = [0.0] * 96
    simulate_kernel(
        mod_aud.kernels[0],
        {
            "FRAMES": 48,
            "master_gain": 1.1,
            "surround_gain": 0.8,
            "bed": [v for r in bed_2d for v in r],
            "stereo_out": aud_out,
        },
    )
    aud_ref = [v for r in ref_audio_spatial_mix(1.1, 0.8, bed_2d) for v in r]
    assert max(abs(a - b) for a, b in zip(aud_out, aud_ref)) < 1e-5


def test_compiled_zero_frontier_cli_end_to_end(tmp_path: Path) -> None:
    cli_bin = os.environ.get("ZERO_FRONTIER_BIN")
    if not cli_bin:
        candidates = [
            REPO_ROOT / "target" / "release" / "zero-frontier",
            REPO_ROOT / "target" / "debug" / "zero-frontier",
            REPO_ROOT / "target" / "release" / "zero-frontier.exe",
            REPO_ROOT / "target" / "debug" / "zero-frontier.exe",
            REPO_ROOT / "zero-frontier.exe",
        ]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            pytest.skip("Compiled `zero-frontier` binary not present on current host OS")
        cli_bin = str(found)

    doc = json.loads(subprocess.check_output([cli_bin, "doctor", "--json"], text=True))
    assert doc["status"] == "ok"
    assert doc["verified_zero_kernels"] == 6

    pe_path = tmp_path / "sample_xbox.exe"
    subprocess.check_call([cli_bin, "gen-sample", "xbox-gdk", str(pe_path)])
    insp_xbox = json.loads(
        subprocess.check_output([cli_bin, "inspect", str(pe_path), "--json"], text=True)
    )
    assert insp_xbox["platform"] == "xbox-series-gdk"

    elf_path = tmp_path / "sample_orbis.elf"
    subprocess.check_call([cli_bin, "gen-sample", "ps-orbis", str(elf_path)])
    insp_ps = json.loads(
        subprocess.check_output([cli_bin, "inspect", str(elf_path), "--json"], text=True)
    )
    assert insp_ps["platform"] == "playstation-orbis-ps4"

    # Encrypted SELF container must be rejected cleanly
    enc_self = tmp_path / "encrypted.self"
    enc_self.write_bytes(bytes([0x4F, 0x15, 0x3D, 0x1D]) + b"\x00" * 128)
    proc = subprocess.run([cli_bin, "inspect", str(enc_self), "--json"], capture_output=True, text=True)
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["status"] == "rejected"

    ppm_out = tmp_path / "frame.ppm"
    demo_xbox = json.loads(
        subprocess.check_output(
            [
                cli_bin,
                "run-demo",
                "--platform",
                "xbox",
                "--width",
                "64",
                "--height",
                "64",
                "--dump-ppm",
                str(ppm_out),
                "--json",
            ],
            text=True,
        )
    )
    demo_ps5 = json.loads(
        subprocess.check_output(
            [
                cli_bin,
                "run-demo",
                "--platform",
                "ps5",
                "--width",
                "64",
                "--height",
                "64",
                "--json",
            ],
            text=True,
        )
    )
    assert demo_xbox["frame_sha256"] == demo_ps5["frame_sha256"]
    assert ppm_out.read_bytes().startswith(b"P6\n64 64\n255\n")

    # Tight end-to-end x86_64 guest executable verification (Xbox PE32+ & PlayStation ELF64)
    for plat, expected_plat in (("xbox", "xbox-series-gdk"), ("ps5", "playstation-prospero-ps5")):
        idle = json.loads(
            subprocess.check_output(
                [cli_bin, "play-test", "--platform", plat, "--lx", "0.0", "--ly", "0.0", "--json"],
                text=True,
            )
        )
        moved = json.loads(
            subprocess.check_output(
                [
                    cli_bin,
                    "play-test",
                    "--platform",
                    plat,
                    "--lx",
                    "0.95",
                    "--ly",
                    "-0.85",
                    "--btn",
                    "1",
                    "--json",
                ],
                text=True,
            )
        )
        assert idle["platform"] == expected_plat
        assert idle["exit_rax"] == 0 and moved["exit_rax"] == 0
        assert idle["instructions_executed"] > 20000
        assert (idle["player_x"], idle["player_y"]) == (32, 20)
        assert moved["player_x"] > idle["player_x"] + 8
        assert moved["player_y"] < idle["player_y"] - 4
        assert moved["frame_sha256"] != idle["frame_sha256"]

    # v0.4.0 Tight 3D ZFTX + SSE2 + TAA + VFS + .zfsave Persistence Verification
    for sample_kind, expected_plat in (
        ("xbox-3d", "xbox-series-gdk"),
        ("ps5-3d", "playstation-prospero-ps5"),
    ):
        rom_path = tmp_path / f"{sample_kind}.bin"
        ppm_3d = tmp_path / f"{sample_kind}.ppm"
        save_path = tmp_path / f"{sample_kind}.zfsave"
        subprocess.check_call([cli_bin, "gen-sample", sample_kind, str(rom_path)])

        f1 = json.loads(
            subprocess.check_output(
                [
                    cli_bin,
                    "run",
                    str(rom_path),
                    "--frames",
                    "2",
                    "--lx",
                    "0.90",
                    "--ly",
                    "-0.60",
                    "--btn",
                    "1",
                    "--taa",
                    "0.75",
                    "--save-state",
                    str(save_path),
                    "--json",
                ],
                text=True,
            )
        )
        f6 = json.loads(
            subprocess.check_output(
                [
                    cli_bin,
                    "run",
                    str(rom_path),
                    "--frames",
                    "6",
                    "--lx",
                    "0.90",
                    "--ly",
                    "-0.60",
                    "--btn",
                    "1",
                    "--taa",
                    "0.75",
                    "--dump-ppm",
                    str(ppm_3d),
                    "--json",
                ],
                text=True,
            )
        )
        f3_expected = json.loads(
            subprocess.check_output(
                [
                    cli_bin,
                    "run",
                    str(rom_path),
                    "--frames",
                    "3",
                    "--lx",
                    "0.90",
                    "--ly",
                    "-0.60",
                    "--btn",
                    "1",
                    "--taa",
                    "0.75",
                    "--json",
                ],
                text=True,
            )
        )
        f3_from_save = json.loads(
            subprocess.check_output(
                [
                    cli_bin,
                    "run",
                    str(rom_path),
                    "--load-state",
                    str(save_path),
                    "--frames",
                    "1",
                    "--lx",
                    "0.90",
                    "--ly",
                    "-0.60",
                    "--btn",
                    "1",
                    "--taa",
                    "0.75",
                    "--json",
                ],
                text=True,
            )
        )
        assert f1["platform"] == expected_plat
        assert f1["resolution"] == "160x96"
        assert f1["vfs_ops_count"] == 3
        assert f1["triangles_3d"] >= 9
        assert f6["frames_executed"] == 6
        assert f6["triangles_3d"] >= 9
        assert f6["player_x"] > f1["player_x"]
        assert f6["score"] > f1["score"]
        assert f6["frame_sha256"] != f1["frame_sha256"]
        assert f3_from_save["frames_executed"] == 3
        assert f3_from_save["frame_sha256"] == f3_expected["frame_sha256"]
        assert save_path.read_bytes().startswith(b"ZFSAVE04")
        assert ppm_3d.read_bytes().startswith(b"P6\n160 96\n255\n")


