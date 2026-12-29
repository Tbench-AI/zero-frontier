"""Zero-Frontier Python AI Shader & Multi-Console Compatibility Harness."""

from .harness import (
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

__all__ = [
    "EXPECTED_KERNELS",
    "EXPECTED_TARGETS",
    "audit_generated_proof_bundle",
    "ref_audio_spatial_mix",
    "ref_cas_sharpen",
    "ref_frame_warp",
    "ref_hdr_tonemap_pq",
    "ref_taa_resolve",
    "ref_untile_sw4kb",
]
