"""PyTorch CUDA/ROCm JIT loader for verified Zero kernel `audio_spatial_mix`."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_audio_spatial_mix_op(build_dir: str | Path, *, arch: str = 'sm90') -> Any:
    """Compile and load the verified CUDA (.cu) or AMD ROCm (.hip) kernel into PyTorch."""
    import torch
    from torch.utils.cpp_extension import load

    root = Path(build_dir)
    is_rocm = getattr(torch.version, 'hip', None) is not None
    kernel_src = root / ('audio_spatial_mix.gfx942.hip' if is_rocm else f'audio_spatial_mix.{arch}.cu')
    wrapper_src = Path(__file__).with_name('audio_spatial_mix_torch.cpp')
    extra_cuda = ['-O3', '--offload-arch=gfx942'] if is_rocm else ['-O3']
    return load(
        name='zero_audio_spatial_mix_ext',
        sources=[str(wrapper_src), str(kernel_src)],
        extra_cuda_cflags=extra_cuda,
        verbose=False,
    )
