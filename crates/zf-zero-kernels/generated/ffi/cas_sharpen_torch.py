"""PyTorch CUDA/ROCm JIT loader for verified Zero kernel `cas_sharpen`."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_cas_sharpen_op(build_dir: str | Path, *, arch: str = 'sm90') -> Any:
    """Compile and load the verified CUDA (.cu) or AMD ROCm (.hip) kernel into PyTorch."""
    import torch
    from torch.utils.cpp_extension import load

    root = Path(build_dir)
    is_rocm = getattr(torch.version, 'hip', None) is not None
    kernel_src = root / ('cas_sharpen.gfx942.hip' if is_rocm else f'cas_sharpen.{arch}.cu')
    wrapper_src = Path(__file__).with_name('cas_sharpen_torch.cpp')
    extra_cuda = ['-O3', '--offload-arch=gfx942'] if is_rocm else ['-O3']
    return load(
        name='zero_cas_sharpen_ext',
        sources=[str(wrapper_src), str(kernel_src)],
        extra_cuda_cflags=extra_cuda,
        verbose=False,
    )
