"""PyTorch CUDA/ROCm JIT loader for verified Zero kernel `hdr_tonemap_pq`."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_hdr_tonemap_pq_op(build_dir: str | Path, *, arch: str = 'sm90') -> Any:
    """Compile and load the verified CUDA (.cu) or AMD ROCm (.hip) kernel into PyTorch."""
    import torch
    from torch.utils.cpp_extension import load

    root = Path(build_dir)
    is_rocm = getattr(torch.version, 'hip', None) is not None
    kernel_src = root / ('hdr_tonemap_pq.gfx942.hip' if is_rocm else f'hdr_tonemap_pq.{arch}.cu')
    wrapper_src = Path(__file__).with_name('hdr_tonemap_pq_torch.cpp')
    extra_cuda = ['-O3', '--offload-arch=gfx942'] if is_rocm else ['-O3']
    return load(
        name='zero_hdr_tonemap_pq_ext',
        sources=[str(wrapper_src), str(kernel_src)],
        extra_cuda_cflags=extra_cuda,
        verbose=False,
    )
