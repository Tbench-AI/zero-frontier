"""PyTorch CUDA/ROCm JIT loader for verified Zero kernel `untile_sw4kb`."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_untile_sw4kb_op(build_dir: str | Path, *, arch: str = 'sm90') -> Any:
    """Compile and load the verified CUDA (.cu) or AMD ROCm (.hip) kernel into PyTorch."""
    import torch
    from torch.utils.cpp_extension import load

    root = Path(build_dir)
    is_rocm = getattr(torch.version, 'hip', None) is not None
    kernel_src = root / ('untile_sw4kb.gfx942.hip' if is_rocm else f'untile_sw4kb.{arch}.cu')
    wrapper_src = Path(__file__).with_name('untile_sw4kb_torch.cpp')
    extra_cuda = ['-O3', '--offload-arch=gfx942'] if is_rocm else ['-O3']
    return load(
        name='zero_untile_sw4kb_ext',
        sources=[str(wrapper_src), str(kernel_src)],
        extra_cuda_cflags=extra_cuda,
        verbose=False,
    )
