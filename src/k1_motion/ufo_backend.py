"""Select a real Torch GPU backend without changing learned or physical arithmetic."""

import torch


def torch_backend(module=torch):
    if not module.cuda.is_available():
        raise RuntimeError("UFO requires a real CUDA or HIP GPU; CPU production is unsupported")
    hip, cuda = module.version.hip, module.version.cuda
    if bool(hip) == bool(cuda):
        raise RuntimeError("Select one unambiguous Torch CUDA or HIP build")
    return "hip" if hip else "cuda"
