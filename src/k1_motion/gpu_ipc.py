"""Share device buffers from an isolated child using the parent's device numbering.

The child exposes one physical GPU as logical cuda:0. Parent processes can map
both GPUs, but issue arithmetic only on their primary GPU; contiguous P2P copies
access secondary buffers. Keep the producer alive until imported buffers die.
"""

from torch.multiprocessing.reductions import reduce_tensor, rebuild_cuda_tensor


def export_cuda_tensor(tensor, recipient_device):
    rebuild, arguments = reduce_tensor(tensor)
    if rebuild is not rebuild_cuda_tensor:
        raise ValueError("GPU IPC export requires a CUDA tensor")
    arguments = list(arguments)
    arguments[6] = int(recipient_device)
    return tuple(arguments)


def import_cuda_tensor(arguments):
    return rebuild_cuda_tensor(*arguments)
