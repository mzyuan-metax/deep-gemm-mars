import inspect
import os
import torch
import torch.distributed as dist
from typing import Tuple

_local_rank = None


def init_dist(local_rank: int, num_local_ranks: int) -> Tuple[int, int, dist.ProcessGroup]:
    # NOTES: you may rewrite this function with your own cluster settings
    ip = os.getenv('MASTER_ADDR', '127.0.0.1')
    port = int(os.getenv('MASTER_PORT', '8361'))
    num_nodes = int(os.getenv('WORLD_SIZE', 1))
    node_rank = int(os.getenv('RANK', 0))

    # Set local rank
    global _local_rank
    _local_rank = local_rank

    sig = inspect.signature(dist.init_process_group)
    params = {
        'backend': 'nccl',
        'init_method': f'tcp://{ip}:{port}',
        'world_size': num_nodes * num_local_ranks,
        'rank': node_rank * num_local_ranks + local_rank,
    }
    if 'device_id' in sig.parameters:
        params['device_id'] = torch.device(f'cuda:{local_rank}')
    dist.init_process_group(**params)
    return num_nodes, num_local_ranks, dist.group.WORLD


def uneven_all_gather(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """All-gather a tensor whose size along ``dim`` may differ per rank."""
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    sizes = [torch.empty(1, dtype=torch.long, device=x.device) for _ in range(world_size)]
    dist.all_gather(sizes, torch.tensor([x.size(dim)], device=x.device))
    sizes = [s.item() for s in sizes]
    out = [torch.empty(sizes[i], *x.shape[1:], dtype=x.dtype, device=x.device)
           for i in range(world_size)]
    dist.all_gather(out, x)
    return torch.cat(out, dim=dim)