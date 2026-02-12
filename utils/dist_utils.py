import os
import sys
import torch
import torch.nn as nn
import torch.distributed as dist
from datetime import timedelta
import random
import datetime

def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def maybe_init_dist_for_legacy(args):
    ic(is_dist_avail_and_initialized())
    if is_dist_avail_and_initialized():
        return False
    
    # If Accelerate is the launcher, do nothing
    if any(k in os.environ for k in (
        "ACCELERATE_PROCESS_INDEX",
        "ACCELERATE_LOCAL_PROCESS_INDEX",
        "ACCELERATE_NUM_PROCESSES",
        "ACCELERATE_LAUNCHED",           # present in many setups
        "ACCELERATE_USE_DEEPSPEED",
    )):
        return False
    
    ic(args.multi_gpus, args.world_size)
    if args.multi_gpus is None and args.world_size is not None and args.world_size == 1:
        os.environ['WORLD_SIZE'] = str(args.world_size)
        if torch.cuda.device_count() > 1: # to avoid data parallel mode being set by Transformers' Trainer
            ic(os.environ['CUDA_VISIBLE_DEVICES'])
            os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]
            print('CUDA_VISIBLE_DEVICES: ', os.environ['CUDA_VISIBLE_DEVICES'])
        return False
    
    init_distributed_mode(args)
    return True

def barrier_safe():
    if not (dist.is_available() and dist.is_initialized()):
        return
    if dist.get_backend() == "nccl":
        # make sure a CUDA context exists on this process
        if torch.cuda.is_available():
            _ = torch.empty(0, device=torch.device(f"cuda:{torch.cuda.current_device()}"))
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()

def init_distributed_mode(args):
    # launched with torch.distributed.launch
    ic('RANK' in os.environ and 'WORLD_SIZE' in os.environ)
    ic('SLURM_PROCID' in os.environ)
    ic(torch.cuda.is_available())
    
    if args.world_size is None and 'WORLD_SIZE' in os.environ:
        args.world_size = int(os.environ['WORLD_SIZE'])

    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ.get("RANK"))
        args.gpu = int(os.environ['LOCAL_RANK'])
    # launched with submitit on a slurm cluster
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    # launched naively with `python main_dino.py`
    # we manually add MASTER_ADDR and MASTER_PORT to env variables
    elif torch.cuda.is_available():
        print('Will run the code on one GPU.')
        args.rank, args.gpu, args.world_size = 0, 0, 1
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        if args.master_port is not None:
            os.environ['MASTER_PORT'] = str(args.master_port)
    else:
        print('Does not support training without GPU.')
        sys.exit(1)

    ic(args.dist_url)
    ic(args.gpu, args.world_size, args.rank)
    dist.init_process_group(
        backend="nccl" if dist.is_nccl_available() else "gloo",
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank,
        timeout=timedelta(seconds=300),
    )

    torch.cuda.set_device(args.gpu)
    ic(os.environ.get('CUDA_VISIBLE_DEVICES', []))
    # os.environ['CUDA_VISIBLE_DEVICES'] = 
    args.rank = args.gpu
    ic(args.rank, args.world_size, args.gpu)
    print('| distributed init (rank {}): {}'.format(
        args.rank, args.dist_url), flush=True)
    dist.barrier()
    setup_for_distributed(args.rank == 0)


def reduce_dict(input_dict, average=True):
    """
    Args:
        input_dict (dict): all the values will be reduced
        average (bool): whether to do average or sum
    Reduce the values in the dictionary from all processes so that all processes
    have the averaged results. Returns a dict with the same fields as
    input_dict, after reduction.
    """
    world_size = get_world_size()
    if world_size < 2:
        return input_dict
    with torch.no_grad():
        names = []
        values = []
        # sort the keys so that they are consistent across processes
        for k in sorted(input_dict.keys()):
            names.append(k)
            values.append(input_dict[k])
        values = torch.stack(values, dim=0)
        dist.all_reduce(values)
        if average:
            values /= world_size
        reduced_dict = {k: v for k, v in zip(names, values)}
    return reduced_dict


def reduce_tensor(tensor):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()
    return rt

def has_batchnorms(model):
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for name, module in model.named_modules():
        if isinstance(module, bn_types):
            return True
    return False

class GatherLayer(torch.autograd.Function):
    """
    Gathers tensors from all process and supports backward propagation for the gradients across processes.
    """
    @staticmethod
    def forward(ctx, x):
        if dist.is_available() and dist.is_initialized() and torch.distributed.get_world_size()>1:
            print("distributed")
            ctx.batch_size = x.shape[0]
            output = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
            dist.all_gather(output, x)
        else:
            output = [x]
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        if dist.is_available() and dist.is_initialized() and torch.distributed.get_world_size()>1:
            # all_gradients = torch.stack(grads)
            # dist.all_reduce(all_gradients)
            # grad_out = all_gradients[get_rank()]
            grad_input = torch.stack(grads).clone()
            torch.distributed.all_reduce(grad_input, op=torch.distributed.ReduceOp.SUM, async_op=False)

            idx_from = torch.distributed.get_rank() * ctx.batch_size
            idx_to = (torch.distributed.get_rank() + 1) * ctx.batch_size
            return grad_input[idx_from:idx_to]
        else:
            grad_out = grads[0]
        return grad_out


def gather_tensor(X, dim=0):
    """Gathers tensors from all processes, supporting backward propagation."""
    return torch.cat(GatherLayer.apply(X), dim=dim)