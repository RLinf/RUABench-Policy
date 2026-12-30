"""Short four-rank timing run; results are JSONL, model updates are disposable."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import sentencepiece
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel

from data import CachedData
from train import FlowLoss, MODEL_DIR, RLINF
from examples.pi05.serve import import_inference
from examples.pi05.training_v1 import model_observation


def choose(results):
    completed = [json.loads(line) for line in results.read_text().splitlines()]
    if not completed:
        raise ValueError('No completed throughput measurement')
    return max(completed, key=lambda r: r['samples_s'])['microbatch']


def measure(cache, results, candidates):
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    dist.init_process_group('nccl', device_id=device)
    world = dist.get_world_size()
    if world != 4:
        raise ValueError('This job is configured for four GPUs')
    data = CachedData(cache)
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(MODEL_DIR/'paligemma_tokenizer.model'))
    Pi0, Config, Observation = import_inference(RLINF)
    model = Pi0(Config(pi05=True, action_dim=32, action_horizon=50, max_token_len=384,
                       dtype='bfloat16'), num_steps=5, action_env_dim=32, action_chunk=50).float()
    model.load_state_dict(load_file(str(MODEL_DIR/'pi05_base_rlinf.safetensors')), strict=True)
    model.to(device).train()
    model.gradient_checkpointing_enable()
    net = DistributedDataParallel(FlowLoss(model),device_ids=[rank],broadcast_buffers=False,
                                  gradient_as_bucket_view=True,find_unused_parameters=True)
    optimizer = ZeroRedundancyOptimizer(list(model.parameters()),optimizer_class=torch.optim.AdamW,
                                        lr=1e-5,betas=(.9,.95),eps=1e-8,weight_decay=0.,foreach=True)
    local_batch = 128 // world
    for micro in candidates:
        if local_batch % micro:
            raise ValueError('Microbatch must divide the per-rank effective batch')
        times = []
        torch.cuda.reset_peak_memory_stats()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(data.batch,0,rank,local_batch)
            for step in range(3):
                dist.barrier()
                start = time.monotonic()
                items = future.result()
                if step < 2:
                    future = pool.submit(data.batch,step+1,rank,local_batch)
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0,local_batch,micro):
                    batch = items[offset:offset+micro]
                    obs = model_observation(batch,tokenizer,384,Observation,device)
                    act = torch.as_tensor(np.stack([x['actions'] for x in batch]),device=device)
                    mask = torch.as_tensor(np.stack([x['action_mask'] for x in batch]),device=device)
                    ctx = net.no_sync() if offset+micro < local_batch else nullcontext()
                    with ctx, torch.autocast('cuda',dtype=torch.bfloat16):
                        loss = net(obs,act,mask) / (local_batch//micro)
                    if not torch.isfinite(loss):
                        raise ValueError('Non-finite loss during throughput measurement')
                    loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                metrics = torch.stack([loss.detach(),grad.detach()])
                dist.all_reduce(metrics)
                torch.cuda.synchronize()
                elapsed = torch.tensor(time.monotonic()-start,device=device)
                dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
                if step:
                    times.append(elapsed.item())
        peak = torch.tensor(torch.cuda.max_memory_allocated()/2**30,device=device)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        if rank == 0:
            record = dict(microbatch=micro,global_batch=128,accumulation=local_batch//micro,
                          seconds=times,samples_s=128/statistics.mean(times),peak_allocated_gib=peak.item())
            with results.open('a') as f:
                print(json.dumps(record),file=f,flush=True)
            print(record,flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--select',action='store_true')
    parser.add_argument('--data',type=Path)
    parser.add_argument('--candidates',nargs='+',type=int,default=[16,32])
    args = parser.parse_args()
    if args.select:
        print(choose(args.results))
    else:
        try:
            measure(args.data,args.results,args.candidates)
        except torch.OutOfMemoryError:
            print('DEX_MICROBATCH_CUDA_OOM',flush=True)
            raise
