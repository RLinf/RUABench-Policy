"""Eight-card full fine-tuning, with a frozen per-hand Training v1 interface."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import math
import os
import random
import shutil
import time
from training_trace import TrainingTrace

import numpy as np
import torch
import torch_musa
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel
import sentencepiece
from safetensors.torch import save_file, load_file

from absolute_data import CachedData, WORK, BASE, TASKS, write, SCHEMA
from absolute_codec import CODEC_SHA256
from paths import RLINF, MODEL_DIR
from examples.pi05.serve import sha256, RLINF_COMMIT, import_inference
from examples.pi05.training_v1 import model_observation, package_identity

def learning_rate(step):
    if step < 5:
        return 5e-5 * (step + 1) / 5
    return 5e-6 + 4.5e-5 * (1 + math.cos(math.pi * (step - 5) / 4995)) / 2

class FlowLoss(torch.nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model

    def forward(self, observation, actions, mask):
        errors = self.model.compute_loss(observation, actions, train=False)
        # Each sampled frame receives equal weight, regardless of active dimensions.
        numerator = (errors * mask).sum(dim=(1, 2))
        denominator = mask.sum(dim=(1, 2))
        assert torch.all(denominator > 0)
        return (numerator / denominator).mean()

def save_checkpoint(output, step, model, optimizer, config, rank, world):
    dest = output / f'checkpoint_{step:06d}'; partial = dest.with_suffix('.partial')
    if rank == 0:
        partial.mkdir(exist_ok=False)
    dist.barrier()
    torch.save(dict(optimizer=optimizer.optim.state_dict(), step=step, world=world,
                    torch_rng=torch.get_rng_state(), musa_rng=torch.musa.get_rng_state(),
                    numpy_rng=np.random.get_state(), python_rng=random.getstate()),
               partial / f'optimizer_rank{rank}.pt')
    dist.barrier()
    if rank == 0:
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(partial / 'model.safetensors'))
        contract = dict(config, schema=SCHEMA,
                        checkpoint_sha256=sha256(partial / 'model.safetensors'), training_steps=step)
        write(partial / 'contract.json', contract)
        partial.rename(dest)
        write(output / 'latest.json', dict(step=step, path=str(dest)))
        # Keep two complete checkpoints; partial writes never replace a good one.
        complete = sorted(p for p in output.glob('checkpoint_*')
                          if p.is_dir() and not p.name.endswith('.partial')
                          and (p / 'contract.json').exists())
        for old in complete[:-2]:
            shutil.rmtree(old)
    dist.barrier()
    return dest

def main(args):
    os.umask(0o002)
    rank = int(os.environ['LOCAL_RANK']); world = int(os.environ['WORLD_SIZE'])
    assert world == 8
    assert 128 % (world * args.microbatch) == 0
    accumulation = 128 // (world * args.microbatch)
    torch.musa.set_device(rank); torch.set_num_threads(2)
    dist.init_process_group('mccl')
    device = torch.device(f'musa:{rank}')
    random.seed(42 + rank); np.random.seed(42 + rank)
    torch.manual_seed(42); torch.musa.manual_seed_all(42 + rank)
    data = CachedData(args.hand)
    out = WORK / 'outputs' / args.name
    if rank == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.mkdir(exist_ok=args.resume)
    dist.barrier()
    trace = TrainingTrace(out, rank, __file__)
    trace.mark(0, 'loading_checkpoint')
    tokenizer_path = MODEL_DIR / 'paligemma_tokenizer.model'
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
    checkpoint = MODEL_DIR / 'pi05_base_rlinf.safetensors'
    resume = json.loads((out / 'latest.json').read_text()) if args.resume else None
    if resume:
        if resume['step'] >= args.stop_after:
            raise ValueError('Requested stopping point must be later than the resume checkpoint')
        checkpoint = Path(resume['path']) / 'model.safetensors'
    Pi0, Pi0Config, Observation = import_inference(RLINF)
    model = Pi0(Pi0Config(pi05=True, action_dim=32, action_horizon=50, max_token_len=384,
                         dtype='bfloat16'), num_steps=5, action_env_dim=32, action_chunk=50).float()
    weights = load_file(str(checkpoint)); model.load_state_dict(weights, strict=True)
    if resume:
        assert all(torch.equal(model.state_dict()[key], value) for key, value in weights.items())
    del weights
    # All parameters get FP32 optimizer updates; computation uses BF16 autocast.
    model.float().to(device).train(); model.gradient_checkpointing_enable()
    assert all(p.requires_grad for p in model.parameters())
    wrapped = DistributedDataParallel(FlowLoss(model), device_ids=[rank],
              broadcast_buffers=False, gradient_as_bucket_view=True, find_unused_parameters=True)
    optimizer = ZeroRedundancyOptimizer(list(model.parameters()), optimizer_class=torch.optim.AdamW,
                  lr=5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, foreach=True)
    step0 = 0
    if resume:
        state = torch.load(Path(resume['path']) / f'optimizer_rank{rank}.pt', map_location='cpu', weights_only=False)
        assert state['world'] == world and state['step'] == resume['step']
        optimizer.optim.load_state_dict(state['optimizer']); step0 = state['step']
        torch.set_rng_state(state['torch_rng']); torch.musa.set_rng_state(state['musa_rng'])
        np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
        if rank == 0:
            write(out/'resume_validation.json', dict(passed=True, restored_step=step0,
                  model_weights_exact=True, fp32_weights_preserved=True, optimizer_and_rng_restored=True))
    config = dict(action_encoding='absolute_target_ref6', references=data.references,
                  codec_sha256=CODEC_SHA256, only_ablation='wrist_action_target', hand=args.hand, hands=[args.hand], tasks=TASKS, steps=5000,
                  diagnostic_only=args.diagnostic, dataset=package_identity(), seed=42,
                  full_finetuning=True, global_batch=128, microbatch=args.microbatch, accumulation=accumulation,
                  world_size=world, optimizer='AdamW ZeRO-1', betas=[0.9,0.95], weight_decay=0,
                  lr=5e-5, lr_end=5e-6, warmup_steps=5, schedule='cosine',
                  action_horizon=25, token_horizon=50, max_token_len=384, inference_steps=5,
                  token_layout='ego_interleave32', execution_horizon=8, image_augmentation=False,
                  loss='mean of each frame valid-coordinate flow-matching MSE',
                  trainable_parameters=sum(p.numel() for p in model.parameters()),
                  normalization_scope='one_hand_all_six_training_tasks', statistics=data.stats,
                  statistics_sha256=data.ready['statistics_sha256'], upstream_commit=RLINF_COMMIT,
                  initialization_sha256=json.loads((BASE/'reports/base_conversion.json').read_text())['sha256'],
                  tokenizer_sha256=sha256(tokenizer_path), camera_views=['front','wrist_left','wrist_right'])
    if rank == 0:
        if resume:
            prior = json.loads((out / 'run.json').read_text())
            assert prior == config, 'Resume configuration changed'
        else:
            write(out / 'run.json', config)
    pool = ThreadPoolExecutor(1)
    future = pool.submit(data.batch, step0, rank, 128 // world)
    start = time.monotonic(); torch.musa.reset_peak_memory_stats()
    last_path = None
    for step in range(step0, args.stop_after):
        trace.mark(step + 1, 'waiting_for_batch')
        tick = time.monotonic(); items = future.result()
        trace.mark(step + 1, 'batch_ready')
        if step + 1 < args.stop_after:
            future = pool.submit(data.batch, step + 1, rank, 128 // world)
        optimizer.zero_grad(set_to_none=True)
        for g in optimizer.param_groups:
            g['lr'] = learning_rate(step)
        value = 0.0
        for acc in range(accumulation):
            batch = items[acc*args.microbatch:(acc+1)*args.microbatch]
            trace.mark(step + 1, 'input_transfer')
            obs = model_observation(batch, tokenizer, 384, Observation, device)
            actions = torch.as_tensor(np.stack([i['actions'] for i in batch]), device=device)
            mask = torch.as_tensor(np.stack([i['action_mask'] for i in batch]), device=device)
            from contextlib import nullcontext
            sync = wrapped.no_sync() if acc < accumulation - 1 else nullcontext()
            trace.mark(step + 1, 'forward')
            with sync, torch.autocast('musa', dtype=torch.bfloat16):
                loss = wrapped(obs, actions, mask) / accumulation
            assert torch.isfinite(loss)
            trace.mark(step + 1, 'backward')
            loss.backward(); value += float(loss.detach())
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        assert float(grad) > 0
        trace.mark(step + 1, 'optimizer')
        optimizer.step(); torch.musa.synchronize()
        metrics = torch.tensor([value, float(grad)], device=device)
        trace.mark(step + 1, 'metrics_all_reduce')
        dist.all_reduce(metrics); metrics /= world
        torch.musa.synchronize()
        trace.mark(step + 1, 'update_complete')
        if rank == 0:
            row = dict(step=step+1, loss=float(metrics[0]), grad_norm=float(metrics[1]),
                       lr=learning_rate(step), seconds=time.monotonic()-start,
                       seconds_per_step=time.monotonic()-tick,
                       peak_gib=torch.musa.max_memory_allocated()/2**30)
            with (out/'loss.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            write(out/'progress.json', row)
            if step < 5 or (step+1) % 10 == 0:
                print(json.dumps(row), flush=True)
        if (step+1) % 250 == 0 or step+1 == args.stop_after:
            trace.mark(step + 1, 'checkpoint_start')
            last_path = save_checkpoint(out, step+1, model, optimizer, config, rank, world)
            trace.mark(step + 1, 'checkpoint_complete')
    pool.shutdown()
    if rank == 0:
        write(out/'TRAINING_COMPLETE.json', dict(completed_updates=args.stop_after, diagnostic_only=args.diagnostic,
              checkpoint=str(last_path), elapsed_seconds=time.monotonic()-start))
    trace.mark(args.stop_after, 'training_complete')
    trace.close()
    dist.barrier(); dist.destroy_process_group()

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--hand', required=True); p.add_argument('--name', required=True)
    p.add_argument('--microbatch', type=int, default=16); p.add_argument('--stop-after', type=int, default=5000)
    p.add_argument('--diagnostic', action='store_true'); p.add_argument('--resume', action='store_true')
    a=p.parse_args()
    if Path(a.name).name != a.name or a.name in ('.', '..'):
        p.error('name must be a directory name')
    if not 1 <= a.stop_after <= 5000 or a.microbatch < 1:
        p.error('stop-after must be in [1,5000] and microbatch must be positive')
    assert a.stop_after == 5000 or a.diagnostic
    main(a)
