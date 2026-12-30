"""CUDA/RUABench port of DexJoCo-X training/egopi/train.py (47f2c990)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import math
import os
import random
import time
from training_trace import TrainingTrace

import numpy as np
import torch

import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel
import sentencepiece
from safetensors.torch import save_file, load_file

from data import CachedData, write, SCHEMA, JOINT_NAMES
ROOT = Path(__file__).resolve().parents[1]
RLINF = ROOT / 'RLinf'
MODEL_DIR = ROOT / 'validation' / 'base'
from examples.pi05.serve import sha256, RLINF_COMMIT, import_inference
from examples.pi05.training_v1 import model_observation

class SampledTrainingTrace(TrainingTrace):
    """Keep milestones on every rank and detailed traces on sampled updates."""
    def __init__(self, output, rank, source, interval):
        super().__init__(output, rank, source)
        self.interval = interval

    def mark(self, step, stage):
        if step % self.interval == 0 or stage in ('loading_checkpoint', 'checkpoint_start', 'checkpoint_complete', 'training_complete'):
            super().mark(step, stage)


def learning_rate(step, steps, peak=5e-5):
    if step < 5:
        return peak * (step + 1) / 5
    return 5e-6 + (peak - 5e-6) * (1 + math.cos(math.pi * (step - 5) / max(1, steps - 5))) / 2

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
    dest = output / f'checkpoint_{step:06d}'; partial = dest.with_suffix('.partial-' + os.environ['TORCHELASTIC_RUN_ID'].replace('/', '_'))
    if rank == 0:
        if dest.exists():
            raise FileExistsError(dest)
        partial.mkdir(exist_ok=False)
    dist.barrier()
    torch.save(dict(optimizer=optimizer.optim.state_dict(), step=step, world=world,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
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
    dist.barrier()
    return dest

def rank_layout(visible_devices, diagnostic=False):
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    local_world = int(os.environ['LOCAL_WORLD_SIZE'])
    world = int(os.environ['WORLD_SIZE'])
    if not (0 <= rank < world and 0 <= local_rank < local_world):
        raise ValueError('Invalid torchrun rank assignment')
    if not diagnostic and (world < 2 or local_world != visible_devices):
        raise ValueError('Formal train requires all allocated GPUs and at least two devices')
    return rank, local_rank, world


def reduce_update(value, grad, device, world, deadline_epoch):
    reached = deadline_epoch is not None and time.time() >= deadline_epoch
    metrics = torch.tensor([value, float(grad), float(reached)], device=device)
    dist.all_reduce(metrics)
    metrics[:2] /= world
    return metrics, bool(metrics[2].item())


def init_device(local_rank):
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    dist.init_process_group('nccl', device_id=device)
    return device


def main(args):
    os.umask(0o002)
    rank, local_rank, world = rank_layout(torch.cuda.device_count(), args.diagnostic)
    batch_size = world * args.microbatch if args.diagnostic else args.global_batch
    if batch_size % (world * args.microbatch):
        raise ValueError('Global batch must be divisible by world size times microbatch')
    first_save = getattr(args, "save_from", None) or args.save_every
    accumulation = batch_size // (world * args.microbatch)
    torch.set_num_threads(2)
    device = init_device(local_rank)
    random.seed(42 + rank); np.random.seed(42 + rank)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42 + rank)
    data = CachedData(args.data)
    if not args.diagnostic and data.ready['diagnostic']:
        raise ValueError('Diagnostic cache cannot be used for a formal run')
    out = args.output_root.resolve() / args.name
    if rank == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.mkdir(exist_ok=args.resume)
    dist.barrier()
    trace_interval = getattr(args, 'trace_interval', 1)
    vision_recompute = not getattr(args, 'no_vision_recompute', False)
    trace = SampledTrainingTrace(out, rank, __file__, trace_interval)
    if rank == 0:
        report_path = out / 'runtime_execution.json'
        report = json.loads(report_path.read_text())
        report.update(trace_interval=trace_interval, vision_recompute=vision_recompute, first_checkpoint_step=first_save, checkpoint_interval=args.save_every, deadline_epoch=args.deadline_epoch, retained_checkpoints='all', stop_after=args.stop_after, schedule_steps=args.steps)
        write(report_path, report)
    trace.mark(0, 'loading_checkpoint')
    tokenizer_path = MODEL_DIR / 'paligemma_tokenizer.model'
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
    checkpoint = MODEL_DIR / 'pi05_base_rlinf.safetensors'
    base_hash = (MODEL_DIR/'weights.sha256').read_text().strip()
    if rank == 0 and not args.resume and sha256(checkpoint) != base_hash:
        raise ValueError('Base checkpoint digest differs from verified conversion')
    dist.barrier()
    resume = json.loads((out / 'latest.json').read_text()) if args.resume else None
    if resume:
        if resume['step'] >= args.stop_after:
            raise ValueError('Requested stopping point must be later than the resume checkpoint')
        checkpoint = Path(resume['path']) / 'model.safetensors'
        contract = json.loads(checkpoint.with_name('contract.json').read_text())
        if contract['world_size'] != world or contract['dataset'] != data.ready or contract['initialization_sha256'] != base_hash:
            raise ValueError('Resume world size, dataset, or base checkpoint differs')
        if rank == 0 and sha256(checkpoint) != contract['checkpoint_sha256']:
            raise ValueError('Resume checkpoint digest mismatch')
        dist.barrier()
    Pi0, Pi0Config, Observation = import_inference(RLINF)
    probe_view = getattr(args, 'probe_masked_view', False)
    if probe_view:
        from masked_view import camera_aware_class, probe
        Pi0 = camera_aware_class(Pi0)
    model = Pi0(Pi0Config(pi05=True, action_dim=32, action_horizon=50, max_token_len=384,
                         dtype='bfloat16'), num_steps=5, action_env_dim=32, action_chunk=50).float()
    weights = load_file(str(checkpoint)); model.load_state_dict(weights, strict=True)
    if resume:
        assert all(torch.equal(model.state_dict()[key], value) for key, value in weights.items())
    del weights
    # All parameters get FP32 optimizer updates; computation uses BF16 autocast.
    model.float().to(device).train(); model.gradient_checkpointing_enable()
    if not vision_recompute:
        model.img.encoder.gradient_checkpointing = False
        assert model.llm.gradient_checkpointing and not model.img.encoder.gradient_checkpointing
    assert all(p.requires_grad for p in model.parameters())
    wrapped = DistributedDataParallel(FlowLoss(model), device_ids=[local_rank],
              broadcast_buffers=False, gradient_as_bucket_view=True, find_unused_parameters=True)
    optimizer = ZeroRedundancyOptimizer(list(model.parameters()), optimizer_class=torch.optim.AdamW,
                  lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, foreach=not args.diagnostic)
    step0 = 0
    if resume:
        state = torch.load(Path(resume['path']) / f'optimizer_rank{rank}.pt', map_location='cpu', weights_only=False)
        assert state['world'] == world and state['step'] == resume['step']
        optimizer.optim.load_state_dict(state['optimizer']); step0 = state['step']
        torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state(state['cuda_rng'])
        np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
        if rank == 0:
            write(out/'resume_validation.json', dict(passed=True, restored_step=step0,
                  model_weights_exact=True, fp32_weights_preserved=True, optimizer_and_rng_restored=True))
    if probe_view:
        if resume:
            model.skip_masked_wrist = json.loads((out/'run.json').read_text())['skip_masked_left_wrist']
        else:
            sample = data.batch(0, rank, args.microbatch)
            obs = model_observation(sample, tokenizer, 384, Observation, device)
            acts = torch.as_tensor(np.stack([i['actions'] for i in sample]), device=device)
            masks = torch.as_tensor(np.stack([i['action_mask'] for i in sample]), device=device)
            probe_result = probe(model, wrapped, obs, acts, masks, device)
            if rank == 0:
                write(out/'masked_view_probe.json', probe_result)
            del obs, acts, masks, sample
    config = dict(action_encoding='absolute_fr3_wave_joint_setpoints_rad', joints=JOINT_NAMES,
                  adapter_sha256=sha256(Path(__file__).with_name('data.py')), trainer_sha256=sha256(__file__),
                  hand='sharpa_wave', tasks=sorted(data.ready['train_frames']), steps=args.steps,
                  diagnostic_only=args.diagnostic, dataset=data.ready, seed=42,
                  full_finetuning=True, global_batch=batch_size, microbatch=args.microbatch, accumulation=accumulation,
                  world_size=world, optimizer='AdamW ZeRO-1', betas=[0.9,0.95], weight_decay=0,
                  lr=args.peak_lr, lr_end=5e-6, warmup_steps=5, schedule='cosine',
                  action_horizon=25, token_horizon=50, max_token_len=384, inference_steps=5,
                  token_layout='ego_interleave32', execution_horizon=8, image_augmentation=False,
                  loss='mean of each frame valid-coordinate flow-matching MSE',
                  trainable_parameters=sum(p.numel() for p in model.parameters()),
                  normalization_scope='training_frames_all_selected_tasks', statistics=data.stats,
                  statistics_sha256=data.ready['statistics_sha256'], upstream_commit=RLINF_COMMIT,
                  initialization_sha256=base_hash,
                  tokenizer_sha256=sha256(tokenizer_path), camera_views=['front','wrist_left','wrist_right'])
    if probe_view:
        config['skip_masked_left_wrist'] = model.skip_masked_wrist
    if rank == 0:
        if resume:
            prior = json.loads((out / 'run.json').read_text())
            # Compatible trainer revisions preserve sampler, objective, optimizer and parameter layout.
            if prior['trainer_sha256'] in {'9c8a88a98e79e20a4e6107d34ec498c7173396207c4cd432973dd7bd99ae7aa1',
                                          'f725641857f4b8c33587e2bb2c06035fef70d678bda6a4059f7c5cadf238e9bd',
                                          'e5e27244efc45346e400caa19eea168ca5d86b234702c540021474b43808296d',
                                          'd92aa972513012b137a3400367133f1d9ee925698bf5e555e64e079ec5ebe1d3'}:
                prior['trainer_sha256'] = config['trainer_sha256']
            assert prior == config, 'Resume configuration changed'
        else:
            write(out / 'run.json', config)
    pool = ThreadPoolExecutor(1)
    future = pool.submit(data.batch, step0, rank, batch_size // world)
    elapsed_base = 0.0
    if rank == 0 and resume:
        progress = json.loads((out/'progress.json').read_text())
        if progress['step'] == step0:
            elapsed_base = progress['seconds']
    start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    last_path = Path(resume['path']) if resume else None
    time_limit = False
    for step in range(step0, args.stop_after):
        trace.mark(step + 1, 'waiting_for_batch')
        tick = time.monotonic(); items = future.result()
        trace.mark(step + 1, 'batch_ready')
        if step + 1 < args.stop_after:
            future = pool.submit(data.batch, step + 1, rank, batch_size // world)
        optimizer.zero_grad(set_to_none=True)
        for g in optimizer.param_groups:
            g['lr'] = learning_rate(step, args.steps, args.peak_lr)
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
            with sync, torch.autocast('cuda', dtype=torch.bfloat16):
                loss = wrapped(obs, actions, mask) / accumulation
            assert torch.isfinite(loss)
            trace.mark(step + 1, 'backward')
            loss.backward(); value += float(loss.detach())
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        assert float(grad) > 0
        trace.mark(step + 1, 'optimizer')
        optimizer.step(); torch.cuda.synchronize()
        trace.mark(step + 1, 'metrics_all_reduce')
        requested = rank == 0 and (out/'SAVE_AND_STOP').is_file()
        metrics, time_limit = reduce_update(value, grad, device, world, 0 if requested else args.deadline_epoch)
        torch.cuda.synchronize()
        trace.mark(step + 1, 'update_complete')
        if rank == 0:
            row = dict(step=step+1, loss=float(metrics[0]), grad_norm=float(metrics[1]),
                       lr=learning_rate(step, args.steps, args.peak_lr), seconds=elapsed_base+time.monotonic()-start,
                       seconds_per_step=time.monotonic()-tick,
                       peak_gib=torch.cuda.max_memory_allocated()/2**30)
            with (out/'loss.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            write(out/'progress.json', row)
            if step < 5 or (step+1) % 10 == 0:
                print(json.dumps(row), flush=True)
        periodic_save = step+1 >= first_save and (step+1-first_save) % args.save_every == 0
        if periodic_save or step+1 == args.stop_after or time_limit:
            trace.mark(step + 1, 'checkpoint_start')
            previous = last_path
            last_path = save_checkpoint(out, step+1, model, optimizer, config, rank, world)
            if args.rotate_optimizer and previous is not None and previous.parent == out:
                # Only this global rank's recovery shard; evaluation weights stay in place.
                (previous / f'optimizer_rank{rank}.pt').unlink(missing_ok=True)
            trace.mark(step + 1, 'checkpoint_complete')
        if time_limit:
            break
    pool.shutdown()
    if rank == 0:
        write(out/'TRAINING_COMPLETE.json', dict(completed_updates=step+1, stop_reason='requested' if requested else ('deadline' if time_limit else 'steps'), diagnostic_only=args.diagnostic,
              checkpoint=str(last_path), elapsed_seconds=elapsed_base+time.monotonic()-start))
    trace.mark(step+1, 'training_complete')
    trace.close()
    dist.barrier(); dist.destroy_process_group()

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data', required=True, type=Path); p.add_argument('--output-root', type=Path, required=True); p.add_argument('--name', required=True)
    p.add_argument('--microbatch', type=int, default=1); p.add_argument('--stop-after', type=int, default=5000)
    p.add_argument('--diagnostic', action='store_true'); p.add_argument('--resume', action='store_true')
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--global-batch', type=int, default=128)
    p.add_argument('--peak-lr', type=float, default=5e-5)
    p.add_argument('--save-every', type=int, default=250)
    p.add_argument('--trace-interval',type=int,default=1)
    p.add_argument('--no-vision-recompute',action='store_true')
    p.add_argument('--probe-masked-view', action='store_true')
    p.add_argument('--save-from', type=int, help='First periodic checkpoint update')
    p.add_argument('--rotate-optimizer', action='store_true')
    p.add_argument('--deadline-epoch', type=int, help='Absolute UTC Unix timestamp to save and stop')
    a=p.parse_args()
    if a.trace_interval < 1:
        p.error("trace interval must be positive")
    if a.save_from is not None and a.save_from < 1:
        p.error("save-from must be positive")
    if a.global_batch < 1 or a.save_every < 1 or not math.isfinite(a.peak_lr) or a.peak_lr < 5e-6:
        p.error('Invalid batch, save interval, or peak LR')
    if Path(a.name).name != a.name or a.name in ('.', '..'):
        p.error('name must be a directory name')
    if a.steps < 6 or not 1 <= a.stop_after <= a.steps or a.microbatch < 1:
        p.error('stop-after must be between 1 and steps, and microbatch must be positive')
    main(a)
