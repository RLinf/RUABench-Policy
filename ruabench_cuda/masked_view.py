"""Avoid encoding an absent left wrist while keeping the upstream weights and policy."""
from dataclasses import replace
import time

import numpy as np
import torch
import torch.distributed as dist


def camera_aware_class(base):
    class CameraAwarePi0(base):
        skip_masked_wrist = False

        def embed_prefix(self, obs):
            camera = 'left_wrist_0_rgb'
            if self.skip_masked_wrist and camera in obs.images and not obs.image_masks[camera].any():
                obs = replace(obs, images={k: v for k, v in obs.images.items() if k != camera},
                              image_masks={k: v for k, v in obs.image_masks.items() if k != camera})
            return super().embed_prefix(obs)
    return CameraAwarePi0


def probe(model, wrapped, obs, actions, mask, device):
    # No optimizer update. Restore CPU + local GPU RNG after every pass.
    # Each rank sees its own fixed real batch, noise, and time in both modes.
    elapsed = {False: [], True: []}
    reference = None
    differences = []
    for i, compact in enumerate((False, True, False, True, True, False)):
        model.skip_masked_wrist = compact
        wrapped.zero_grad(set_to_none=True)
        output = []
        hook = None
        if i < 2:
            hook = model.action_out_proj.register_forward_hook(
                lambda module, inputs, result: output.append(result.detach().float()[mask.bool()]))
        dist.barrier()
        torch.cuda.synchronize(device)
        start = time.monotonic()
        with torch.random.fork_rng(devices=[device]), torch.autocast('cuda', dtype=torch.bfloat16):
            loss = wrapped(obs, actions, mask)
            loss.backward()
        torch.cuda.synchronize(device)
        took = torch.tensor(time.monotonic()-start, device=device)
        dist.all_reduce(took, op=dist.ReduceOp.MAX)
        if i >= 2:
            elapsed[compact].append(took.item())
        if hook is not None:
            hook.remove()
            values = (output[0], loss.detach().float(), model.action_out_proj.weight.grad.detach().float())
            if i == 0:
                reference = [v.clone() for v in values]
            else:
                for before, after in zip(reference, values):
                    error = (after-before).norm()/before.norm().clamp_min(1e-8)
                    dist.all_reduce(error, op=dist.ReduceOp.MAX)
                    differences.append(error.item())
    wrapped.zero_grad(set_to_none=True)
    original, compact = (float(np.mean(elapsed[k])) for k in (False, True))
    passed = all(v < limit for v,limit in zip(differences, (0.015,0.01,0.03)))
    model.skip_masked_wrist = passed and compact < original
    return dict(enabled=model.skip_masked_wrist, full_seconds=elapsed[False], compact_seconds=elapsed[True],
                max_relative_velocity_l2=differences[0], max_relative_loss=differences[1],
                max_relative_output_proj_grad_l2=differences[2], numerical_check_passed=passed)
