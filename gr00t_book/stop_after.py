"""Use the native GR00T schedule and finish after saving an earlier update."""
import argparse
import runpy
import sys
import json
import time
from pathlib import Path

from transformers import TrainerCallback
from transformers import trainer as hf_trainer


class StopAfterUpdates(TrainerCallback):
    def __init__(self, step, restore_step=None, full_state_every=None, save_from=None, extra_save=(), deadline=None):
        self.save_from = save_from
        self.extra_save = set(extra_save)
        self.deadline = deadline
        self.pending = None
        self.step = step
        self.restore_step = restore_step
        self.full_state_every = full_state_every

    def on_train_begin(self, args, state, control, **kwargs):
        if self.restore_step is not None and state.global_step != self.restore_step:
            raise ValueError(f'Expected to resume step {self.restore_step}, got {state.global_step}')
        if self.restore_step is not None and self.save_from is not None:
            # Transformers reloads the old save interval from trainer_state.json.
            # Use the explicitly configured interval for this continuation.
            state.save_steps = int(args.save_steps)
            if state.is_world_process_zero:
                print(f'Resumed update {state.global_step}: stop={self.step}, schedule={state.max_steps}, save_every={state.save_steps}, extra={sorted(self.extra_save)}', flush=True)
        if self.full_state_every is not None and (self.full_state_every < 1 or self.full_state_every % state.save_steps):
            raise ValueError('Full optimizer snapshots must coincide with model checkpoints')
        if not 0 < self.step <= state.max_steps or args.save_total_limit != 0:
            raise ValueError('Expected an in-schedule stop and disabled checkpoint rotation')

    def on_step_end(self, args, state, control, **kwargs):
        stop_now = state.global_step >= self.step
        if self.save_from is not None:
            control.should_save = (state.global_step >= self.save_from and state.global_step % state.save_steps == 0) or state.global_step in self.extra_save
            if state.global_step % 10 == 0:
                import torch
                import torch.distributed as dist
                stop = state.is_world_process_zero and ((Path(args.output_dir)/'SAVE_AND_STOP').exists() or
                                                       (self.deadline is not None and time.time() >= self.deadline))
                flag = torch.tensor(int(stop), device=args.device)
                dist.broadcast(flag, src=0)
                stop_now = stop_now or bool(flag.item())
        if self.full_state_every is not None:
            # HF always writes the policy; this flag only skips optimizer/scheduler/RNG.
            args.save_only_model = (state.global_step % self.full_state_every != 0 and not stop_now)
        if stop_now:
            control.should_save = True
            control.should_training_stop = True
        if self.save_from is not None and control.should_save:
            self.pending = state.global_step
        return control

    def _commit(self, args, state):
        if self.pending is None:
            return
        if state.is_world_process_zero:
            ck = Path(args.output_dir)/f'checkpoint-{self.pending}'
            names = ['trainer_state.json','config.json','processor_config.json','statistics.json','embodiment_id.json']
            index = ck/'model.safetensors.index.json'
            names += sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
            if any(not (ck/name).is_file() or not (ck/name).stat().st_size for name in names):
                raise RuntimeError(f'Incomplete evaluation checkpoint at {ck}')
            temp = ck/'EVAL_READY.tmp'
            temp.write_text(str(self.pending))
            temp.replace(ck/'EVAL_READY')
        import torch.distributed as dist
        dist.barrier()
        self.pending = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.save_from is not None and state.is_world_process_zero and logs and 'loss' in logs:
            with (Path(args.output_dir)/'updates.jsonl').open('a') as stream:
                print(json.dumps(dict(step=state.global_step, time=time.time(), loss=logs['loss'])), file=stream)

    def on_step_begin(self, args, state, control, **kwargs):
        self._commit(args, state)

    def on_train_end(self, args, state, control, **kwargs):
        self._commit(args, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--stop-after', type=int, required=True)
    parser.add_argument('--restore-step', type=int)
    parser.add_argument('--full-state-every', type=int)
    parser.add_argument('--save-from', type=int)
    parser.add_argument('--extra-save', action='append', type=int, default=[])
    parser.add_argument('--deadline-epoch', type=int)
    opts, native_args = parser.parse_known_args()
    sys.argv[1:] = native_args
    hf_trainer.DEFAULT_CALLBACKS = [*hf_trainer.DEFAULT_CALLBACKS, StopAfterUpdates(opts.stop_after, opts.restore_step, opts.full_state_every, opts.save_from, opts.extra_save, opts.deadline_epoch)]
    runpy.run_module('gr00t.experiment.launch_finetune', run_name='__main__')
