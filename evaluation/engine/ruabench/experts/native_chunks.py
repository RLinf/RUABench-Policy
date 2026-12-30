"""Run a task-owned chunk expert against the ordinary native episode clock."""

import json
from pathlib import Path

from ruabench.task.base import TaskResult, TaskStatus


def run_expert_loop(task, backend, expert, *, timeout_s, emit, initial_state):
    state = initial_state
    task.reset_progress()
    while True:
        native_result = getattr(backend, "native_result", None)
        if native_result is not None and (result := native_result()) is not None:
            return result
        result = task.evaluate(state)
        if native_result is None and result.status != TaskStatus.RUNNING:
            return result
        if state["sim_time_s"] >= timeout_s:
            return TaskResult(
                TaskStatus.FAILURE, "timeout", result.metrics, score=min(result.score, 99)
            )
        command = expert.step(state)
        if expert.failure:
            return TaskResult(
                TaskStatus.FAILURE, expert.failure, result.metrics, score=min(result.score, 99)
            )
        emit({"sim_time_s": state["sim_time_s"], "phase": expert.phase, "command": command})
        if set_phase := getattr(backend, "set_expert_phase", None):
            set_phase(expert.phase)
        updated = backend.chunk_step(command)
        if updated["sim_time_s"] <= state["sim_time_s"]:
            if native_result is not None and (terminal := native_result()) is not None:
                return terminal
            raise RuntimeError("dual-arm chunk step must advance the common simulation clock")
        state = updated


def run_native_chunks(session, config, backend_type, make_expert):
    output = Path(config.run.output)
    backend = backend_type(config=config, output_dir=output, session=session)
    try:
        initial = backend.reset(seed=config.run.seed)
        task, expert = make_expert(backend)
        with (output / "expert_commands.jsonl").open("w") as commands:
            result = run_expert_loop(
                task,
                backend,
                expert,
                timeout_s=config.run.max_sim_time_s,
                emit=lambda row: commands.write(json.dumps(row) + "\n"),
                initial_state=initial,
            )
        if backend.slot.active:
            backend.slot.result = result
            backend.env.finish_slot(
                backend.slot, "timeout" if result.reason == "timeout" else "expert_failed"
            )
    except Exception as exc:
        if backend.env is not None:
            backend.env.invalidate_remaining(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        backend.close()
    return json.loads((output / "result.json").read_text())
