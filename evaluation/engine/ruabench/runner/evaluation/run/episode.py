"""Build the native worker or controller command for one episode."""

import sys

from ruabench.runner.evaluation.policy_spec import PolicySpec, resolve_entry

from .layouts import detect_layout_embodiment


def build_worker_command(
    spec: PolicySpec,
    *,
    env_python=sys.executable,
    layout=None,
    task=None,
    trial=None,
    output=None,
    embodiment=None,
    tier=None,
    gpu=None,
    method=None,
    checkpoint=None,
    planner_python=None,
    planner_cache=None,
    save_replay=False,
    check_config=False,
    mode=None,
    seed=0,
    scene=None,
    extra=(),
):
    if spec.kind not in {"vla", "wam"}:
        raise ValueError("only VLA and WAM policies have native worker commands")
    if bool(layout) == bool(task):
        raise ValueError("select exactly one of --task and --layout")
    if embodiment is None and layout is not None:
        embodiment = detect_layout_embodiment(layout)
    factory = resolve_entry(spec, embodiment)
    if trial is not None:
        command = [
            str(env_python),
            "-u",
            "-m",
            "ruabench.runner",
            "--layout",
            str(layout),
            "--policy-factory",
            factory,
            "--difficulty",
            tier["difficulty"],
        ]
        if spec.control_hz is not None:
            command.extend(("--control-hz", str(spec.control_hz)))
        if gpu is not None:
            command.extend(("--gpu-id", str(gpu)))
        command.extend(
            (
                "--evaluation-method",
                method,
                "--evaluation-method-kind",
                spec.kind,
                "--evaluation-checkpoint",
                checkpoint,
                "--output",
                str(trial / "environment"),
            )
        )
        if planner_python is not None:
            command.extend(("--planner-python", str(planner_python.absolute())))
        if planner_cache is not None:
            command.extend(("--planner-cache", str(planner_cache.resolve())))
        if save_replay:
            command.append("--save-replay")
        if check_config:
            command.append("--check-config")
        return [*command, *extra]

    command = [
        str(env_python),
        "-m",
        "ruabench.runner",
        "--policy-factory",
        factory,
        "--evaluation-method-kind",
        spec.kind,
    ]
    if mode is not None:
        command.extend(("--mode", mode))
    command.extend(("--output", str(output)))
    command.extend(
        episode_arguments(layout=layout, task=task, seed=seed, scene=scene, save_replay=save_replay)
    )
    command.extend(extra)
    if layout is None:
        command.append("--camera")
    return command


def episode_arguments(*, layout, task, seed, scene, save_replay):
    if layout is not None:
        episode = ["--layout", str(layout.resolve())]
    else:
        episode = ["--task", task, "--seed", str(seed)]
        if scene is not None:
            episode.extend(("--scene", scene))
    if save_replay:
        episode.append("--save-replay")
    return episode


def build_controller_command(
    spec: PolicySpec, *, episode, output, mode, extra=(), controller_bin=None
):
    if spec.kind != "agent" or spec.controller_command is None:
        raise ValueError("only agent policies have external controller commands")
    return spec.controller_command(
        episode=episode,
        output=output,
        mode=mode,
        extra=extra,
        controller_bin=controller_bin,
    )
