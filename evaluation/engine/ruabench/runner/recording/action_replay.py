"""Replay exported named-arm HDF5 action rows through the public action API."""

import hashlib
import json
import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ruabench.runner.recording.hdf5 import NAMED_ARMS_SCHEMA

ACCEPTANCE_FILE = "replay-20hz.json"
CONTROL_HZ = 20
POSITION_EPISODE = "RUABENCH_POSITION_REPLAY_EPISODE"
POSITION_LAYOUT = "RUABENCH_POSITION_REPLAY_LAYOUT"
POSITION_CHUNK = "RUABENCH_POSITION_REPLAY_CHUNK"
POSITION_ALLOW_FAILED = "RUABENCH_POSITION_REPLAY_ALLOW_FAILED"


@dataclass(frozen=True)
class ActionReplay:
    actions: np.ndarray
    timestamps: np.ndarray
    next_timestamps: np.ndarray
    action_timestamps: np.ndarray
    gripper_efforts: np.ndarray
    arm_names: tuple[str, ...]
    columns: tuple[str, ...]
    task_id: str
    seed: int
    layout_id: str

    @classmethod
    def read(cls, episode, layout_id, *, position_only=False, allow_failed=False):
        import h5py

        with h5py.File(episode, "r") as file:
            attrs = file.attrs
            if attrs.get("schema") != NAMED_ARMS_SCHEMA or not (
                attrs.get("complete")
                and attrs.get("valid")
                and (
                    attrs.get("training_eligible")
                    or (allow_failed and attrs.get("controller") == "expert")
                )
            ):
                raise ValueError("Expected a complete, valid named-arm HDF5 expert episode")
            if not np.isclose(float(attrs["fps"]), CONTROL_HZ):
                raise ValueError("Replay requires 20 Hz observation and action rows")
            if attrs["physics_hz"] != 200 or attrs["joint_control_hz"] != 200:
                raise ValueError(
                    "Replay requires a recording with 200 Hz physics and joint control"
                )
            arms = tuple(json.loads(attrs["arm_names_json"]))
            views = {"agentview", *(f"wrist_{arm}" for arm in arms)}
            if not views <= set(file["observations/images"]):
                raise ValueError("Replay requires synchronized main and named wrist observations")
            config = json.loads(attrs["resolved_config_json"])
            if config["run"]["control_hz"] != CONTROL_HZ:
                raise ValueError(
                    "Replay requires an episode collected for a 20 Hz action interface"
                )
            result = json.loads(attrs["result_json"])
            if result.get("layout_id") != layout_id:
                raise ValueError("HDF5 episode and evaluation layout IDs differ")
            if position_only:
                for field in (
                    "action_gripper_closing_effort_n",
                    "control/gripper_closing_effort_n",
                    "control/arm_velocity_target_rad_s",
                ):
                    if field not in file or np.any(file[field][:] != 0):
                        raise ValueError(
                            f"Position-only replay requires a recorded zero stream for {field}"
                        )
                if "control/tools" in file:
                    raise ValueError("Position-only replay cannot reproduce tool commands")
                if "control/arm_effort_target_nm" in file and np.any(
                    file["control/arm_effort_target_nm"][:] != 0
                ):
                    raise ValueError("Position-only replay cannot reproduce arm torque targets")
            trace = cls(
                actions=np.asarray(file["action"][:], dtype=np.float32),
                timestamps=np.asarray(file["timestamp"][:], dtype=np.float64),
                next_timestamps=np.asarray(file["next_timestamp"][:], dtype=np.float64),
                action_timestamps=np.asarray(file["action_timestamp"][:], dtype=np.float64),
                gripper_efforts=np.asarray(
                    file["action_gripper_closing_effort_n"][:], dtype=np.float32
                ),
                arm_names=arms,
                columns=tuple(json.loads(attrs["joint_names_json"])),
                task_id=config["task"]["id"],
                seed=int(attrs["seed"]),
                layout_id=layout_id,
            )
        trace.validate()
        return trace

    def validate(self):
        count = len(self.timestamps)
        if (
            count < 1
            or self.actions.shape != (count, len(self.columns))
            or len(set(self.columns)) != len(self.columns)
            or self.timestamps.shape != (count,)
            or self.next_timestamps.shape != (count,)
            or self.action_timestamps.shape != (count,)
            or self.gripper_efforts.shape != (count, len(self.arm_names))
            or len(self.arm_names) < 2
            or len(set(self.arm_names)) != len(self.arm_names)
            or not all(
                np.isfinite(values).all()
                for values in (
                    self.actions,
                    self.timestamps,
                    self.next_timestamps,
                    self.action_timestamps,
                    self.gripper_efforts,
                )
            )
        ):
            raise ValueError("Invalid recorded action rows, names or timestamps")
        period = 1 / CONTROL_HZ
        if not np.allclose(self.timestamps, np.arange(count) * period, atol=1e-6, rtol=0):
            raise ValueError("Observation timestamps must follow the 20 Hz clock from time zero")
        if not np.allclose(self.next_timestamps[:-1], self.timestamps[1:], atol=1e-6, rtol=0):
            raise ValueError("Action windows must match successive observations")
        terminal_duration = float(self.next_timestamps[-1] - self.timestamps[-1])
        if not 0 < terminal_duration <= period + 1e-6:
            raise ValueError("Only the terminal action window may be shorter than 50 ms")
        if not np.allclose(self.action_timestamps, self.next_timestamps - 0.005, atol=1e-6, rtol=0):
            raise ValueError("Each label must be the last applied command at 200 Hz")

    def digest(self):
        digest = hashlib.sha256()
        for values in (
            self.actions,
            self.timestamps,
            self.next_timestamps,
            self.action_timestamps,
            self.gripper_efforts,
        ):
            digest.update(np.ascontiguousarray(values).tobytes())
        digest.update(
            json.dumps(
                (self.arm_names, self.columns, self.task_id, self.seed, self.layout_id)
            ).encode()
        )
        return digest.hexdigest()

    def payload(self, spec, start, stop):
        if spec["control_hz"] != CONTROL_HZ or set(spec.get("arms", {})) != set(self.arm_names):
            raise ValueError("Expected a named-arm 20 Hz joint-absolute action interface")
        indices = {name: index for index, name in enumerate(self.columns)}
        arms = {}
        consumed = set()
        for name, arm in spec["arms"].items():
            if arm["kind"] != "joint_abs":
                raise ValueError("Replay requires joint_abs on every arm")
            joints = [
                *arm["joint_names"],
                *arm.get("hand_joint_names", ()),
            ]
            if arm.get("supports_gripper_width", True):
                joints.append("finger_gap_m")
            columns = [f"{name}/{joint}" for joint in joints]
            if any(column not in indices for column in columns):
                raise ValueError(f"Recorded joint order is incompatible with arm {name}")
            consumed.update(columns)
            width = len(arm["joint_names"])
            values = self.actions[start:stop, [indices[column] for column in columns]]
            body = {"values": values[None, :, :width]}
            if arm.get("supports_gripper_width", True):
                body["gripper_width_m"] = np.maximum(0.0, values[None, :, width:])
            else:
                body["hand_positions_rad"] = values[None, :, width:]
            arms[name] = body
        if consumed != set(self.columns):
            raise ValueError(
                "Recorded action contains fields outside the selected action interface"
            )
        return {"arms": arms}


def build_position_policy(env_index):
    """Drive the ordinary offline VLA loop with previously recorded position rows."""
    from types import SimpleNamespace

    from ruabench.env.planner.action_chunks import VLAAdapter

    if env_index != 0:
        raise ValueError("Position replay requires one environment")
    trace = ActionReplay.read(
        os.environ[POSITION_EPISODE],
        os.environ[POSITION_LAYOUT],
        position_only=True,
        allow_failed=os.environ.get(POSITION_ALLOW_FAILED) == "1",
    )
    chunk = int(os.environ[POSITION_CHUNK])
    adapter = VLAAdapter(SimpleNamespace(predict=lambda observation: prediction))

    def reply(request):
        nonlocal prediction
        time_s = request["sim_time_s"]
        start = round(time_s * CONTROL_HZ)
        if (
            start < 0
            or request["control_hz"] != CONTROL_HZ
            or abs(time_s - start / CONTROL_HZ) > 1e-7
        ):
            raise ValueError("Position replay request is outside the 20 Hz clock")
        if start >= len(trace.actions):
            return {"finish": True}
        spec = {"control_hz": CONTROL_HZ, "arms": {}}
        for name, arm in request["robots"].items():
            hands = arm["state"].get("hand_joint_names", ())
            spec["arms"][name] = {
                "kind": "joint_abs",
                "joint_names": arm["joint_names"],
                "hand_joint_names": hands,
                "supports_gripper_width": not hands,
            }
        payload = trace.payload(spec, start, min(start + chunk, len(trace.actions)))
        prediction = {
            name: np.concatenate(
                (
                    row["values"][0],
                    row["hand_positions_rad" if "hand_positions_rad" in row else "gripper_width_m"][
                        0
                    ],
                ),
                axis=1,
            )
            for name, row in payload["arms"].items()
        }
        return adapter(request)

    prediction = {}
    return reply


def replay_episode(
    episode,
    layout,
    output,
    *,
    gpu_id=None,
    chunk_size=10,
    position_only=False,
    allow_failed=False,
):

    from ruabench.runner.config import resolve_episode
    from ruabench.runner.environment import RUABenchEnvironment

    if not 1 <= chunk_size <= 256:
        raise ValueError("chunk_size must be in [1, 256]")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Replay output must be an empty directory: {output}")
    args = dict(layout=layout, mode="offline", control_hz=CONTROL_HZ, output=output)
    if position_only:
        args["policy_factory"] = "ruabench.runner.recording.action_replay:build_position_policy"
    else:
        args["expert"] = False
    if gpu_id is not None:
        args["gpu_id"] = gpu_id
    config = resolve_episode(args)
    if config.environment.simulation.physics_hz != 200:
        raise ValueError("This collection profile requires 200 Hz physics during replay")
    trace = ActionReplay.read(
        episode,
        config.layout["layout_id"],
        position_only=position_only,
        allow_failed=allow_failed,
    )
    if np.any(trace.gripper_efforts):
        raise ValueError(
            "20 Hz replay does not accept recorded gripper effort. Use physics-step replay."
        )
    if trace.task_id != config.task_id or trace.seed != config.run.seed:
        raise ValueError("Recorded task or seed differs from the saved layout")
    if len(config.layout["physics"].get("extra_robots", {})) + 1 != len(trace.arm_names):
        raise ValueError("Replay requires a layout with the initial state of every recorded arm")

    submitted = executed = None
    if position_only:
        from dataclasses import replace
        from unittest.mock import patch

        from omegaconf import OmegaConf

        last_step = round(float(trace.next_timestamps[-1]) * 200)
        run = OmegaConf.merge(
            config.run,
            {
                "max_env_steps": min(config.run.max_env_steps, last_step),
                "max_sim_time_s": min(config.run.max_sim_time_s, last_step / 200),
            },
        )
        with patch.dict(
            os.environ,
            {
                POSITION_EPISODE: str(Path(episode).resolve()),
                POSITION_LAYOUT: trace.layout_id,
                POSITION_CHUNK: str(chunk_size),
                POSITION_ALLOW_FAILED: str(int(allow_failed)),
            },
        ):
            env = RUABenchEnvironment(replace(config, run=run), source_factory=config.policy.factory)
        with closing(env):
            report = env.run()
        terminal = report["outcome"] in {"success", "failure", "timeout"}
        elapsed = float(report["sim_time_s"])
    else:
        submitted = executed = 0
        with closing(RUABenchEnvironment(config, action_mode="joint_abs")) as env:
            _, info = env.reset()
            spec = env.action_spec
            terminal = bool(info["success"][0])
            for start in range(0, len(trace.actions), chunk_size):
                if terminal:
                    break
                stop = min(start + chunk_size, len(trace.actions))
                _, _, terminated, truncated, info = env.chunk_step(trace.payload(spec, start, stop))
                submitted = stop
                executed += int(info["chunk"]["executed_actions"][0])
                terminal = bool(terminated[0] or truncated[0])
        report = json.loads((output / "result.json").read_text())
        elapsed = float(info["timestamps"]["episode_sim_time_s"][0])
    valid = report["valid"] is True
    in_window = terminal and 0 < elapsed <= trace.next_timestamps[-1] + 1e-6
    return {
        "format": "ruabench.expert.replay-20hz.v1",
        "task": trace.task_id,
        "seed": trace.seed,
        "layout_id": trace.layout_id,
        "action_sha256": trace.digest(),
        "physics_hz": 200,
        "control_hz": CONTROL_HZ,
        "action_kind": "joint_abs",
        "action_path": "position_only_vla" if position_only else "sdk",
        "rows": len(trace.actions),
        "submitted_rows": submitted,
        "executed_rows": executed,
        "episode_sim_time_s": elapsed,
        "source_sim_time_s": float(trace.next_timestamps[-1]),
        "source_gripper_effort_nonzero": bool(np.any(trace.gripper_efforts)),
        "valid": valid,
        "outcome": report["outcome"] if terminal else "action_window_exhausted",
        "task_result": report.get("task_result"),
        "terminal_in_action_window": bool(in_window),
        "passed": bool(valid and report["outcome"] == "success" and in_window),
        "result": str((output / "result.json").resolve()),
    }


def write_acceptance(episode, receipt):
    target = Path(episode).with_name(ACCEPTANCE_FILE)
    staged = target.with_suffix(".json.partial")
    staged.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    staged.replace(target)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Episode directory or HDF5 file")
    parser.add_argument("--layout", type=Path, help="Defaults to eval_layout.json beside the HDF5")
    parser.add_argument("--output", type=Path, help="Defaults to replay-20hz beside the HDF5")
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument(
        "--position-only", action="store_true", help="validate through the VLA position interface"
    )
    parser.add_argument(
        "--allow-failed", action="store_true", help="diagnose valid failed expert recordings"
    )
    args = parser.parse_args(argv)
    episode = args.episode
    if episode.is_dir():
        episode = next(
            (
                path
                for name in ("trajectory.hdf5", "episode.hdf5")
                if (path := episode / name).is_file()
            ),
            episode / "trajectory.hdf5",
        )
    layout = args.layout or episode.with_name("eval_layout.json")
    output = args.output or episode.with_name("replay-20hz")
    receipt = replay_episode(
        episode,
        layout,
        output,
        gpu_id=args.gpu_id,
        chunk_size=args.chunk_size,
        position_only=args.position_only,
        allow_failed=args.allow_failed,
    )
    write_acceptance(episode, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0 if receipt["passed"] else 1
