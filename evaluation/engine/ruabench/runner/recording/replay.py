"""Validate, execute, and optionally export a saved offline or realtime episode."""

import argparse
import importlib.util
import json
import math
from pathlib import Path

from ruabench.runner.recording.control_trace import (
    DEFAULT_MAX_ARM_QPOS_ERROR_RAD,
    DEFAULT_MAX_ENTITY_ORI_ERROR_DEG,
    DEFAULT_MAX_ENTITY_POS_ERROR_M,
    DEFAULT_MAX_FINGER_GAP_ERROR_M,
    DEFAULT_MAX_HAND_QPOS_ERROR_RAD,
)
from ruabench.runner.recording.control_trace import (
    REPLAY_TRACE_FILENAME as REPLAY_TRACE_FILENAME,
)
from ruabench.runner.recording.control_trace import (
    REPLAY_TRACE_SCHEMA as REPLAY_TRACE_SCHEMA,
)
from ruabench.runner.recording.control_trace import (
    REPLAY_TRACE_SCHEMA_V1 as REPLAY_TRACE_SCHEMA_V1,
)
from ruabench.runner.recording.control_trace import (
    extract_entity_poses as extract_entity_poses,
)
from ruabench.runner.recording.control_trace import (
    extract_qpos as extract_qpos,
)
from ruabench.runner.recording.control_trace import (
    parse_arm_specs as parse_arm_specs,
)
from ruabench.runner.recording.control_trace import (
    world_robots as world_robots,
)
from ruabench.runner.recording.eval_layout import FILENAME
from ruabench.runner.recording.trace_io import (
    ReplayTrace as ReplayTrace,
)
from ruabench.runner.recording.trace_io import (
    numeric as numeric,
)
from ruabench.runner.recording.trace_io import (
    read_reference as read_reference,
)
from ruabench.runner.recording.trace_io import (
    read_tools as read_tools,
)
from ruabench.runner.recording.trace_io import (
    read_trace as read_trace,
)
from ruabench.runner.recording.trace_io import (
    resolve_eval_decimation as resolve_eval_decimation,
)
from ruabench.runner.recording.trace_io import (
    resolve_trace_path as resolve_trace_path,
)
from ruabench.runner.recording.trace_io import (
    result_fields as result_fields,
)

_numeric = numeric
_read_reference = read_reference
_read_tools = read_tools
_resolve_eval_decimation = resolve_eval_decimation
_resolve_trace_path = resolve_trace_path
_result_fields = result_fields
_read_trace = read_trace


def main(argv=None):
    from ruabench.env.session import SimulationSession, configure_warp_cache
    from ruabench.runner.config import resolve_episode
    from ruabench.runner.environment import RUABenchEnvironment

    parser = argparse.ArgumentParser(
        description=__doc__,
        prog="ruabench replay",
        epilog="Exit codes: 0 match, 1 runtime failure, 2 invalid arguments or inputs, 3 mismatch.",
    )
    parser.add_argument(
        "episode",
        type=Path,
        help="directory containing eval_layout.json and episode.hdf5 or replay_trace.hdf5",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="empty directory for replay results"
    )
    parser.add_argument("--gpu-id", type=int, help="rendering GPU")
    parser.add_argument(
        "--export-hdf5",
        action="store_true",
        help="export a verified RGB episode.hdf5 only when replay matches",
    )
    parser.add_argument(
        "--max-qpos-error-rad",
        type=float,
        default=DEFAULT_MAX_ARM_QPOS_ERROR_RAD,
        help="maximum allowed arm joint error against reference checkpoints (radians)",
    )
    parser.add_argument(
        "--max-hand-qpos-error-rad",
        type=float,
        default=DEFAULT_MAX_HAND_QPOS_ERROR_RAD,
        help="maximum allowed dexterous hand joint error against reference checkpoints (radians)",
    )
    parser.add_argument(
        "--max-finger-gap-error-m",
        type=float,
        default=DEFAULT_MAX_FINGER_GAP_ERROR_M,
        help="maximum allowed gripper width error against reference checkpoints (meters)",
    )
    parser.add_argument(
        "--max-entity-pos-error-m",
        type=float,
        default=DEFAULT_MAX_ENTITY_POS_ERROR_M,
        help="maximum allowed entity position error against reference checkpoints (meters)",
    )
    parser.add_argument(
        "--max-entity-ori-error-deg",
        type=float,
        default=DEFAULT_MAX_ENTITY_ORI_ERROR_DEG,
        help="maximum allowed entity orientation error against reference checkpoints (degrees)",
    )
    args = parser.parse_args(argv)
    try:
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise ValueError(f"output directory must be empty: {args.output}")
        layout_path = args.episode / FILENAME
        options = dict(
            layout=layout_path,
            expert=False,
            mode="offline",
            output=args.output,
        )
        if args.export_hdf5:
            options["hdf5"] = True
        if args.gpu_id is not None:
            options["gpu_id"] = args.gpu_id
        config = resolve_episode(options)
        if args.export_hdf5:
            if not config.environment.camera.enabled or not config.environment.camera.wrist.enabled:
                raise ValueError("--export-hdf5 requires both camera views enabled in the layout")
            from ruabench.env.robot.profiles import get_robot_profile

            has_named_arm_hdf5 = (
                importlib.util.find_spec("ruabench.runner.recording.hdf5_named_arms") is not None
            )
            multi_arm = bool(config.environment.robot.get("robots"))
            profile = get_robot_profile(config.environment.robot.get("profile", "panda"))
            if (multi_arm or not profile.supports_gripper_width) and not has_named_arm_hdf5:
                raise ValueError(
                    "--export-hdf5 for dexterous or multi-arm robots requires NamedArmHDF5Recorder"
                )
        for label, value in (
            ("--max-qpos-error-rad", args.max_qpos_error_rad),
            ("--max-hand-qpos-error-rad", args.max_hand_qpos_error_rad),
            ("--max-finger-gap-error-m", args.max_finger_gap_error_m),
            ("--max-entity-pos-error-m", args.max_entity_pos_error_m),
            ("--max-entity-ori-error-deg", args.max_entity_ori_error_deg),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{label} must be finite and nonnegative")
        source_layout_bytes = layout_path.read_bytes() if args.export_hdf5 else None
        trace = _read_trace(args.episode, config)
        trace.export_hdf5 = bool(args.export_hdf5)
        trace.source_layout_bytes = source_layout_bytes
        trace.max_arm_qpos_error_rad = float(args.max_qpos_error_rad)
        trace.max_hand_qpos_error_rad = float(args.max_hand_qpos_error_rad)
        trace.max_finger_gap_error_m = float(args.max_finger_gap_error_m)
        trace.max_entity_pos_error_m = float(args.max_entity_pos_error_m)
        trace.max_entity_ori_error_deg = float(args.max_entity_ori_error_deg)
    except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    configure_warp_cache()
    session = SimulationSession()
    session.exit_code = 1
    try:
        environment = RUABenchEnvironment(session, config, replay=trace)
        session.environment_run = environment
        report = environment.run()
        print(json.dumps(report, indent=2))
        if report["valid"]:
            session.exit_code = 0 if report["replay"]["matches"] else 3
        return session.exit_code
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
