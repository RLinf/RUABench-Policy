"""Native offline toolbox episode setup, motion, measurement and scoring."""

import json
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.types import EEGoal, Pose
from ruabench.env.camera import CameraUtils
from ruabench.env.planner.arm_actions import pending_chunk_ids
from ruabench.env.planner.geometry import rotation_distance
from ruabench.runner.environment import EnvironmentSlot, RUABenchEnvironment
from ruabench.task.base import TaskStatus
from ruabench.task.shared.task_families.conveyor_toolbox.bridge import (
    MissingCapability,
    NativeToolboxBridge,
    ToolboxRuntimeAdapter,
    measured_world_snapshot,
)
from ruabench.task.shared.task_families.conveyor_toolbox.expert import (
    CalibratedToolboxTargets,
    ExecutionReceipt,
    ToolboxCalibration,
    ToolboxDraftExpert,
    WorldCommand,
    entity_pose,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native import interpolated_pose
from ruabench.task.shared.task_families.conveyor_toolbox.native_geometry import (
    CoordinatedCollisionCheck,
    refine_urdf_target,
)
from ruabench.task.shared.task_families.conveyor_toolbox.native_observations import (
    NativeToolboxObservations,
    configure_drop_support_contacts,
    select_tool_display,
)
from ruabench.task.shared.task_families.conveyor_toolbox.schema import holding_arms, lid_angle

# ========================================================================
# Native episode assembly, action execution and independent scoring
# ========================================================================


def opening_direction_evidence(state):
    """Direction from measured rigid poses, with current box translation removed."""
    box, lid = state["entities"]["toolbox"], state["entities"]["lid"]
    handle = (-0.26524, 0, 0.06435)
    closed = entity_pose(box).compose(Pose((0.153, 0, 0.114))).apply(handle)
    measured = entity_pose(lid).apply(handle)
    displacement = np.asarray(measured) - closed
    return {
        "hinge_positive_axis_world": np.asarray(box["rotation"])[:, 1].tolist(),
        "lid_angle_rad": lid_angle(box, lid),
        "closed_handle_world_m": list(closed),
        "measured_handle_world_m": list(measured),
        "opening_displacement_world_m": displacement.tolist(),
        "evidence": "measured box/lid rigid poses; no pose writes or assumed hinge angle",
    }


def tracking_commands(commands, view, *, phase, lid_arm, lead_s):
    """Feed forward measured translation, without changing arrival/score goals.

    Only public-to-the-expert geometry is consulted. The extraction endpoint is
    world fixed; adding conveyor velocity to it would move the hold target.
    This predicts actuator targets, never scene poses or contact measurements.
    """
    if not np.isfinite(lead_s) or not 0 <= lead_s <= 0.25:
        raise ValueError("tracking lead must be finite seconds in [0, .25]")
    if not lead_s or phase in {"park", "wait"}:
        return dict(commands)
    result = {}
    for name, command in commands.items():
        if name != lid_arm and phase in {
            "open_lid",
            "reveal",
            "extract",
            "retract_rotate",
            "hold",
            "clear_delivery",
            "transfer",
            "align_delivery",
            "place",
            "release",
            "retreat",
            "settle",
        }:
            result[name] = command
            continue
        source = "toolbox" if name == lid_arm or phase == "orient_tool" else "wrench"
        item = view["entities"][source]
        velocity = np.asarray(item["velocity"], dtype=float)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError("tracking requires a measured finite 3D velocity")
        # Conveyor translation is horizontal; do not amplify impact/settling
        # vertical velocity into a commanded grasp-height change.
        offset = lead_s * np.array([velocity[0], velocity[1], 0.0])
        result[name] = WorldCommand(
            Pose(
                tuple((np.asarray(command.pose.position_m) + offset).tolist()),
                command.pose.orientation_wxyz,
            ),
            command.gripper_width_m,
        )
    return result


class _RunBoundary(Exception):
    """The caller cancelled the run or the configured physics step limit was reached."""


class NativeToolboxEpisode:
    @classmethod
    def from_config(cls, config, output):
        if config.expert["profile"] in {"speed_025", "parallel_delivery"}:
            return cls(
                config,
                output,
                tracking_lead_s=0.20,
                clearance_height_m=1.12,
                preposition_at_window=True,
                cartesian_step_m=0.02,
                opening_increment_rad=0.04,
                tool_grasp_dwell_s=0.16,
            )
        return cls(config, output)

    def __init__(
        self,
        config,
        output,
        *,
        tracking_lead_s=0.0,
        clearance_height_m=1.22,
        preposition_at_window=False,
        cartesian_step_m=0.01,
        opening_increment_rad=0.03,
        tool_grasp_dwell_s=0.0,
    ):
        self.config, self.output = config, Path(output)
        if not np.isfinite(tracking_lead_s) or not 0 <= tracking_lead_s <= 0.25:
            raise ValueError("invalid tracking lead")
        if not np.isfinite(clearance_height_m) or clearance_height_m < 1.08:
            raise ValueError("invalid measured-layout clearance height")
        self.tracking_lead_s = tracking_lead_s
        self.clearance_height_m = clearance_height_m
        self.preposition_at_window = preposition_at_window
        if not np.isfinite(cartesian_step_m) or not 0 < cartesian_step_m <= 0.02:
            raise ValueError("invalid Cartesian feedback step")
        if not np.isfinite(opening_increment_rad) or not 0 < opening_increment_rad <= 0.06:
            raise ValueError("invalid hinge feedback increment")
        self.cartesian_step_m = cartesian_step_m
        self.opening_increment_rad = opening_increment_rad
        self.tool_grasp_dwell_s = tool_grasp_dwell_s
        self.world = self.session = self.camera = self.trace = None
        self.wrist_cameras = {}
        self.camera_trace = None
        self.settle_steps = 0
        self.reset_progress()

    def reset_progress(self):
        self.run_boundary = None
        self.workers, self.events, self.receipts = {}, [], []
        self.task_result = None
        self.command_id = 0
        self.expert = None
        self.last_phase = None
        self.last_checkpoint_second = -1
        self.last_checkpoint_phase = None
        self.started_wall_s = time.monotonic()
        self.wall_budget_s = 2400
        self.last_opening_evidence = None
        self.opened_away_measured = False
        self.max_opening_away_m = 0.0

    def check_operator_stop(self):
        if (self.output / "STOP").exists():
            raise RuntimeError("operator requested cooperative stop")
        # Leave time for normal evidence saving and child-worker shutdown before
        # the wrapper's final 2700 s process-level limit. This is compute time;
        # the task's 60 s simulation deadline and scoring remain unchanged.
        if time.monotonic() - self.started_wall_s > self.wall_budget_s:
            raise RuntimeError("cooperative wall-time budget reached; task success not established")

    def initialize(self):
        from ruabench.env.session import SimulationSession, configure_warp_cache

        configure_warp_cache()
        self.session = SimulationSession()
        self.session.launch(
            self.config.environment,
            create_world=False,
            physics_threads=2,
            work_dir=self.output / "kit",
        )
        owner = RUABenchEnvironment(self.session, self.config)
        task = owner._create_task(self.config.run.seed)
        return self.build(owner, task, self.output)

    def build(self, owner, task, slot_output):
        import math

        import torch
        from isaaclab.sensors.camera import Camera, CameraCfg
        from isaaclab.sim import PinholeCameraCfg
        from isaacsim.core.utils.stage import create_new_stage

        from ruabench.env.planner.executor import MotionExecutor
        from ruabench.env.world import IsaacWorld
        from ruabench.runner.recording.writers import EpisodeRecorder

        create_new_stage()
        self.owner, self.task = owner, task
        settings = OmegaConf.create(OmegaConf.to_container(self.config.environment, resolve=True))
        settings.output_dir = str(slot_output)
        self.world = world = owner.session.own(IsaacWorld(settings))
        scene = task.scene_spec()
        owner._verify_eval_scene(self.config, scene)
        world.build(scene, initialize=False)
        world.reset_appearance()
        select_tool_display(world.sim.stage, task.sampled["requested_tool"])
        drop_bindings = (
            configure_drop_support_contacts(world)
            if task.config.get("drop_monitor") is not None
            else None
        )
        self.slot = EnvironmentSlot(
            index=0,
            seed=self.config.run.seed,
            task=task,
            world=world,
            original=scene,
            output=slot_output,
            log=EpisodeRecorder(slot_output / "events.jsonl"),
            config=self.config,
        )
        owner.slots.append(self.slot)
        settings = self.config.environment.camera
        aperture = 2 * 24 * math.tan(math.radians(settings.vertical_fov_degrees) / 2)
        self.camera = Camera(
            CameraCfg(
                prim_path="/World/ToolboxTaskCamera",
                update_period=0,
                height=settings.height,
                width=settings.width,
                data_types=["rgb", "instance_id_segmentation_fast"],
                colorize_instance_id_segmentation=False,
                spawn=PinholeCameraCfg(
                    focal_length=24,
                    vertical_aperture=aperture,
                    horizontal_aperture=aperture * settings.width / settings.height,
                    clipping_range=(0.01, 100),
                ),
            )
        )
        if not settings.wrist.enabled:
            raise RuntimeError("both calibrated link6 wrist cameras must be enabled")
        self.wrist_offsets = {}
        for name, arm in world.robots.items():
            mount = CameraUtils.wrist_mount(settings, "wrist_" + name)
            if mount["parent_frame"] != "link6":
                raise RuntimeError("both calibrated link6 wrist cameras must be enabled")
            self.wrist_offsets[name] = Pose(
                tuple(mount["position_m"]), tuple(mount["orientation_wxyz"])
            )
            wrist_aperture = 2 * 12 * math.tan(math.radians(mount["vertical_fov_degrees"]) / 2)
            parent = arm.prim_path + "/" + mount["parent_frame"]
            if not world.sim.stage.GetPrimAtPath(parent).IsValid():
                raise RuntimeError("missing camera parent " + parent)
            # Same mounting strategy as CameraManager.update_wrist: a world
            # camera follows the actual physics link snapshot. USD parenting
            # alone leaves the camera at the authored rest pose under Fabric.
            self.wrist_cameras[name] = Camera(
                CameraCfg(
                    prim_path="/World/ToolboxWrist_" + name,
                    update_period=0,
                    update_latest_camera_pose=True,
                    height=settings.height,
                    width=settings.width,
                    data_types=["rgb", "instance_id_segmentation_fast"],
                    colorize_instance_id_segmentation=False,
                    spawn=PinholeCameraCfg(
                        focal_length=12,
                        vertical_aperture=wrist_aperture,
                        horizontal_aperture=wrist_aperture * settings.width / settings.height,
                        clipping_range=(0.005, 10),
                    ),
                )
            )
        world.sim.reset()
        world.initialize_robots(world.physics_dt)
        world.scene.initialize(world.physics_dt)
        world.reset()
        world.settle(100)
        self.settle_steps = 100
        self.camera.set_world_poses(
            torch.tensor([list(settings.position_m)]),
            torch.tensor([list(settings.orientation_wxyz)]),
            convention="opengl",
        )
        self.paths = {
            name: world.scene.objects[name].prim_path
            for name in ("toolbox", "lid", "wrench", "pliers")
        }
        self.observations = NativeToolboxObservations(
            world,
            self.camera,
            self.task,
            self.paths,
            wrist_cameras=self.wrist_cameras,
            wrist_offsets=self.wrist_offsets,
        )
        source = Path(world.get_robot("left").model["usd_path"]).parent
        metadata = json.loads((source / "metadata.json").read_text())
        self.grasp_offset = Pose(**metadata["grasp_frame_in_link6"])
        self.observations.grasp_offset = self.grasp_offset
        self.observations.drop_bindings = drop_bindings
        if drop_bindings is not None:
            force_shape = list(world.scene.objects["wrench"].contact.data.force_matrix_w.shape)
            if force_shape[-2] != len(drop_bindings["filter_paths"]):
                raise MissingCapability(
                    "drop sensor filter count does not match actual force matrix"
                )
            (self.output / "drop-contact-bindings.json").write_text(
                json.dumps(
                    {
                        **drop_bindings,
                        "actual_force_matrix_shape": force_shape,
                        "no_geometry_or_collision_changes": True,
                    },
                    indent=2,
                )
                + "\n"
            )
        motion = OmegaConf.to_container(self.config.environment.robot.motion, resolve=True)
        self.slot.world_state = world.get_state()
        self.slot.motion = MotionExecutor(world.robot, None, None, motion)

        def record_action(slot, **event):
            self.events.append(event)
            owner.event(slot, **event)

        owner.build_action_controllers(emit=record_action)
        self.bridge = NativeToolboxBridge(
            world,
            SimpleNamespace(chunk_step=self.submit_wire),
            setup_id="dual_arx5_toolbox",
            read_snapshot=lambda: measured_world_snapshot(world),
            tool_offsets={
                name: (metadata["grasp_frame"], self.grasp_offset) for name in world.robots
            },
            synchronized_submit=self.submit_synchronized,
        )
        self.adapter = ToolboxRuntimeAdapter(
            self.bridge, observations=self.observations, reset_scene=lambda task, context: None
        )
        return self.start_measurements()

    def start_measurements(self):
        from ruabench.runner.recording.writers import FrameRecorder

        world, settings = self.world, self.config.environment.camera
        self.observations.capture()
        self.task.reset(SimpleNamespace(toolbox_runtime_adapter=self.adapter), self.task.rng)
        if self.config.save_layout or self.config.layout is not None or self.config.run.record_hdf5:
            from ruabench.core.language import sample_episode_language

            sample_episode_language(self.task, self.slot.seed)
        self.trace = (self.output / "physics-state.jsonl").open("w")
        for view in ("external", *(arm + "_wrist" for arm in self.wrist_cameras)):
            self.slot.recorders[view] = FrameRecorder(
                self.output,
                camera_name=view.replace("_", "-"),
                fps=self.config.run.control_hz,
                size=(settings.width, settings.height),
                overlay_labels=False,
            )
        self.camera_trace = (self.output / "wrist-cameras.jsonl").open("w")
        if self.config.run.record_hdf5:
            from ruabench.runner.recording.hdf5_named_arms import NamedArmHDF5Recorder

            self.owner.dataset_recorder = self.owner.session.own(
                NamedArmHDF5Recorder(self.owner.output, self.config)
            )
        self.record_frame("initial")
        self.collision = CoordinatedCollisionCheck(world, self.grasp_offset)
        state = self.observations.read_task_state()
        direction = opening_direction_evidence(state)
        if not np.allclose(direction["hinge_positive_axis_world"], [1, 0, 0], atol=0.01):
            raise RuntimeError("task instance hinge axis is not the calibrated +world-X axis")
        bases = {n: list(spec.base_pose_world.position_m) for n, spec in self.bridge.specs.items()}
        if bases["left"][1] >= bases["right"][1]:
            raise RuntimeError("calibrated left/right base layout is not ordered along world Y")
        (self.output / "opening-layout.json").write_text(
            json.dumps(
                {
                    "initial_measured_direction": direction,
                    "configured_base_positions_world_m": bases,
                    "expected_open_handle_motion": "negative world Y, towards named left arm; named right arm enters from positive world Y",
                },
                indent=2,
            )
            + "\n"
        )
        self.collision.validate({}, {}, state)
        self.score_and_record()
        self.config.write(self.output / "resolved.yaml")
        if self.task.config.get("delivery") is not None:
            target = self.task.sampled["requested_tool"]
            (self.output / "presentation.json").write_text(
                json.dumps(
                    {
                        "target_id": target,
                        "instruction": self.task.instruction,
                        "target_hull_local_m": self.task.rules.geometry_points[target].tolist(),
                        "source": "episode task.sampled and asset geometry; presentation only",
                        "camera_prim": "/World/ToolboxTaskCamera",
                        "size": [settings.width, settings.height],
                        "normal_speed_fps": self.config.run.control_hz,
                    },
                    indent=2,
                )
                + "\n"
            )
        (self.output / "collision-geometry.json").write_text(
            json.dumps(self.collision.report(), indent=2) + "\n"
        )
        return state

    def record_frame(self, label=None):
        import cv2

        time_s = self.observations.visibility["time_s"]
        dataset = self.owner.dataset_recorder
        if dataset is not None:
            images = self.observations.last_rgbs
            primary = CameraUtils.primary_wrist_view(self.config.environment.camera)
            names = (
                primary,
                *(f"wrist_{arm}" for arm in self.wrist_cameras if f"wrist_{arm}" != primary),
            )
            dataset.capture(
                self.world,
                self.world.get_state(include_contact_history=False),
                time_s,
                images["head"],
                {name: images[name.removeprefix("wrist_") + "_wrist"] for name in names},
            )
        for view, recorder in self.slot.recorders.items():
            rgb = self.observations.last_rgbs["head" if view == "external" else view]
            if not recorder.submit(rgb, time_s, block=True):
                raise RuntimeError(f"{view} video: {recorder.error or 'frame rejected'}")
            if label:
                suffix = "" if view == "external" else "-" + view.replace("_", "-")
                cv2.imwrite(
                    str(self.output / (label + suffix + ".png")),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                )
        self.camera_trace.write(json.dumps(self.observations.wrist_evidence) + "\n")
        if label:
            self.camera_trace.flush()
            (self.output / (label + "-visibility.json")).write_text(
                json.dumps(self.observations.visibility, indent=2) + "\n"
            )

    def score_and_record(self):
        state = self.observations.read_task_state()
        self.task_result = self.task.evaluate(state)
        self.slot.world_state = state
        self.slot.state, self.slot.result = state, self.task_result
        direction = self.last_opening_evidence = opening_direction_evidence(state)
        away = -direction["opening_displacement_world_m"][1]
        self.max_opening_away_m = max(self.max_opening_away_m, away)
        if direction["lid_angle_rad"] >= self.task.config.open_angle_min_rad and away > 0.15:
            self.opened_away_measured = True
        if direction["lid_angle_rad"] >= 0.2 and away <= 0:
            raise RuntimeError("measured lid opening moved away from the robot bases")
        phase = self.expert.phase if self.expert else "initializing"
        row = {
            "sim_time_s": state["sim_time_s"],
            "phase": phase,
            "entities": {
                n: v for n, v in state["entities"].items() if n in self.paths or n == "delivery_pad"
            },
            "robots": state["robots"],
            "measurements": state["toolbox_measurements"],
            "score": asdict(self.task_result),
            "opening_direction": direction,
        }
        self.trace.write(json.dumps(row, default=lambda v: v.tolist()) + "\n")
        second = int(state["sim_time_s"])
        if second != self.last_checkpoint_second or phase != self.last_checkpoint_phase:
            self.trace.flush()
            (self.output / "checkpoint.json").write_text(
                json.dumps(row, indent=2, default=lambda v: v.tolist()) + "\n"
            )
            print(
                json.dumps(
                    {
                        "time": state["sim_time_s"],
                        "phase": phase,
                        "score": self.task_result.status.value,
                        "reason": self.task_result.reason,
                    }
                ),
                flush=True,
            )
            self.last_checkpoint_second = second
            self.last_checkpoint_phase = phase
        return state

    def advance_period(self):
        self.check_operator_stop()
        world = self.world
        replay = self.owner.replay
        period = round(world.physics_hz / self.config.run.control_hz)
        for _ in range(period):
            if self.task_result.status != TaskStatus.RUNNING:
                break
            if self.run_boundary is not None and self.run_boundary():
                raise _RunBoundary()
            state = world.get_state()
            if replay is None:
                self.slot.actions.update(state, control_boundary=world.steps % period == 0)
                if self.slot.actions.error:
                    raise RuntimeError(self.slot.actions.error)
            else:
                if replay.action_source_stopped_step == world.steps:
                    self.owner.stop_action_source(self.slot)
                replay.apply(world.steps, world)
            if self.owner.dataset_recorder is not None:
                self.owner.dataset_recorder.command(world, state["sim_time_s"])
            world.step_physics(world.physics_dt)
            self.score_and_record()
        # Resolve a trajectory ending exactly on this boundary without adding
        # an unintended idle control period between successive T=1 chunks.
        if replay is None and self.task_result.status == TaskStatus.RUNNING:
            self.slot.actions.update(world.get_state(), control_boundary=False)
            if self.slot.actions.error:
                raise RuntimeError(self.slot.actions.error)
        self.observations.capture()
        phase = self.expert.phase if self.expert else "observe"
        label = None
        if phase != self.last_phase:
            label = f"{world.steps:05d}-{phase}"
            self.last_phase = phase
        self.record_frame(label)

    def start_ik(self):
        import yaml

        from ruabench.env.planner.curobo import ProcessIK, planner_model_config

        motion = OmegaConf.to_container(self.config.environment.robot.motion, resolve=True)
        motion["ik_return_seeds"] = motion["ik_seeds"]
        # cuRobo supplies collision-aware coarse seeds; its default tolerance
        # can absorb a whole feedback increment. Refine FK precision locally
        # and then check the complete path with native collision meshes.
        for name, arm in self.world.robots.items():
            self.check_operator_stop()
            directory = self.output / ("ik_" + name)
            directory.mkdir()
            description = arm.description()
            source = Path(description["planner_model"])
            model = planner_model_config(source.resolve())
            kinematics = model["robot_cfg"]["kinematics"]
            # The one known coarse-sphere false positive is covered by native
            # mesh FCL checks for the entire interpolated joint path below.
            ignored = kinematics.setdefault("self_collision_ignore", {}).setdefault("link3", [])
            if "link6" not in ignored:
                ignored.append("link6")
            destination = directory / "robot-planner.yml"
            destination.write_text(yaml.safe_dump(model, sort_keys=False))
            worker = self.workers[name] = ProcessIK(
                motion, {**description, "planner_model": str(destination)}, directory
            )
            worker.start(current=arm.arm_positions())
            self.check_operator_stop()

    def prepare_motion(self, commands, view, robots):
        state = self.observations.read_task_state()
        self.command_id += 1
        motion_commands = tracking_commands(
            commands,
            view,
            phase=self.expert.phase,
            lid_arm=self.expert.lid_arm,
            lead_s=self.tracking_lead_s,
        )
        widths = {}
        goals = {}
        # Preserve the validated fine left-hand contact trajectory. Increasing
        # the free-motion/right-arm step must not also accelerate the held lid.
        held_phases = {
            "open_lid",
            "reveal",
            "orient_tool",
            "lift_tool",
            "transit_tool",
            "align_tool",
            "approach_tool",
            "descend_tool",
            "grasp_tool",
            "extract",
            "retract_rotate",
            "hold",
            "clear_delivery",
            "transfer",
            "align_delivery",
            "place",
            "release",
            "retreat",
            "settle",
        }
        lid_breakaway = (
            self.expert.phase == "open_lid"
            and lid_angle(state["entities"]["toolbox"], state["entities"]["lid"]) < 0.08
        )
        steps = {
            name: 0.055
            if (name == self.expert.lid_arm and lid_breakaway)
            else min(self.cartesian_step_m, 0.01)
            if (name == self.expert.lid_arm and self.expert.phase in held_phases)
            or (
                name == self.expert.tool_arm
                and self.expert.phase
                in {
                    "descend_tool",
                    "grasp_tool",
                    "extract",
                    "retract_rotate",
                    "hold",
                    "place",
                    "release",
                }
            )
            else self.cartesian_step_m
            for name in commands
        }
        for name, command in commands.items():
            current = robots.frame_pose(name, "ruabench_tcp", frame="world")
            self.events.append(
                {
                    "type": "tcp_tracking_target",
                    "arm_id": name,
                    "command_id": self.command_id,
                    "sim_time_s": state["sim_time_s"],
                    "phase": self.expert.phase,
                    "measured_world": asdict(current),
                    "requested_world": asdict(command.pose),
                    "predicted_control_world": asdict(motion_commands[name].pose),
                    "tracking_lead_s": self.tracking_lead_s,
                    "measured_grasp_axis_world": (
                        np.asarray(current.apply((0, 0, 1))) - current.position_m
                    ).tolist(),
                    "requested_grasp_axis_world": (
                        np.asarray(command.pose.apply((0, 0, 1))) - command.pose.position_m
                    ).tolist(),
                    "position_error_m": float(
                        np.linalg.norm(np.asarray(command.pose.position_m) - current.position_m)
                    ),
                    "orientation_error_rad": rotation_distance(
                        command.pose.orientation_wxyz, current.orientation_wxyz
                    ),
                    "gripper_width_m": command.gripper_width_m,
                }
            )
            intermediate = interpolated_pose(
                current,
                motion_commands[name].pose,
                position_step=steps[name],
                angle_step=0.24 if (name == self.expert.lid_arm and lid_breakaway) else 0.06,
                synchronized=self.expert.phase == "retract_rotate" and name == self.expert.tool_arm,
            )
            control_base = robots.control_target_from_grasp(name, intermediate)
            goals[name] = control_base
            world_control = robots.specs[name].base_pose_world.compose(control_base)
            self.workers[name].submit(
                self.command_id,
                EEGoal(name, world_control, robots.specs[name].tool_frame),
                robots.arm_positions(name),
            )
            actual = state["robots"][name]["finger_gap"]
            previous = getattr(self.world.robots[name], "gripper_target_m", actual)
            reference = (
                min(actual, previous) if command.gripper_width_m < actual else max(actual, previous)
            )
            widths[name] = float(
                np.clip(command.gripper_width_m, reference - 0.005, reference + 0.005)
            )
        solved = {}
        deadline = time.monotonic() + self.config.environment.robot.motion.goal_timeout_s
        while len(solved) < len(commands):
            for name in commands:
                if name in solved:
                    continue
                reply = self.workers[name].poll()
                if reply is None:
                    continue
                if reply.get("command_id") != self.command_id:
                    raise RuntimeError(f"{name} IK failed before group execution: {reply}")
                if reply.get("success"):
                    solved[name] = reply["positions_rad"]
                elif reply.get("error") == "IK target has no accepted solution":
                    # A coarse sphere-model rejection is not permission to
                    # execute. Try bounded local URDF IK below; the complete
                    # native-mesh path must still pass independently.
                    solved[name] = robots.arm_positions(name)
                    self.events.append(
                        {
                            "type": "curobo_seed_rejected",
                            "arm_id": name,
                            "command_id": self.command_id,
                            "error": reply["error"],
                            "alternative": "bounded local URDF IK plus native mesh path validation",
                        }
                    )
                else:
                    raise RuntimeError(f"{name} IK worker failure: {reply}")
            if time.monotonic() > deadline:
                raise TimeoutError("joint group IK preparation timeout")
            if len(solved) < len(commands):
                time.sleep(0.001)
        phase = self.expert.phase
        for name in solved:
            arm = self.world.robots[name]
            actual = np.asarray(arm.arm_positions())
            coarse = solved[name]
            other = dict(
                zip(
                    arm.model["finger_joint_names"],
                    arm.articulation.data.joint_pos[arm.env_index, list(arm.finger_ids)]
                    .cpu()
                    .tolist(),
                )
            )
            accepted = None
            last_error = None
            step_angle = 0.16 if (name == self.expert.lid_arm and lid_breakaway) else 0.06
            max_delta = 0.095 if (name == self.expert.lid_arm and lid_breakaway) else 0.09
            fractions = (
                (1, 0.85, 0.75, 0.65, 0.55, 0.5, 0.42, 0.35, 0.25, 0.125, 0.0625, 0.03125)
                if (name == self.expert.lid_arm and lid_breakaway)
                else (1, 0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125)
            )
            for fraction in fractions:
                intermediate = interpolated_pose(
                    robots.frame_pose(name, "ruabench_tcp", frame="world"),
                    motion_commands[name].pose,
                    position_step=steps[name] * fraction,
                    angle_step=step_angle * fraction,
                    synchronized=self.expert.phase == "retract_rotate"
                    and name == self.expert.tool_arm,
                )
                goal = robots.control_target_from_grasp(name, intermediate)
                candidates = []
                for seed in (actual, coarse):
                    try:
                        q, audit = refine_urdf_target(
                            self.collision.urdfs[name],
                            arm.joint_names,
                            arm.tool_frame,
                            seed,
                            goal,
                            robots.specs[name].joint_limits_rad,
                            other_joint_positions=other,
                        )
                        delta = float(np.max(np.abs(np.asarray(q) - actual)))
                        if delta <= max_delta:
                            candidates.append((delta, q, audit))
                            break  # A bounded local solution needs no second seed.
                    except RuntimeError as error:
                        last_error = str(error)
                if candidates:
                    _, q, audit = min(candidates, key=lambda item: item[0])
                    accepted = q
                    audit["step_fraction"] = fraction
                    break
            if accepted is None:
                raise RuntimeError(f"{name}: no bounded continuous local IK step: {last_error}")
            solved[name] = accepted
            self.events.append(
                {"type": "ik_refinement", "arm_id": name, "command_id": self.command_id, **audit}
            )
        allowed = []
        carried = {}
        for entity in ("lid", "wrench"):
            holders = holding_arms(
                state["toolbox_measurements"], entity, self.task.config.finger_force_min_n
            )
            if len(holders) == 1:
                carried[entity] = next(iter(holders))
        if phase not in {"park", "wait", "approach_lid"}:
            allowed.append((self.expert.lid_arm, "lid"))
        if phase in {
            "descend_tool",
            "grasp_tool",
            "extract",
            "retract_rotate",
            "hold",
            "clear_delivery",
            "transfer",
            "align_delivery",
            "place",
            "release",
        }:
            allowed.append((self.expert.tool_arm, "wrench"))
        collision_options = dict(allowed_fingers=allowed, carried=carried)
        if self.task.config.get("delivery") is not None:
            collision_options["allow_delivery_support"] = phase in {"place", "release"}
        self.collision.validate(solved, widths, state, **collision_options)
        self._pending_grip_efforts = self.apply_grip_efforts(phase)
        return {
            "arms": {
                name: {
                    "kind": "joint_abs",
                    "values": [[np.asarray(q, dtype=np.float32).tolist()]],
                    "gripper_width_m": [[[float(np.float32(widths[name]))]]],
                }
                for name, q in solved.items()
            },
            "synchronization": "shared_start",
        }

    def apply_grip_efforts(self, phase):
        if self.config.run.get("expert_position_only", False):
            return None
        tool_holding = phase in {
            "extract",
            "retract_rotate",
            "hold",
            "clear_delivery",
            "transfer",
            "align_delivery",
            "place",
        }
        closing_lid = phase not in {"park", "wait", "approach_lid", "descend_lid"}
        tool_effort = 1.5 if phase == "grasp_tool" or tool_holding else 0.0
        if tool_holding and self.config.expert["profile"] == "parallel_delivery":
            # Width interpolation restarts at the measured (object-blocked) gap
            # every control tick. Maintain squeeze across that zero-error instant.
            tool_effort = 12.0
        lid_effort = 1.5 if closing_lid else 0.0
        return {self.expert.lid_arm: lid_effort, self.expert.tool_arm: tool_effort}

    def submit_synchronized(self, prepared):
        wire = NativeToolboxBridge.native_payload(prepared)
        efforts = getattr(self, "_pending_grip_efforts", None)
        for name, arm in self.world.robots.items():
            effort = 0.0 if efforts is None else efforts.get(name, 0.0)
            arm.set_gripper_closing_effort(float(np.float32(effort)))
        return self.submit_wire(wire)

    def submit_wire(self, wire):
        received = self.world.steps * self.world.physics_dt
        self.slot.world_state = self.world.get_state()
        event_offset = len(self.events)
        keys, count = self.owner._submit_arm_chunks(wire)
        key = keys[0]
        while (
            key in pending_chunk_ids(self.slot.actions)
            and self.task_result.status == TaskStatus.RUNNING
        ):
            self.advance_period()

        applied = [
            e
            for e in self.events[event_offset:]
            if e.get("chunk_id") == key and e["type"] == "action_applied"
        ]
        first = [e for e in applied if e["index"] == 0]
        starts = {e["execution_start_sim_s"] for e in first}
        arms = set(wire["arms"])
        shared_start = len(starts) == 1 and {e["arm_id"] for e in first} == arms
        completed = self.task_result.status in {TaskStatus.RUNNING, TaskStatus.SUCCESS}
        reason = self.task_result.reason
        if completed and not shared_start:
            raise RuntimeError("native group did not share a verified start boundary")
        if self.task_result.status == TaskStatus.SUCCESS:
            # Scoring can end the episode during the last control interval.
            if {e["arm_id"] for e in applied if e["index"] == count - 1} != arms:
                completed = False
                reason = "task ended before all actions were applied"
        receipt = ExecutionReceipt(
            "completed" if completed else "failed",
            received,
            self.world.steps * self.world.physics_dt,
            next(iter(starts)) if shared_start else None,
            "" if completed else reason,
        )
        self.receipts.append(asdict(receipt))
        return receipt

    def run_expert(self):
        self.start_ik()
        self.make_expert()
        if self.config.expert["profile"] != "parallel_delivery":
            self.clear_belt()
            self.relax_wrists()
        # The parallel recipe initializes both arms in checked ready poses and
        # the closed box inside reach. Its first tick issues approach_lid;
        # no preparatory park or passive belt wait consumes task-clock time.
        self.expert.run(max_ticks=1600)

    def make_expert(self):
        position_only = self.config.run.get("expert_position_only", False)
        calibration = ToolboxCalibration(
            lid_closed_in_box=Pose((0.153, 0, 0.114)),
            lid_tcp=Pose((-0.26524, 0, 0.06435), (0.5, 0.5, 0.5, -0.5))
            .compose(Pose((0, 0, 0), (0, 0, 1, 0)))
            .compose(Pose((0, 0, 0), (0, 0, 0, 1))),
            tool_tcp=Pose((-0.012, 0, 0.015), (0, 1, 0, 0)),
            hinge_pivot_box_m=(0.153, 0, 0.114),
            hinge_axis_box=(0, 1, 0),
            lid_open_width_m=0.060,
            lid_grasp_width_m=0.0 if position_only else 0.006,
            tool_open_width_m=0.026,
            tool_grasp_width_m=0.0 if position_only else 0.003,
            approach_m=0.10,
            extraction_raise_m=0.14,
            open_angle_rad=1.43,
            opening_increment_rad=self.opening_increment_rad,
            tool_approach_m=0.04,
            tool_alignment_height_m=0.14,
            tool_alignment_orientation_world=(0.5, 0.5, 0.5, -0.5),
            extraction_rotation_world=(1, 0, 0, 0),
            tool_vertical=True,
            tool_vertical_half_turn=True,
            tool_orient_position_box_m=(-0.20, 0, 0.16),
            tool_entry_min_world_y_m=-0.07,
            extraction_shift_world_m=(0, 0.03, 0),
            prepare_tool_orientation_world=(
                (0, 0, 1, 0)
                if self.config.expert["profile"] == "parallel_delivery"
                else (0, 2**-0.5, 2**-0.5, 0)
            )
            if self.task.config.get("delivery") is not None
            else None,
            prepare_tool_position_world_m=(
                (0.08, 0.08, 0.985)
                if self.config.expert["profile"] == "parallel_delivery"
                else (0.10, 0.13, 1.02)
            )
            if self.task.config.get("delivery") is not None
            else None,
            active_reach_min_world_y_m=0.01
            if self.config.expert["profile"] == "parallel_delivery"
            else None,
            retrieval_clearance_box_m=(
                self.task.config.rim_height_m + self.task.config.extraction_clearance_m + 0.006
            )
            if self.config.expert["profile"] == "parallel_delivery"
            else None,
        )
        targets = CalibratedToolboxTargets(
            calibration,
            staged_delivery_retreat=self.config.expert["profile"] == "parallel_delivery",
        )
        if self.task.config.get("delivery") is not None:
            targets.configure_delivery(
                self.task.config.delivery, self.task.rules.geometry_points["wrench"]
            )
        self.expert = ToolboxDraftExpert(
            self.task,
            self.adapter,
            targets=targets,
            prepare_motion=self.prepare_motion,
            decode_receipt=lambda r: r,
            controlled_stop=self.cancel,
            advance_idle=self.advance_period,
            activation_y_m=self.task.config.reach_y_m[0],
            phase_timeout_s=12,
            position_tolerance_m=0.003,
            tool_alignment=True,
            tool_overhead=False,
            tool_grasp_dwell_s=self.tool_grasp_dwell_s,
        )
        (self.output / "task-calibration.json").write_text(
            json.dumps(asdict(calibration), indent=2) + "\n"
        )
        return self.expert

    def cancel(self, reason="task stop"):
        if hasattr(self, "slot"):
            self.slot.actions.cancel()

    def clear_belt(self):
        """Raise the left gripper; keep the calibrated right vertical ready pose.

        The personal initial ready posture clears the incoming closed lid.
        The right TCP is already above the closed rim and outside the incoming
        box. Its downward wrist cannot reach the left arm's 1.22 m TCP plane.
        Ordinary checked joint commands preserve its measured pose and width.
        """
        self.expert.phase = "park"
        commands = {}
        measured = self.observations.read_task_state()
        for name in self.world.robots:
            pose = self.bridge.frame_pose(name, "ruabench_tcp", frame="world")
            commands[name] = WorldCommand(
                Pose(
                    (
                        pose.position_m[0],
                        pose.position_m[1],
                        max(pose.position_m[2], self.clearance_height_m)
                        if name == self.expert.lid_arm
                        else pose.position_m[2],
                    ),
                    pose.orientation_wxyz,
                ),
                measured["robots"][name]["finger_gap"],
            )
        if self.preposition_at_window:
            # Move above the future closed handle while the box is upstream.
            # This is checked physical motion before activation, not a reset.
            # It uses visible lid/box geometry only; tools remain hidden.
            c = self.expert.targets.calibration
            handle = entity_pose(measured["entities"]["lid"]).compose(c.lid_tcp)
            box_y = measured["entities"]["toolbox"]["position"][1]
            intercept = Pose(
                (
                    handle.position_m[0],
                    handle.position_m[1] + self.task.config.reach_y_m[0] - box_y,
                    max(handle.position_m[2] + c.approach_m, self.clearance_height_m),
                ),
                handle.orientation_wxyz,
            )
            commands[self.expert.lid_arm] = WorldCommand(intercept, c.lid_open_width_m)
        for _ in range(160):
            if self.task_result.status != TaskStatus.RUNNING:
                raise RuntimeError("task terminated during belt clearance")
            if all(
                np.linalg.norm(
                    np.asarray(self.bridge.frame_pose(n, "ruabench_tcp", frame="world").position_m)
                    - np.asarray(command.pose.position_m)
                )
                < 0.006
                for n, command in commands.items()
            ):
                self.expert.reset()
                return
            chunk = self.prepare_motion(commands, {}, self.bridge)
            receipt = self.bridge.chunk_step(chunk)
            if receipt.status != "completed":
                raise RuntimeError("belt clearance execution failed")
        raise RuntimeError("belt clearance did not reach the measured target")

    def relax_wrists(self):
        """Move the X5A wrist joint away from the reference home's hard limit.

        This is an explicit task setup motion, not a reset or joint-state write.
        Native mesh checking covers both arms and the moving box at every step.
        """
        self.expert.phase = "park"
        goals = {}
        for name, arm in self.world.robots.items():
            q = np.asarray(arm.arm_positions())
            index = arm.joint_names.index("joint5")
            q[index] = np.clip(q[index], -1.30, 1.30)
            goals[name] = q
        for _ in range(100):
            actual = {
                name: np.asarray(arm.arm_positions()) for name, arm in self.world.robots.items()
            }
            if all(np.max(np.abs(goals[n] - q)) < 0.008 for n, q in actual.items()):
                self.expert.reset()
                return
            targets = {
                n: (q + np.clip(goals[n] - q, -0.04, 0.04)).tolist() for n, q in actual.items()
            }
            state = self.observations.read_task_state()
            self.collision.validate(targets, {}, state)
            receipt = self.bridge.chunk_step(
                {
                    "arms": {
                        n: {
                            "kind": "joint_abs",
                            "values": [[q]],
                            "gripper_width_m": [[[state["robots"][n]["finger_gap"]]]],
                        }
                        for n, q in targets.items()
                    },
                    "synchronization": "shared_start",
                }
            )
            if receipt.status != "completed":
                raise RuntimeError("wrist preparation execution failed")
        raise RuntimeError("wrist preparation did not reach measured target")

    def save_report(self, error=None, observation_only=False):
        report = {
            "validation": "NATIVE_OBSERVATIONS_ONLY"
            if observation_only
            else "NATIVE_DUAL_ARX5_TASK",
            "wall_elapsed_s": time.monotonic() - self.started_wall_s,
            "wall_budget_s": self.wall_budget_s,
            "seed": self.config.run.seed,
            "native_physics_executed": self.world is not None
            and (self.world.steps > 0 or self.settle_steps > 0),
            "settling_physics_steps": self.settle_steps,
            "task_physics_steps": self.world.steps if self.world else 0,
            "task_result": asdict(self.task_result) if self.task_result else None,
            "full_dual_arm_task_success": bool(
                not observation_only
                and self.task_result
                and self.task_result.status == TaskStatus.SUCCESS
                and self.opened_away_measured
            ),
            "opening_direction_passed": self.opened_away_measured,
            "max_measured_opening_towards_left_world_y_m": self.max_opening_away_m,
            "final_opening_direction": self.last_opening_evidence,
            "sim_time_s": self.world.steps * self.world.physics_dt if self.world else None,
            "error": error,
            "expert_stop_reason": self.expert.stop_reason if self.expert else None,
            "expert_events": self.expert.events if self.expert else [],
            "receipts": self.receipts,
            "collision": self.collision.report() if hasattr(self, "collision") else None,
        }
        (self.output / "result.json").write_text(
            json.dumps(report, indent=2, default=lambda v: v.tolist()) + "\n"
        )
        (self.output / "action-events.json").write_text(json.dumps(self.events, indent=2) + "\n")
        return report

    def close_videos(self):
        errors = []
        for view, recorder in getattr(getattr(self, "slot", None), "recorders", {}).items():
            try:
                recorder.close()
            except Exception as exc:
                errors.append(f"{view}: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))

    def close(self):
        with ExitStack() as resources:
            if self.session is not None:
                resources.callback(self.session.close)
                if hasattr(self, "slot"):
                    resources.callback(self.slot.log.close)
            for trace in (self.trace, self.camera_trace):
                if trace is not None:
                    resources.callback(trace.close)
            resources.callback(self.close_videos)
            for worker in self.workers.values():
                resources.callback(worker.close)
