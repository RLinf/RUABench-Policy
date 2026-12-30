"""Task-owned mixed-goods backend with actual dual-wrist RGB-D observations."""

import json
import time
from copy import deepcopy
from math import radians, tan

import numpy as np

from .moving_parcel_flip_backend import (
    MovingARX5LabelUpBackend,
    MovingLabelUpEnvironment,
)

ParcelSortEnvironment = MovingLabelUpEnvironment


class ParcelSortBackend(MovingARX5LabelUpBackend):
    def reset(self, **kwargs):
        state = super().reset(**kwargs)
        if self.env.renderer is None:
            return {**state, "native_item_progress": deepcopy(self.slot.task.progress)}
        observation = self.model_observation()
        arrays = {}
        for name, image in observation["images"].items():
            arrays[name + "_rgb"] = image["rgb"]
            if "depth" in image:
                arrays[name + "_depth_m"] = image["depth"]
        for arm, values in observation["proprio"].items():
            for key, value in values.items():
                arrays[arm + "_" + key] = value
        np.savez_compressed(self.slot.output / "model_observation.npz", **arrays)
        (self.slot.output / "model_observation.json").write_text(
            json.dumps(
                {
                    "instruction": observation["instruction"],
                    "cameras": observation["cameras"],
                    "timestamps": observation["timestamps"],
                    "image_shapes": {
                        name: {key: list(value.shape) for key, value in image.items()}
                        for name, image in observation["images"].items()
                    },
                },
                indent=2,
            )
            + "\n"
        )
        return {**state, "native_item_progress": deepcopy(self.slot.task.progress)}

    def _wait_for_ik(self):
        # Keep 20 Hz control actions aligned with the recorded HDF5 control clock
        # instead of advancing physics mid-tick while waiting on subprocess IK.
        time.sleep(0.001)

    def _joint_chunk(self, chunk):
        result = super()._joint_chunk(chunk)
        for arm in result["arms"].values():
            arm["values"] = [[np.asarray(arm["values"][0][0], dtype=np.float32).tolist()]]
            arm["gripper_width_m"] = [[[float(np.float32(arm["gripper_width_m"][0][0][0]))]]]
        return result

    def chunk_step(self, chunk):
        state = super().chunk_step(chunk)
        return {**state, "native_item_progress": deepcopy(self.slot.task.progress)}

    def model_observation(self):
        from ruabench.env.camera import CameraUtils

        observation = self.env.observe()
        cfg = self.config.environment.camera
        cameras = {}
        for name, metadata in self.env.renderer.last["cameras"].items():
            fov = (
                cfg.vertical_fov_degrees
                if name == "external"
                else CameraUtils.wrist_mount(cfg, name)["vertical_fov_degrees"]
            )
            focal = cfg.height / (2 * tan(radians(fov) / 2))
            cameras[name] = {
                "intrinsics": [
                    [focal, 0, cfg.width / 2],
                    [0, focal, cfg.height / 2],
                    [0, 0, 1],
                ],
                "world_pose_wxyz": metadata["poses"][0],
                "pose_convention": "opengl_minus_z_forward",
                "depth_units": "m",
                "frame_id": self.env.renderer.last["frame_id"],
            }
        times = self.env._info()["timestamps"]
        return {
            **observation,
            "cameras": cameras,
            "timestamps": {
                key: value.tolist() if value is not None else None for key, value in times.items()
            },
        }

    def _record_state(self):
        state = self.slot.state
        self.states.write(
            json.dumps(
                {
                    "sim_time_s": state["sim_time_s"],
                    "robots": state["robots"],
                    "items": {
                        name: state["entities"][name] for name in self.slot.task.item_settings
                    },
                    "belt": state["entities"][self.slot.task.config.conveyor_id],
                    "infeed_stops": {
                        stop: state["entities"][stop]["displacement_m"]
                        for stop, _ in self.slot.task.infeed_stops.values()
                    },
                    "arm_contacts": state["arm_contacts"],
                    "task": self.slot.task.state_fields(),
                }
            )
            + "\n"
        )


def make_backend(*, config, output_dir):
    return ParcelSortBackend(config=config, output_dir=output_dir)
