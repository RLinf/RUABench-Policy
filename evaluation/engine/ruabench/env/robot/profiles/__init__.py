"""Robot profile registry; physics scheduling remains owned by IsaacWorld."""

from ruabench.env.robot.profile import RobotProfile as RobotProfile
from ruabench.env.robot.profile import resolve_model_config
from ruabench.env.robot.profiles import arx5_sharpa, fr3_sharpa, panda


def get_robot_profile(name="panda", *, model=None):
    if name == "panda":
        return panda.PROFILE
    if name == "fr3_sharpa":
        return fr3_sharpa.PROFILE
    if name == "arx5_sharpa":
        if model is None:
            model = model_config({"robot_name": "arx5_sharpa_right"})
        return arx5_sharpa.arx5_sharpa_profile(model)
    raise ValueError(f"unsupported robot profile: {name}")


def model_config(config):
    return resolve_model_config(config, get_panda_profile=lambda: get_robot_profile("panda"))
