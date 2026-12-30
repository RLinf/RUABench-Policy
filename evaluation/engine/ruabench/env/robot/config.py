"""Public robot configuration and manager construction."""

from importlib import import_module

from ruabench.core.config import read_yaml as read_yaml
from ruabench.core.config import resolve_path as resolve_path
from ruabench.env.robot.profile import (
    MANAGERS as MANAGERS,
)
from ruabench.env.robot.profile import (
    MODEL_DIR as MODEL_DIR,
)
from ruabench.env.robot.profile import (
    MODEL_FILES as MODEL_FILES,
)
from ruabench.env.robot.profile import (
    arm_configs as arm_configs,
)
from ruabench.env.robot.profile import resolve_model_config
from ruabench.env.robot.profiles import get_robot_profile


def model_config(config):
    """Resolve model settings through the public configuration hooks."""
    return resolve_model_config(
        config,
        get_panda_profile=lambda: get_robot_profile("panda"),
        model_dir=MODEL_DIR,
        model_files=MODEL_FILES,
        managers=MANAGERS,
        load_yaml=read_yaml,
        resolve_model_path=resolve_path,
    )


def create_robot(config):
    from ruabench.env.robot.manager import RobotManager

    model = model_config(config)
    manager = RobotManager
    if "manager" in model:
        module, name = MANAGERS[model["manager"]]
        manager = getattr(import_module(module), name)
    return manager(config, model=model)
