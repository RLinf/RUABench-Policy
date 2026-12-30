"""Runner package: episode config, environment execution, CLI, recording, and evaluation."""

from __future__ import annotations

import sys
from types import ModuleType

from ruabench.core.config import config_default_path as config_default_path
from ruabench.core.config import device_placements as device_placements
from ruabench.env.session import register_environment_factory

_SUBMODULES = frozenset(
    {
        "arguments",
        "cli",
        "config",
        "environment",
        "evaluation",
        "interactive",
        "parallel",
        "policy_client",
        "recording",
        "rollout",
    }
)
_CLI_ATTR_MAP = {
    "main": "run_main",
    "SimulationSession": "SimulationSession",
    "configure_warp_cache": "configure_warp_cache",
}
_SESSION_SYNC_NAMES = frozenset({"SimulationSession", "configure_warp_cache"})
_LOCAL_NAMES = frozenset({"config_default_path", "device_placements"})
_LAZY_ENV_NAMES = frozenset({"RUABenchEnvironment"})
_SKIP_NAMES = frozenset(
    {
        "_SUBMODULES",
        "_CLI_ATTR_MAP",
        "_SESSION_SYNC_NAMES",
        "_LOCAL_NAMES",
        "_LAZY_ENV_NAMES",
        "_SKIP_NAMES",
        "_CONFIG_NAMES_CACHE",
        "_cli_module",
        "_runtime_config_module",
        "_env_session_module",
        "_environment_module",
        "_create_default_environment",
        "_config_names",
        "_target_for",
        "_RunnerModule",
        "register_environment_factory",
    }
)
_CONFIG_NAMES_CACHE: frozenset[str] | None = None


def _cli_module():
    from ruabench.runner import cli

    return cli


def _runtime_config_module():
    from ruabench.runner import config as runtime_config

    return runtime_config


def _env_session_module():
    from ruabench.env import session as env_session

    return env_session


def _environment_module():
    from ruabench.runner import environment

    return environment


def _create_default_environment(**options):
    # Keep runner imports lightweight until the constructor is actually needed.
    from ruabench.runner.environment import RUABenchEnvironment

    return RUABenchEnvironment(**options)


register_environment_factory(_create_default_environment)


def _config_names() -> frozenset[str]:
    global _CONFIG_NAMES_CACHE
    if _CONFIG_NAMES_CACHE is None:
        runtime_config = _runtime_config_module()
        _CONFIG_NAMES_CACHE = frozenset(
            name
            for name in vars(runtime_config)
            if not name.startswith("__")
            and name not in _SKIP_NAMES
            and name not in _CLI_ATTR_MAP
            and name not in _SUBMODULES
            and name not in _LOCAL_NAMES
            and name not in _LAZY_ENV_NAMES
        )
    return _CONFIG_NAMES_CACHE


def _target_for(name: str):
    if name in _CLI_ATTR_MAP:
        return _cli_module(), _CLI_ATTR_MAP[name]
    if name in _LAZY_ENV_NAMES:
        return _environment_module(), name
    runtime_config = _runtime_config_module()
    if name in _config_names() or hasattr(runtime_config, name):
        return runtime_config, name
    return None, name


class _RunnerModule(ModuleType):
    """Keep legacy patches visible to the CLI, configuration, and replay callers."""

    def __getattribute__(self, name: str):
        if name == "__all__":
            runtime_config = _runtime_config_module()
            return sorted(
                {
                    *(n for n in vars(runtime_config) if not n.startswith("_")),
                    *_CLI_ATTR_MAP,
                    *_LOCAL_NAMES,
                    *_LAZY_ENV_NAMES,
                    *_SUBMODULES,
                }
            )
        if (
            name.startswith("__")
            or name in _SUBMODULES
            or name in _SKIP_NAMES
            or name in _LOCAL_NAMES
        ):
            return super().__getattribute__(name)
        if name in _CLI_ATTR_MAP:
            cli = _cli_module()
            target_name = _CLI_ATTR_MAP[name]
            if target_name in vars(cli):
                return getattr(cli, target_name)
        elif name in _LAZY_ENV_NAMES:
            env_mod = _environment_module()
            if name in vars(env_mod):
                return getattr(env_mod, name)
        else:
            runtime_config = _runtime_config_module()
            _config_names()
            if name in vars(runtime_config):
                return getattr(runtime_config, name)
        return super().__getattribute__(name)

    def __getattr__(self, name: str):
        if name in _SUBMODULES:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        if name in _CLI_ATTR_MAP:
            target, target_name = _cli_module(), _CLI_ATTR_MAP[name]
        elif name in _LAZY_ENV_NAMES:
            target, target_name = _environment_module(), name
        else:
            target, target_name = _runtime_config_module(), name
        try:
            return getattr(target, target_name)
        except AttributeError:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}") from None

    def __setattr__(self, name: str, value):
        if not name.startswith("__") and name not in _SUBMODULES and name not in _LOCAL_NAMES:
            target, target_name = _target_for(name)
            if target is not None:
                setattr(target, target_name, value)
            if name in _SESSION_SYNC_NAMES:
                setattr(_env_session_module(), name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str):
        deleted = False
        if not name.startswith("__") and name not in _SUBMODULES and name not in _LOCAL_NAMES:
            if name in _CLI_ATTR_MAP:
                cli = _cli_module()
                target_name = _CLI_ATTR_MAP[name]
                if hasattr(cli, target_name):
                    delattr(cli, target_name)
                    deleted = True
                if name in _SESSION_SYNC_NAMES:
                    env_session = _env_session_module()
                    if hasattr(env_session, name):
                        delattr(env_session, name)
                        deleted = True
            elif name in _LAZY_ENV_NAMES:
                env_mod = _environment_module()
                if hasattr(env_mod, name):
                    delattr(env_mod, name)
                    deleted = True
            else:
                runtime_config = _runtime_config_module()
                _config_names()
                if hasattr(runtime_config, name):
                    delattr(runtime_config, name)
                    deleted = True
        if name in self.__dict__:
            super().__delattr__(name)
            deleted = True
        if not deleted:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __dir__(self):
        return sorted(
            set(super().__dir__())
            | set(vars(_runtime_config_module()))
            | set(_CLI_ATTR_MAP)
            | _LAZY_ENV_NAMES
            | _SUBMODULES
        )


sys.modules[__name__].__class__ = _RunnerModule
