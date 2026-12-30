"""Compatibility entry point for native RUABench tools mode."""

from robots.ruabench.robot_spec import metadata_uses_bimanual
from robots.ruabench.tools.toolkit_base import BaseRUABenchToolkit


class RUABenchToolkit(BaseRUABenchToolkit):
    """Construct the native toolkit described by the environment metadata."""

    def __new__(cls, *, env, dashboard_events, memory, output_dir):
        if metadata_uses_bimanual(env.metadata):
            from robots.ruabench.tools.toolkit_bimanual import BimanualToolkit as toolkit_class
        else:
            from robots.ruabench.tools.toolkit_single import SingleArmToolkit as toolkit_class

        return toolkit_class(
            env=env, dashboard_events=dashboard_events, memory=memory, output_dir=output_dir
        )
