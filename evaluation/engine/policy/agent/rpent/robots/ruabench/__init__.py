"""Lazy registration keeps simulator service startup free of planner dependencies."""


def get_robot_spec():
    from robots.ruabench.robot_spec import get_robot_spec as factory

    return factory()


def get_toolkit(**kwargs):
    from robots.ruabench.robot_spec import get_toolkit as factory

    return factory(**kwargs)
