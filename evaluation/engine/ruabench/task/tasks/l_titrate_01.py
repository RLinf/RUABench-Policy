"""Compatibility exports for the shared l titrate 01 implementation."""

from ruabench.task.shared.domain.l_titrate_01 import BaseTask as BaseTask
from ruabench.task.shared.domain.l_titrate_01 import BuretteConfig as BuretteConfig
from ruabench.task.shared.domain.l_titrate_01 import BuretteModel as BuretteModel
from ruabench.task.shared.domain.l_titrate_01 import Task as Task
from ruabench.task.shared.domain.l_titrate_01 import TaskResult as TaskResult
from ruabench.task.shared.domain.l_titrate_01 import TaskStatus as TaskStatus
from ruabench.task.shared.domain.l_titrate_01 import ellipse_inside_clearance

__all__ = ["BuretteConfig", "BuretteModel", "Task"]

_ellipse_inside_clearance = ellipse_inside_clearance
