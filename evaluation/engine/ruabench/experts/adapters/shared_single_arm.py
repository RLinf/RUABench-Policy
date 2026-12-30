"""Compatibility adapters for existing task queries and tabletop recipes."""

from dataclasses import replace

from ruabench.experts.adapters.protocol import ExpertCapabilities
from ruabench.experts.sequence import validate_recipe
from ruabench.task.base import BaseTask, task_contract


class TaskDelegatingExpertAdapter:
    """Keep task-owned queries bound to the live episode task."""

    def __init__(self, task):
        self._source = task
        self._contract = task_contract(task)

    def _query(self, default, *args):
        try:
            query = getattr(self._source, default.__name__)
        except AttributeError:
            return default(self._source, *args)
        return query(*args)

    def expert_step(self, step, state):
        return self._query(BaseTask.expert_step, step, state)

    def expert_observe(self, state, context):
        return self._query(BaseTask.expert_observe, state, context)

    def expert_condition(self, name, state, context, condition):
        return self._query(BaseTask.expert_condition, name, state, context, condition)

    def expert_targets(self, selector, state, completed, context):
        return self._query(BaseTask.expert_targets, selector, state, completed, context)

    def expert_target(self, name, state, context, step):
        return self._query(BaseTask.expert_target, name, state, context, step)

    def capabilities(self):
        contract = self._contract
        return ExpertCapabilities(
            recover_per_arm=contract.expert_recover_per_arm,
            run_to_task_terminal=contract.run_to_task_terminal,
            peer_motion_guard=contract.peer_motion_guard,
            control_robots=contract.expert_control_robots,
            sequence_factory=contract.expert_sequence,
            validate_recipe=contract.validate_expert_recipe,
        )


class SharedSingleArmExpertAdapter(TaskDelegatingExpertAdapter):
    """Base for tabletop recipes driven by the standard SkillSequence.

    Grasp and place use the built-in Manipulation skill, which owns the shared
    phase transitions and Cartesian geometry. Subclasses can specialize the
    queries without replacing that execution path or the task's skill overrides.
    """

    def capabilities(self):
        capabilities = super().capabilities()
        if capabilities.validate_recipe is None:
            return replace(capabilities, validate_recipe=validate_recipe)
        return capabilities


class _SequenceQueries:
    """Present adapter queries alongside legacy task-specific skill hooks."""

    def __init__(self, source, adapter):
        self._source = source
        self.expert_step = adapter.expert_step
        self.expert_observe = adapter.expert_observe
        self.expert_condition = adapter.expert_condition
        self.expert_targets = adapter.expert_targets
        self.expert_target = adapter.expert_target

    def __getattr__(self, name):
        return getattr(self._source, name)


def sequence_query_source(task, adapter):
    """Keep the original task for unchanged legacy sequences."""
    if adapter.__class__ is TaskDelegatingExpertAdapter:
        return task
    return _SequenceQueries(task, adapter)
