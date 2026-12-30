"""Composition of component tasks in one physical scene."""

from dataclasses import replace
from math import isfinite

from ruabench.env.scene.scene_types import SceneBuilder
from ruabench.task.base import BaseTask, TaskResult, TaskStatus


class SharedSceneTask(BaseTask):
    """Small lifecycle adapter; concrete tasks own geometry and scoring decisions.

    Components use their original names locally. Bindings explicitly identify the
    same physical body across components; all other names are namespaced. Scene
    assembly rejects conflicting owners rather than silently replacing geometry.
    """

    def __init__(self, config):
        self.config = config
        self.components = {}
        self.bindings = {}
        self.owners = {}
        self.completed = set()
        self._last_time = None
        self._name_cache = {}
        self._reverse_name_cache = {}
        self._non_robot_items = {}
        self._robot_ids = set()

    def add_component(self, name, task, *, bindings=None):
        if not name or name in self.components:
            raise ValueError("component names must be unique and nonempty")
        self.components[name] = task
        self.bindings[name] = dict(bindings or {})

    def physical_id(self, component, local_id):
        return self.bindings[component].get(local_id, f"{component}__{local_id}")

    def _names(self, component):
        if component in self._name_cache:
            return self._name_cache[component]
        builder = SceneBuilder()
        self.components[component].build_scene(builder)
        names = {e.entity_id: self.physical_id(component, e.entity_id) for e in builder.entities}
        self._robot_ids.update(names[e.entity_id] for e in builder.entities if e.role == "robot")
        self._name_cache[component] = names
        self._reverse_name_cache[component] = {physical: local for local, physical in names.items()}
        self._non_robot_items[component] = tuple(
            (local, physical)
            for local, physical in names.items()
            if physical not in self._robot_ids
        )
        return names

    @staticmethod
    def _parameters(parameters, names):
        # Only entity-reference fields are translated. USD part names and paths
        # belong to their source asset and must not be namespaced.
        result = dict(parameters)
        for key in ("support_contacts", "excluded_entity_collisions", "contact_entities"):
            if key in result:
                result[key] = [names.get(n, n) for n in result[key]]
        for key in ("parent_entity", "support_entity", "grasp_entity", "connected_entity"):
            if key in result:
                result[key] = names.get(result[key], result[key])
        return result

    def build_scene(self, builder):
        assembled = {}
        rays = []
        for name, task in self.components.items():
            local = SceneBuilder()
            task.build_scene(local)
            names = {e.entity_id: self.physical_id(name, e.entity_id) for e in local.entities}
            for entity in local.entities:
                target = names[entity.entity_id]
                if target in assembled:
                    if target not in self.owners:
                        raise ValueError(f"shared entity {target} requires an explicit owner")
                    if self.owners[target] != name:
                        continue
                elif target in self.owners and self.owners[target] != name:
                    continue
                prim = entity.prim_path
                if prim and target not in self.owners:
                    prim = f"/World/Components/{name}/" + prim.removeprefix("/World/")
                # The source prim path may bind an imported workcell. A shared
                # entity retains its owner's binding; independent imports require
                # an explicit per-component prim path in the concrete layout.
                assembled[target] = replace(
                    entity,
                    entity_id=target,
                    parameters=self._parameters(entity.parameters, names),
                    prim_path=prim,
                )
            for ray in local.rays:
                rays.append(
                    replace(
                        ray,
                        ray_id=f"{name}__{ray.ray_id}",
                        origin_entity=names.get(ray.origin_entity, ray.origin_entity),
                        exclude_entities=tuple(names.get(n, n) for n in ray.exclude_entities),
                    )
                )
        for target, owner in self.owners.items():
            if owner not in self.components or target not in assembled:
                raise ValueError(f"missing owner for shared entity {target}")
        prims = [e.prim_path for e in assembled.values() if e.prim_path]
        if len(prims) != len(set(prims)):
            raise ValueError("independent components bind the same USD prim; fix the layout")
        for entity in assembled.values():
            builder.add(entity)
        for ray in rays:
            builder.add_ray(ray)

    def component_state(self, name, state, *, include_state_fields=True):
        if name not in self._name_cache:
            self._names(name)
        if not include_state_fields:
            cache = getattr(self, "_comp_state_cache", None)
            if cache is not None and cache[0] is state and name in cache[1]:
                return cache[1][name]
        reverse = self._reverse_name_cache[name]
        state_entities = state["entities"]
        entities = {}
        for local, physical in self._non_robot_items[name]:
            raw = state_entities[physical]
            scn = raw.get("support_contact_n")
            scfw = raw.get("support_contact_force_w")
            if scn is None and scfw is None:
                entities[local] = raw
            else:
                entity = dict(raw)
                if scn is not None:
                    entity["support_contact_n"] = {
                        reverse.get(key, key): value for key, value in scn.items()
                    }
                if scfw is not None:
                    entity["support_contact_force_w"] = {
                        reverse.get(key, key): value for key, value in scfw.items()
                    }
                entities[local] = entity
        if include_state_fields:
            return {**state, **self.components[name].state_fields(), "entities": entities}
        res = {**state, "entities": entities}
        cache = getattr(self, "_comp_state_cache", None)
        if cache is None or cache[0] is not state:
            self._comp_state_cache = (state, {name: res})
        else:
            cache[1][name] = res
        return res

    def _expert_scope(self, value):
        if isinstance(value, str):
            scope, separator, _ = value.partition("__")
            return scope if separator and scope in self.components else None
        if isinstance(value, dict):
            for key in (
                "target_query",
                "name",
                "before_lift",
                "until",
                "condition",
                "object_id",
                "target_id",
                "support_id",
            ):
                scope = self._expert_scope(value.get(key))
                if scope is not None:
                    return scope
        return None

    def _expert_references(self, value, scope, *, local, key=""):
        names = self._names(scope)
        ids = {physical: name for name, physical in names.items()} if local else names
        if isinstance(value, dict):
            return {
                k: self._expert_references(v, scope, local=local, key=k) for k, v in value.items()
            }
        if isinstance(value, (tuple, list)):
            return [self._expert_references(v, scope, local=local, key=key) for v in value]
        if not isinstance(value, str):
            return value
        if key in {
            "object_id",
            "target_id",
            "support_id",
            "entity_id",
            "drawer_id",
            "contacts",
            "placement_support_id",
            "placement_support_ids",
        }:
            return ids.get(value, value)
        if key in {"name", "target_query"}:
            return value.removeprefix(scope + "__") if local else scope + "__" + value
        if key == "field" and value.startswith("entities."):
            parts = value.split(".")
            parts[1] = ids.get(parts[1], parts[1])
            return ".".join(parts)
        return value

    def expert_step(self, step, state):
        scope = self._expert_scope(step)
        if scope is None:
            return super().expert_step(step, state)
        local = self._expert_references(step, scope, local=True)
        result = self.components[scope].expert_step(local, self.component_state(scope, state))
        return self._expert_references(result, scope, local=False)

    def expert_condition(self, name, state, context, condition):
        scope = self._expert_scope(name)
        if scope is None:
            return super().expert_condition(name, state, context, condition)
        return self.components[scope].expert_condition(
            name.removeprefix(scope + "__"),
            self.component_state(scope, state),
            context,
            self._expert_references(condition, scope, local=True),
        )

    def expert_target(self, name, state, context, step):
        scope = self._expert_scope(name)
        if scope is None:
            return super().expert_target(name, state, context, step)
        return self.components[scope].expert_target(
            name.removeprefix(scope + "__"),
            self.component_state(scope, state),
            context,
            self._expert_references(step, scope, local=True),
        )

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self._name_cache.clear()
        self._reverse_name_cache.clear()
        self._non_robot_items.clear()
        self._robot_ids.clear()
        for task in self.components.values():
            task.sample_episode(seed)
        self.completed.clear()
        self._last_time = None
        self.sampled = {
            "seed": seed,
            "components": {
                name: dict(getattr(t, "sampled", {})) for name, t in self.components.items()
            },
        }

    def reset(self, context, rng):
        self.completed.clear()
        self._last_time = None
        for name, task in self.components.items():
            task.reset(_ResetView(self, name, context), rng)

    def update(self, state, dt):
        now = state["sim_time_s"]
        if not isfinite(dt) or dt <= 0 or not isfinite(now):
            raise ValueError("composition requires finite time and positive dt")
        if self._last_time is not None and now < self._last_time:
            raise ValueError("component time cannot go backwards without reset")
        self._last_time = now
        commands = []
        # Completed components keep updating. Their devices and physical
        # processes never pause merely because a checkpoint was reached.
        for name, task in self.components.items():
            for command in task.update(
                self.component_state(name, state, include_state_fields=False), dt
            ):
                if not hasattr(command, "entity_id"):
                    raise TypeError("component command must identify its physical entity")
                commands.append(
                    replace(command, entity_id=self.physical_id(name, command.entity_id))
                )
        return tuple(commands)

    def evaluate(self, state):
        metrics = {}
        statuses = []
        for name, task in self.components.items():
            result = task.evaluate(self.component_state(name, state, include_state_fields=False))
            statuses.append(result.status)
            metrics.update({f"{name}.{key}": value for key, value in result.metrics.items()})
            # Failures remain live after checkpoint success (e.g. a train
            # collision while the agent finishes loading the carton).
            if result.status == TaskStatus.FAILURE:
                return TaskResult(TaskStatus.FAILURE, f"{name}:{result.reason}", metrics)
            if result.status == TaskStatus.SUCCESS:
                self.completed.add(name)
        if state["sim_time_s"] >= self.config.timeout_s:
            return TaskResult(TaskStatus.FAILURE, "composition_timeout", metrics)
        complete = bool(statuses) and all(status == TaskStatus.SUCCESS for status in statuses)
        return TaskResult(
            TaskStatus.SUCCESS if complete else TaskStatus.RUNNING,
            "all_components_complete" if complete else "",
            metrics,
        )

    def state_fields(self):
        return {
            "composition": {
                "completed": sorted(self.completed),
                "components": {name: task.state_fields() for name, task in self.components.items()},
            }
        }

    def visual_commands_at_capture(self, state):
        commands = []
        for name, task in self.components.items():
            project = getattr(task, "visual_commands_at_capture", None)
            if project is not None:
                commands.extend(
                    replace(command, entity_id=self.physical_id(name, command.entity_id))
                    for command in project(
                        self.component_state(name, state, include_state_fields=False)
                    )
                )
        return tuple(commands)

    def video_labels(self, state):
        return (
            f"{self.task_id} | t={state['sim_time_s']:.2f}s",
            f"Completed: {len(self.completed)}/{len(self.components)} | One continuous scene clock",
        )


class _ResetView:
    def __init__(self, composition, name, context):
        self.composition, self.name, self.context = composition, name, context

    @property
    def entity_specs(self):
        return {
            local: replace(self.context.entity_specs[physical], entity_id=local)
            for local, physical in self.composition._names(self.name).items()
        }

    def set_initial_pose(self, entity_id, position, orientation=(1, 0, 0, 0)):
        physical = self.composition.physical_id(self.name, entity_id)
        if self.composition.owners.get(physical, self.name) == self.name:
            self.context.set_initial_pose(physical, position, orientation)

    def reset_connections(self):
        self.context.reset_connections()

    def get(self, entity_id):
        return self.context.get(self.composition.physical_id(self.name, entity_id))

    def select(self, *, role=None):
        return tuple(
            self.get(n) for n, e in self.entity_specs.items() if role is None or e.role == role
        )
