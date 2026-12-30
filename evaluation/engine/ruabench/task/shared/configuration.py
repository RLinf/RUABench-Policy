from copy import deepcopy
from pathlib import Path

from ruabench.core import config as core_config
from ruabench.core.config import (
    TASK_KEYS,
    bounds,
    keys,
    mapping,
    merge,
    normalize_modes,
    read_document,
    read_task_layers,
    resolve_path,
    sample_lighting,
    symmetric,
    task_source,
)
from ruabench.env.scene.assets import expand_entity, resolve_references

__all__ = [
    "TASK_KEYS",
    "bounds",
    "dependency_order",
    "normalize_modes",
    "prepare_adaptations",
    "prepare_entity_pool",
    "prepare_pool",
    "read_task_layers",
    "sample_lighting",
    "select_combination",
    "select_entities",
    "symmetric",
    "task_source",
]


def _prepare_overlay_paths(data, group, owner, sources=None):
    # Pool patches contain only ordinary paths and optional entity recipe overrides.
    result = core_config.prepare_paths(data, group, owner, resolve_references=resolve_references)
    if group == "task":
        core_config.prepare_asset_overrides(result, owner, sources, expand_entity=expand_entity)
    return result


def _prepare_task_overlay(data, owner, sources=None):
    return core_config.prepare_task_layer(
        data, owner, sources, prepare_paths=_prepare_overlay_paths
    )


# Select a compatible asset/control combination before resolving an episode.


def prepare_pool(pool, owner, *, prepare_layer=_prepare_task_overlay):
    if isinstance(pool, dict) and "combinations" not in pool:
        return prepare_entity_pool(pool, owner, prepare_layer=prepare_layer)
    pool = deepcopy(mapping(pool, "asset_pool", {"combinations"}))
    keys(pool, {"combinations"}, {"combinations"}, "asset_pool")
    combinations = mapping(
        pool["combinations"], "asset_pool.combinations", set(pool["combinations"])
    )
    if not combinations:
        raise ValueError("asset_pool requires at least one compatible combination")
    for name, entry in combinations.items():
        if not isinstance(name, str) or not name:
            raise ValueError("asset combination names must be nonempty strings")
        entry = mapping(
            entry,
            "asset combination",
            {"status", "assets", "entities", "expert_steps", "parameters", "overrides", "task"},
        )
        keys(
            entry,
            {"status"},
            {"status", "assets", "entities", "expert_steps", "parameters", "overrides", "task"},
            "asset combination",
        )
        if entry["status"] not in {"source_validated", "configuration_validated", "not_accepted"}:
            raise ValueError("asset combination requires an explicit acceptance status")
        if "task" in entry:
            if set(entry) - {"status", "task"}:
                raise ValueError("task combination cannot mix two overlay formats")
            entry["task"] = mapping(
                entry["task"],
                "combination task",
                {
                    "parameters",
                    "randomization",
                    "entities",
                    "asset_overrides",
                    "expert",
                    "overrides",
                },
            )
            patch = deepcopy(entry["task"])
            selections = patch.pop("asset_overrides", None)
            patch = prepare_layer(patch, owner)
            if selections is not None:
                if not isinstance(selections, list):
                    raise ValueError("combination asset_overrides must be a list")
                for selection in selections:
                    keys(selection, {"entity_id", "asset"}, context="combination asset override")
                    selection["asset"] = resolve_path(
                        selection["asset"], owner.parent, "combination asset override"
                    )
                patch["asset_overrides"] = selections
            entry["task"] = patch
        for entity, value in entry.get("assets", {}).items():
            entry["assets"][entity] = resolve_path(value, owner.parent, "asset combination recipe")
        for entity, patch in entry.get("entities", {}).items():
            if "asset" in patch:
                patch["asset"] = resolve_path(
                    patch["asset"], owner.parent, "asset combination entity"
                )
        combinations[name] = entry
    pool["combinations"] = combinations
    return pool


def select_combination(
    definition, seed, sources, requested=None, *, rng, prepare_layer=_prepare_task_overlay
):
    """Select compatible assets using the environment generator."""
    result = deepcopy(definition)
    pool = result.pop("asset_pool", None)
    if pool is None:
        if requested is not None:
            raise ValueError("asset combination requires an asset_pool")
        return result, None
    if "combinations" not in pool:
        return select_entities(definition, seed, sources, requested, rng=rng)
    choices = pool["combinations"]
    names = sorted(choices)
    name = requested if requested is not None else rng.choice(names)
    if name not in choices:
        raise ValueError("unknown compatible asset combination: " + str(name))
    entry = choices[name]
    if "task" in entry:
        patch = prepare_layer(entry["task"], Path.cwd() / "task.yaml", sources)
        result = merge(result, patch, atomic_keys={"asset"})
    for group in ("parameters", "overrides"):
        result[group] = merge(result.get(group, {}), entry.get(group, {}))
    entities = {e["entity_id"]: e for e in result.get("entities", [])}
    for entity, patch in entry.get("entities", {}).items():
        if entity not in entities or "entity_id" in patch:
            raise ValueError("combination references an unknown or renamed entity")
        entities[entity] = merge(entities[entity], patch, atomic_keys={"asset"})
    assets = {e["entity_id"]: e for e in result.get("asset_overrides", [])}
    for entity, recipe in entry.get("assets", {}).items():
        if entity in assets:
            assets[entity] = expand_entity(
                {"entity_id": entity, "asset": recipe}, Path(recipe), read_document, sources
            )
        elif entity in entities:
            entities[entity] = {**entities[entity], "asset": recipe}
            entities[entity].pop("asset_id", None)
        else:
            raise ValueError("combination references an undeclared asset entity")
    if "entities" in result:
        result["entities"] = list(entities.values())
    if "asset_overrides" in result:
        result["asset_overrides"] = list(assets.values())
    steps = result["expert"]["steps"]
    for index, patch in entry.get("expert_steps", {}).items():
        if not isinstance(index, str) or not index.isdecimal() or not 0 <= int(index) < len(steps):
            raise ValueError("combination expert step index is out of range")
        index = int(index)
        if set(patch) - {"settings"}:
            raise ValueError("asset combination may adapt skill settings, not task steps")
        steps[index] = merge(steps[index], patch)
    return result, {
        "combination": name,
        "status": entry["status"],
        "seed": seed,
        "selection": "explicit" if requested is not None else "seeded",
        "pool": names,
    }


# Per-entity choices composed with the existing recipe and task adapters.


def prepare_entity_pool(pool, owner, *, prepare_layer=_prepare_task_overlay):
    result = {}
    for entity, choices in pool.items():
        if (
            not isinstance(entity, str)
            or not entity
            or not isinstance(choices, dict)
            or not choices
        ):
            raise ValueError("asset_pool requires named entities with nonempty choices")
        prepared = {}
        for name, source in choices.items():
            if not isinstance(name, str) or not name:
                raise ValueError("asset choice names must be nonempty strings")
            source = deepcopy(source)
            requires = source.pop("requires", {})

            if "entities" in source:
                source["entities"] = {
                    name: resolve_references([patch], owner.parent)[0]
                    for name, patch in source["entities"].items()
                }
            if "overrides" in source:
                source["overrides"] = prepare_layer({"overrides": source["overrides"]}, owner)[
                    "overrides"
                ]
            if not isinstance(requires, dict) or any(
                not isinstance(v, list) or not v or any(not isinstance(x, str) for x in v)
                for v in requires.values()
            ):
                raise ValueError("asset requires must map entity names to allowed choices")
            entry = prepare_pool(
                {"combinations": {name: source}}, owner, prepare_layer=prepare_layer
            )["combinations"][name]
            if requires:
                entry["requires"] = requires
            prepared[name] = entry
        result[entity] = prepared
    for choices in result.values():
        for entry in choices.values():
            for entity, allowed in entry.get("requires", {}).items():
                if entity not in result or set(allowed) - set(result[entity]):
                    raise ValueError("asset requirement refers to an unknown entity or choice")
    dependency_order(result)
    return result


def dependency_order(pool):
    result = []
    remaining = set(pool)
    while remaining:
        ready = sorted(
            name
            for name in remaining
            if not {entity for entry in pool[name].values() for entity in entry.get("requires", {})}
            & remaining
        )
        if not ready:
            raise ValueError("cyclic asset requirements")
        result.extend(ready)
        remaining.difference_update(ready)
    return result


def prepare_adaptations(adaptations, owner, *, prepare_layer=_prepare_task_overlay):
    if not isinstance(adaptations, list):
        raise ValueError("asset_adaptations must be a list")
    result = []
    for item in adaptations:
        keys(item, {"when", "apply"}, context="asset adaptation")
        when = mapping(item["when"], "asset adaptation conditions", set(item["when"]))
        if not when or any(not isinstance(v, str) for v in when.values()):
            raise ValueError("asset adaptation requires named choices")
        patch = prepare_entity_pool(
            {"adapter": {"apply": item["apply"]}}, owner, prepare_layer=prepare_layer
        )
        result.append({"when": when, "apply": patch["adapter"]["apply"]})
    return result


def select_entities(definition, seed, sources, requested=None, *, rng):
    result = deepcopy(definition)
    pool = result.pop("asset_pool")
    adaptations = result.pop("asset_adaptations", [])
    aliases = result.pop("asset_aliases", {})
    legacy_name = requested if isinstance(requested, str) else None
    if legacy_name is not None:
        if legacy_name not in aliases:
            raise ValueError("unknown compatible asset combination: " + legacy_name)
        requested = aliases[legacy_name]
    if requested is None:
        requested = {}
    if not isinstance(requested, dict) or set(requested) - set(pool):
        raise ValueError("per-entity pools require an entity-to-choice mapping for explicit replay")
    chosen, records = {}, {}

    def apply(entry):
        nonlocal result
        entry = {k: v for k, v in entry.items() if k != "requires"}
        # New per-entity candidates contain complete instance parameters. Clear
        # the previous model's instance parameters before selecting another one.
        replacements = entry.get("entities", {})
        for entity in result.get("entities", []):
            patch = replacements.get(entity["entity_id"], {})
            if "asset" in patch:
                entity["parameters"] = {}
                entity.pop("asset_choices", None)
        result, _ = select_combination(
            {**result, "asset_pool": {"combinations": {"selected": entry}}},
            seed,
            sources,
            "selected",
            rng=rng,
        )

    for entity in dependency_order(pool):
        choices = pool[entity]
        eligible = sorted(
            name
            for name, entry in choices.items()
            if all(
                chosen.get(other) in allowed for other, allowed in entry.get("requires", {}).items()
            )
        )
        if not eligible:
            raise ValueError("no compatible asset choice for " + entity)
        name = requested.get(entity)
        if name is None:
            name = rng.choice(eligible)
        if name not in eligible:
            raise ValueError("unknown or incompatible asset choice: " + entity + "=" + str(name))
        chosen[entity] = name
        records[entity] = {"choice": name, "status": choices[name]["status"], "eligible": eligible}
        apply(choices[name])
    for adaptation in adaptations:
        if set(adaptation["when"]) - set(pool):
            raise ValueError("asset adaptation references an unknown entity")
        if all(chosen[name] == choice for name, choice in adaptation["when"].items()):
            apply(adaptation["apply"])
    status = (
        "not_accepted"
        if any(r["status"] == "not_accepted" for r in records.values())
        else "configuration_validated"
    )
    label = legacy_name or next(
        (name for name, values in aliases.items() if values == chosen),
        ",".join(name + "=" + value for name, value in sorted(chosen.items())),
    )
    return result, {
        "entities": records,
        "seed": seed,
        "status": status,
        "combination": label,
        "selection": "explicit" if requested else "seeded",
    }
