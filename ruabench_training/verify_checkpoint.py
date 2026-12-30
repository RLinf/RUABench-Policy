#!/usr/bin/env python3
"""Standalone CPU-only RUABench checkpoint contract verifier for GR00T N1.7 fine-tunes.

Validates single-arm Panda (8-DoF) or dual-arm ARX5 (14-DoF) checkpoints against the
exact RUABench policy/vla/gr00t contract without requiring GPU, PyTorch, or the RUABench repo.
"""

import argparse
import json
import math
from pathlib import Path
import sys

EMBODIMENT_TAG = "new_embodiment"
LANGUAGE_KEY = "annotation.human.task_description"
HORIZON = 16

CONTRACTS = {
    "panda": {
        "protocol": "ruabench.gr00t.v1",
        "views": ["front", "wrist"],
        "groups": [
            ("arm", 7, True),
            ("gripper", 1, False),
        ],
    },
    "arx5_dual": {
        "protocol": "ruabench.gr00t.bimanual.v1",
        "views": ["front", "left_wrist", "right_wrist"],
        "groups": [
            ("left_arm", 6, True),
            ("left_gripper", 1, False),
            ("right_arm", 6, True),
            ("right_gripper", 1, False),
        ],
    },
}


def _load_json(path: Path, errors: list[str]) -> dict | None:
    if not path.is_file():
        errors.append(f"Missing required file: {path.name}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Failed to parse {path.name}: {exc}")
        return None
    if not isinstance(data, dict):
        errors.append(f"{path.name} must contain a JSON object")
        return None
    return data


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_1d_bounds(container: dict, section: str, key: str, dim: int, errors: list[str]) -> None:
    entry = container.get(key)
    if not isinstance(entry, dict):
        errors.append(f"statistics.json missing {EMBODIMENT_TAG}.{section}.{key}")
        return
    lo = entry.get("min")
    hi = entry.get("max")
    if not isinstance(lo, list) or not isinstance(hi, list):
        errors.append(f"statistics.json {EMBODIMENT_TAG}.{section}.{key} must define list min/max")
        return
    if len(lo) != dim or len(hi) != dim:
        errors.append(
            f"statistics.json {EMBODIMENT_TAG}.{section}.{key} min/max length mismatch: "
            f"expected {dim}, got min={len(lo)}, max={len(hi)}"
        )
        return
    for idx, (a, b) in enumerate(zip(lo, hi)):
        if not (_is_finite_number(a) and _is_finite_number(b)):
            errors.append(f"statistics.json {EMBODIMENT_TAG}.{section}.{key}[{idx}] has non-finite bound")
            return
        if a > b:
            errors.append(f"statistics.json {EMBODIMENT_TAG}.{section}.{key}[{idx}] has min ({a}) > max ({b})")
            return


def _check_relative_bounds(container: dict, key: str, dim: int, errors: list[str]) -> None:
    entry = container.get(key)
    if not isinstance(entry, dict):
        errors.append(f"statistics.json missing {EMBODIMENT_TAG}.relative_action.{key}")
        return
    lo = entry.get("min")
    hi = entry.get("max")
    if not isinstance(lo, list) or not isinstance(hi, list):
        errors.append(f"statistics.json {EMBODIMENT_TAG}.relative_action.{key} must define list min/max")
        return
    if len(lo) != HORIZON or len(hi) != HORIZON:
        errors.append(
            f"statistics.json {EMBODIMENT_TAG}.relative_action.{key} horizon length mismatch: "
            f"expected {HORIZON}, got min={len(lo)}, max={len(hi)}"
        )
        return
    for step, (row_lo, row_hi) in enumerate(zip(lo, hi)):
        if not isinstance(row_lo, list) or not isinstance(row_hi, list) or len(row_lo) != dim or len(row_hi) != dim:
            errors.append(
                f"statistics.json {EMBODIMENT_TAG}.relative_action.{key}[{step}] expected length {dim}"
            )
            return
        for idx, (a, b) in enumerate(zip(row_lo, row_hi)):
            if not (_is_finite_number(a) and _is_finite_number(b)):
                errors.append(
                    f"statistics.json {EMBODIMENT_TAG}.relative_action.{key}[{step}][{idx}] has non-finite bound"
                )
                return
            if a > b:
                errors.append(
                    f"statistics.json {EMBODIMENT_TAG}.relative_action.{key}[{step}][{idx}] has min ({a}) > max ({b})"
                )
                return


def _detect_embodiment(modality_cfg: dict) -> str | None:
    state_keys = (modality_cfg.get("state") or {}).get("modality_keys")
    for name, spec in CONTRACTS.items():
        if state_keys == [g[0] for g in spec["groups"]]:
            return name
    return None


def verify_checkpoint(checkpoint_dir: Path, embodiment: str = "auto", check_weights: bool = True) -> dict:
    errors: list[str] = []
    warnings: list[str] = []

    if not checkpoint_dir.is_dir():
        return {
            "ok": False,
            "checkpoint": str(checkpoint_dir),
            "embodiment": embodiment,
            "errors": [f"Checkpoint directory does not exist: {checkpoint_dir}"],
            "warnings": [],
        }

    proc_cfg = _load_json(checkpoint_dir / "processor_config.json", errors)
    stats = _load_json(checkpoint_dir / "statistics.json", errors)
    emb_ids = _load_json(checkpoint_dir / "embodiment_id.json", errors)

    if check_weights:
        index_path = checkpoint_dir / "model.safetensors.index.json"
        single_path = checkpoint_dir / "model.safetensors"
        if index_path.is_file():
            index_data = _load_json(index_path, errors)
            if index_data is not None:
                weight_map = index_data.get("weight_map")
                if not isinstance(weight_map, dict) or not weight_map:
                    errors.append("model.safetensors.index.json missing non-empty weight_map")
                else:
                    for shard in sorted(set(weight_map.values())):
                        if not (checkpoint_dir / shard).is_file():
                            errors.append(f"Missing safetensor shard referenced by index: {shard}")
        elif not single_path.is_file():
            errors.append("Missing model weights (neither model.safetensors.index.json nor model.safetensors found)")

    resolved_embodiment = None
    embodiment_id_value = None

    if emb_ids is not None:
        raw_id = emb_ids.get(EMBODIMENT_TAG)
        if not isinstance(raw_id, int) or isinstance(raw_id, bool):
            errors.append(f"embodiment_id.json missing integer entry for '{EMBODIMENT_TAG}'")
        else:
            embodiment_id_value = raw_id

    if proc_cfg is not None:
        kwargs = proc_cfg.get("processor_kwargs", proc_cfg)
        if not isinstance(kwargs, dict):
            errors.append("processor_config.json processor_kwargs must be a JSON object")
        else:
            if kwargs.get("use_relative_action") is not True:
                errors.append(
                    f"processor_config.json must set use_relative_action=true (got {kwargs.get('use_relative_action')!r})"
                )
            if kwargs.get("use_percentiles") is not False:
                errors.append(
                    f"processor_config.json must set use_percentiles=false (got {kwargs.get('use_percentiles')!r})"
                )

            modality_configs = kwargs.get("modality_configs")
            if not isinstance(modality_configs, dict) or EMBODIMENT_TAG not in modality_configs:
                errors.append(f"processor_config.json missing modality_configs['{EMBODIMENT_TAG}']")
            else:
                mc = modality_configs[EMBODIMENT_TAG]
                if embodiment == "auto":
                    resolved_embodiment = _detect_embodiment(mc)
                    if resolved_embodiment is None:
                        errors.append(
                            "Could not auto-detect embodiment from state modality_keys: "
                            f"{(mc.get('state') or {}).get('modality_keys')!r}"
                        )
                else:
                    resolved_embodiment = embodiment

                if resolved_embodiment in CONTRACTS:
                    spec = CONTRACTS[resolved_embodiment]
                    group_keys = [name for name, _, _ in spec["groups"]]
                    expected_modalities = {
                        "video": (spec["views"], [0]),
                        "state": (group_keys, [0]),
                        "language": ([LANGUAGE_KEY], [0]),
                        "action": (group_keys, list(range(HORIZON))),
                    }
                    for mod_name, (exp_keys, exp_deltas) in expected_modalities.items():
                        mod = mc.get(mod_name)
                        if not isinstance(mod, dict):
                            errors.append(f"modality_configs['{EMBODIMENT_TAG}'] missing '{mod_name}'")
                            continue
                        got_keys = mod.get("modality_keys")
                        got_deltas = mod.get("delta_indices")
                        if got_keys != exp_keys or got_deltas != exp_deltas:
                            errors.append(
                                f"Modality '{mod_name}' mismatch: expected keys={exp_keys} delta_indices={exp_deltas}, "
                                f"got keys={got_keys} delta_indices={got_deltas}"
                            )

                    action_mod = mc.get("action") if isinstance(mc.get("action"), dict) else {}
                    raw_cfgs = action_mod.get("action_configs") or []
                    normalized_cfgs = []
                    for cfg in raw_cfgs:
                        if not isinstance(cfg, dict):
                            normalized_cfgs.append(cfg)
                            continue
                        normalized_cfgs.append(
                            (
                                str(cfg.get("rep", "")).lower(),
                                str(cfg.get("type", "")).lower(),
                                str(cfg.get("format", "")).lower(),
                                cfg.get("state_key"),
                            )
                        )
                    expected_cfgs = [
                        (
                            "relative" if is_rel else "absolute",
                            "non_eef",
                            "default",
                            name if is_rel else None,
                        )
                        for name, _, is_rel in spec["groups"]
                    ]
                    if normalized_cfgs != expected_cfgs:
                        errors.append(
                            f"Action representations mismatch: expected {expected_cfgs}, got {normalized_cfgs}"
                        )

    if stats is not None and resolved_embodiment in CONTRACTS:
        spec = CONTRACTS[resolved_embodiment]
        emb_stats = stats.get(EMBODIMENT_TAG)
        if not isinstance(emb_stats, dict):
            errors.append(f"statistics.json missing '{EMBODIMENT_TAG}' entry")
        else:
            state_stats = emb_stats.get("state")
            action_stats = emb_stats.get("action")
            rel_stats = emb_stats.get("relative_action")
            if not isinstance(state_stats, dict):
                errors.append(f"statistics.json missing {EMBODIMENT_TAG}.state")
            if not isinstance(action_stats, dict):
                errors.append(f"statistics.json missing {EMBODIMENT_TAG}.action")
            if not isinstance(rel_stats, dict):
                errors.append(f"statistics.json missing {EMBODIMENT_TAG}.relative_action")
            for name, dim, is_rel in spec["groups"]:
                if isinstance(state_stats, dict):
                    _check_1d_bounds(state_stats, "state", name, dim, errors)
                if isinstance(action_stats, dict):
                    _check_1d_bounds(action_stats, "action", name, dim, errors)
                if is_rel and isinstance(rel_stats, dict):
                    _check_relative_bounds(rel_stats, name, dim, errors)

    result = {
        "ok": len(errors) == 0,
        "checkpoint": str(checkpoint_dir),
        "embodiment": resolved_embodiment or embodiment,
        "embodiment_tag": EMBODIMENT_TAG,
        "embodiment_id": embodiment_id_value,
        "horizon": HORIZON,
        "errors": errors,
        "warnings": warnings,
    }
    if resolved_embodiment in CONTRACTS:
        spec = CONTRACTS[resolved_embodiment]
        result["protocol"] = spec["protocol"]
        result["views"] = spec["views"]
        result["action_dim"] = sum(dim for _, dim, _ in spec["groups"])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to GR00T N1.7 checkpoint directory")
    parser.add_argument(
        "--embodiment",
        choices=("auto", "panda", "arx5_dual"),
        default="auto",
        help="Target RUABench embodiment contract (default: auto-detect)",
    )
    parser.add_argument(
        "--skip-weight-check",
        action="store_true",
        help="Skip verifying presence of model safetensor shard files",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    args = parser.parse_args(argv)

    result = verify_checkpoint(
        args.checkpoint.expanduser().resolve(),
        embodiment=args.embodiment,
        check_weights=not args.skip_weight_check,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        print(
            f"[{status}] checkpoint={result['checkpoint']} "
            f"embodiment={result['embodiment']} "
            f"protocol={result.get('protocol', 'unknown')} "
            f"action_dim={result.get('action_dim', 'unknown')} "
            f"horizon={result['horizon']} "
            f"embodiment_id={result['embodiment_id']}"
        )
        for err in result["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
        for warn in result["warnings"]:
            print(f"  WARN: {warn}", file=sys.stderr)

    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
