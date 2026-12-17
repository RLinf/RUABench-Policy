"""Validate the GR00T files shared by gripper and Wave01 checkpoints."""

import json
from pathlib import Path


def gr00t_files(path):
    """Resolve a GR00T checkpoint without following shard names outside its directory."""
    names = {"config.json", "processor_config.json", "statistics.json", "embodiment_id.json"}
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text()).get("weight_map", {}).values())
        if not shards or any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
            raise ValueError(f"Invalid model shard names in {index}")
        names.update(shards | {index.name})
    else:
        names.add("model.safetensors")
    files = [path / name for name in sorted(names)]
    for file in files:
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing or empty checkpoint file: {file}")
    return files
