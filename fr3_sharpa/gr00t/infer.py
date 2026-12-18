"""Package the Wave01 GR00T processor, weights and SDK, then run WavePolicy."""

import json

from fr3_sharpa import data
from fr3_sharpa import sdk as backend
from infra import artifacts
from shared.gr00t import gr00t_files


def export(job):
    source = artifacts.checkpoint(job)
    joints = data.cuda_package(job.dex) / "joints.json"
    supplied = source / "joints.json"
    if supplied.is_file() and json.loads(supplied.read_text()) != json.loads(joints.read_text()):
        raise ValueError(f"Unexpected Wave01 joint order in {supplied}")
    with backend.package(job, source, gr00t_files(source)) as root:
        for name in ("infer.py", "wave01_config.py"):
            backend.link(job.dex / "gr00t_book" / name, root / name)
        backend.link(joints, root / "joints.json")
        backend.link(job.gr00t, root / "Isaac-GR00T")
        backend.link_cosmos(source, root)


def infer(job):
    with backend.runtime(job, "Isaac-GR00T") as path:
        from infer import WavePolicy

        backend.predict(job, path, WavePolicy, path / "joints.json")


if __name__ == "__main__":
    from infra.__main__ import main

    main(target=__spec__.name)
