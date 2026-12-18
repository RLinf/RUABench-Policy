"""Package a Wave01 π0.5 checkpoint with its tokenizer and run JointPolicy."""

from importlib import import_module

from fr3_sharpa import data
from fr3_sharpa import sdk as backend
from infra import artifacts


def export(job):
    source = artifacts.checkpoint(job)
    files = [source / "contract.json", source / "model.safetensors"]
    for file in files:
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing or empty checkpoint file: {file}")
    with backend.package(job, source, files) as root:
        backend.pi_code(job, root, "infer.py")
        name = "paligemma_tokenizer.model"
        for tokenizer in (source / name, source / "validation/base" / name):
            if tokenizer.is_file():
                break
        else:
            tokenizer = backend.required("RUA_WAVE_PI05_BASE") / name
        backend.link(tokenizer, root / "validation/base" / name)


def infer(job):
    with backend.runtime(job, "DexJoCo-X") as path:
        package = data.cuda_package(path)
        policy = import_module(f"{package.name}.infer").JointPolicy
        backend.predict(job, path, policy, package / "joints.json")


if __name__ == "__main__":
    from infra.__main__ import main

    main(target=__spec__.name)
