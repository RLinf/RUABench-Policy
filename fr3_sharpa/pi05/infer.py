"""Package a Wave01 π0.5 checkpoint with its tokenizer and run JointPolicy."""

from fr3_sharpa import sdk as backend
from rua_policy import artifacts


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
        from rbench_cuda.infer import JointPolicy

        backend.predict(job, path, JointPolicy, path / "rbench_cuda/joints.json")


if __name__ == "__main__":
    from rua_policy.__main__ import main

    main(target=__spec__.name)
