"""Data preparation shared by Panda and dual ARX5."""

from rua_policy import sources


def prepare_lerobot(ctx):
    """Run the gripper converter in its CPU environment."""
    command = [
        ctx.python("data"),
        "-m",
        "shared.gripper.data",
        ctx.embodiment,
        "--raw",
        str(ctx.raw),
        "--episodes",
        str(ctx.episodes),
        "--output",
        str(ctx.lerobot),
    ]
    ctx.exec(
        command,
        cwd=sources.ROOT,
        env={
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )
