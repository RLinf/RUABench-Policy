"""Data preparation shared by Panda and dual ARX5."""

from infra import sources


def prepare_lerobot(ctx):
    """Run the gripper converter in its CPU environment."""
    module = "shared.gripper.lerobot" if ctx.format == "lerobot-v21" else "shared.gripper.data"
    cmd = [ctx.python("data"), "-m", module, ctx.embodiment]
    cmd.extend(["--raw", str(ctx.raw), "--episodes", str(ctx.episodes), "--output", str(ctx.lerobot)])
    ctx.exec(
        cmd,
        cwd=sources.ROOT,
        env={
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
        },
    )
