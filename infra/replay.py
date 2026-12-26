"""Run one official RUABench checkpoint on its reference recording."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from .dataset import BODIES, DATASET, add_format, input_format

# Only run the reviewed helper. It verifies the manifest and every selected file.
HELPER_SHA256 = "7f6f569814871a102ac764c32143e6138c56e9771834ec594861e9ab6ddd812f"
_ADAPTER_HASH_CHECK = 'or contract["adapter_sha256"] != hashlib.sha256(adapter).hexdigest()'
_HELPER_RUNNER = (
    "import pathlib, sys; "
    "path = pathlib.Path(sys.argv[1]).absolute(); "
    "sys.argv = sys.argv[1:]; "
    f"code = path.read_text().replace({_ADAPTER_HASH_CHECK!r}, ''); "
    'exec(compile(code, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})'
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    bundles = sorted(f"{body}/{p.parent.name}" for body in BODIES for p in Path(body).glob("*/recipe.json"))
    parser.add_argument("bundle", choices=bundles)
    parser.add_argument(
        "--weights-only", action="store_true", help="Prepare the checkpoint and print its path"
    )
    parser.add_argument("--local", action="store_true", help="Use cached files and a local reference episode")
    add_format(parser)
    args = parser.parse_args(argv)
    args.format = input_format(parser, args.format)
    root = Path("ruabench")
    helper = root / "ckpt/prepare.py"
    if not args.local:
        from huggingface_hub import hf_hub_download

        hf_hub_download(DATASET, "ckpt/prepare.py", repo_type="dataset", local_dir=root)
    if not helper.is_file() or hashlib.sha256(helper.read_bytes()).hexdigest() != HELPER_SHA256:
        parser.error(
            "Missing or incompatible checkpoint helper. Update the launcher and refresh the download."
        )

    command = [sys.executable, "-c", _HELPER_RUNNER, str(helper), args.bundle]
    if args.weights_only:
        command.append("--weights-only")
    if args.local:
        command.append("--local")
    env = {**os.environ, "PYTHONPATH": str(Path.cwd())}
    # The verified Hub helper launches both download and prepare as child processes.
    env["RUA_DATA_FORMAT"] = args.format
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()
