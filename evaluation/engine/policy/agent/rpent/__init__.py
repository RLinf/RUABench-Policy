"""Launch the installed RPent controller with its RUABench robot integration."""

from ruabench.runner.evaluation.policy_spec import PolicySpec


def build_rpent_command(*, episode, output, mode, extra=(), controller_bin=None):
    return [
        controller_bin or "rpent",
        "--robot",
        "ruabench",
        *(("--timing-mode", mode) if mode is not None else ()),
        "--output-dir",
        str(output.resolve()),
        *episode,
        *extra,
    ]


SPEC = PolicySpec(
    kind="agent",
    name="rpent",
    controller_command=build_rpent_command,
    probe_path=None,
    control_hz=None,
)
