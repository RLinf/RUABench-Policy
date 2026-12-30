"""Lightweight GR00T N1.7 evaluation registration."""

from ruabench.runner.evaluation.policy_spec import PolicySpec

SPEC = PolicySpec(
    kind="vla",
    name="gr00t",
    entries={"panda_gripper": "policy.vla.gr00t.single_arm:build_policy"},
    endpoint_env="RUABENCH_GR00T_ENDPOINT",
    default_endpoint="http://127.0.0.1:8779",
    protocol="ruabench.gr00t.v1",
    chunk_size=16,
    reports_model_timing=True,
)
