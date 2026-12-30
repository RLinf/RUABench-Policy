"""Lightweight π0.5 evaluation registration."""

import os
from pathlib import Path

from ruabench.runner.evaluation.policy_spec import PolicySpec

DEFAULT_CONTRACT = Path(__file__).with_name("arx5_dual_14dof.yaml")


def load_contract(path):
    """Read model metadata only when a suite needs the wire contract."""
    if path is None:
        path = Path(os.environ.get("RUABENCH_BIMANUAL_CONTRACT", DEFAULT_CONTRACT))
    from omegaconf import OmegaConf

    config = OmegaConf.load(path)
    contract = config.get("contract", config)
    if "arms" not in contract:
        from .single_arm import Pi05Contract

        return {"protocol": Pi05Contract.load(path).metadata()["protocol"]}

    from policy.common.embodiment import BimanualContract

    contract = BimanualContract.load(path)
    if [(arm.arm_id, arm.dimension) for arm in contract.arms] != [("left", 7), ("right", 7)]:
        raise ValueError("this fixed-layout policy requires two 7D ARX5 parallel-gripper arms")
    if any(arm.hand_joint_names for arm in contract.arms):
        raise ValueError("the ARX5 14D contract requires parallel grippers")
    return contract.metadata()


SPEC = PolicySpec(
    kind="vla",
    name="pi05",
    entries={
        "panda_gripper": "policy.vla.pi05.single_arm:build_policy",
        "dual_arx5_gripper": "policy.vla.pi05.bimanual:build_policy",
    },
    endpoint_env="RUABENCH_PI05_ENDPOINT",
    default_endpoint="http://127.0.0.1:8780",
    protocol="ruabench.pi05.v1",
    contract_env="RUABENCH_PI05_CONTRACT",
    default_contract=Path(os.environ.get("RUABENCH_BIMANUAL_CONTRACT", DEFAULT_CONTRACT)),
    load_contract=load_contract,
    chunk_size=10,
)
