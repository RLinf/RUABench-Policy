"""Genuine Isaac Sim FR3 arm plus the pinned official Sharpa Wave01 hand.

Names and collision-bearing bodies were checked against the composed USD, not
inferred from regex ordering.  See the asset's UPSTREAM.json for provenance.
"""

from math import radians
from pathlib import Path

from ruabench.env.robot.profile import RobotProfile

ARM_JOINTS = tuple(f"fr3_joint{i}" for i in range(1, 8))
HAND_JOINTS = tuple(
    f"right_{finger}_{joint}"
    for finger, joints in (
        ("index", ("MCP_FE", "MCP_AA", "PIP", "DIP")),
        ("middle", ("MCP_FE", "MCP_AA", "PIP", "DIP")),
        ("ring", ("MCP_FE", "MCP_AA", "PIP", "DIP")),
        ("pinky", ("CMC", "MCP_FE", "MCP_AA", "PIP", "DIP")),
        ("thumb", ("CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP")),
    )
    for joint in joints
)
CONTACT_GROUPS = {
    "right_hand_wrist": "palm",
    "right_hand_C_MC": "palm",
    **{
        f"right_{finger}_{link}": finger
        for finger, links in (
            ("index", ("MCP_VL", "PP", "MP", "DP", "elastomer")),
            ("middle", ("MCP_VL", "PP", "MP", "DP", "elastomer")),
            ("ring", ("MCP_VL", "PP", "MP", "DP", "elastomer")),
            ("pinky", ("MC", "MCP_VL", "PP", "MP", "DP", "elastomer")),
            ("thumb", ("MC", "PP", "DP", "elastomer")),
        )
        for link in links
    },
}
# On the fixed 90-degree mount, this presents the palm to the table at reset.
INITIAL_JOINT_POSITIONS = dict(
    zip(ARM_JOINTS, map(radians, (0, 0, 0, -115, 0, 115, -135)), strict=True)
)
INITIAL_JOINT_POSITIONS.update(dict.fromkeys(HAND_JOINTS, 0.0))
_RAD_PER_DEG_INV = 180.0 / 3.141592653589793
_SHARPA_WAVE01_HAND_ACTUATORS = (
    (
        "hand_dip",
        "right_(index|middle|ring|pinky)_DIP",
        0.01578,
        0.00055,
        0.189369,
        0.00042,
        0.000418,
    ),
    (
        "hand_pip_ip",
        "right_((index|middle|ring|pinky)_PIP|thumb_IP)",
        0.01584,
        0.000698,
        0.638,
        0.00061,
        0.02476,
    ),
    (
        "hand_mcp_fe",
        "right_(index|middle|ring|pinky|thumb)_MCP_FE",
        0.083078,
        0.003194,
        1.864,
        0.00265,
        0.104,
    ),
    (
        "hand_mcp_aa",
        "right_(index|middle|ring|pinky|thumb)_MCP_AA",
        0.11557,
        0.00363,
        1.864,
        0.00265,
        0.104,
    ),
    ("hand_pinky_cmc", "right_pinky_CMC", 0.02409, 0.000685, 0.5285, 0.00012, 0.013),
    ("hand_thumb_cmc_fe", "right_thumb_CMC_FE", 0.12138, 0.004206, 3.3, 0.0032, 0.132),
    ("hand_thumb_cmc_aa", "right_thumb_CMC_AA", 0.2304, 0.0078826, 3.3, 0.0032, 0.132),
)


def build_articulation_cfg(usd_path):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    hand_actuators = {
        name: ImplicitActuatorCfg(
            joint_names_expr=[expr],
            stiffness=round(stiff_deg * _RAD_PER_DEG_INV, 6),
            damping=round(damp_deg * _RAD_PER_DEG_INV, 6),
            effort_limit_sim=effort,
            armature=armature,
            friction=friction,
        )
        for name, expr, stiff_deg, damp_deg, effort, armature, friction in _SHARPA_WAVE01_HAND_ACTUATORS
    }

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(Path(usd_path).resolve()),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=INITIAL_JOINT_POSITIONS.copy()),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(ARM_JOINTS),
                stiffness=None,
                damping=None,
            ),
            **hand_actuators,
        },
        soft_joint_pos_limit_factor=1.0,
    )


PROFILE = RobotProfile(
    name="fr3_sharpa",
    asset_id="isaac/fr3_sharpa",
    tool_frame="right_hand_C_MC",
    arm_joint_names=ARM_JOINTS,
    hand_joint_names=HAND_JOINTS,
    contact_links=tuple(CONTACT_GROUPS),
    contact_link_groups=CONTACT_GROUPS,
    body_paths={
        **{name: "sharpa_hand/" + name for name in CONTACT_GROUPS},
        **{f"fr3_link{i}": f"fr3_link{i}" for i in range(8)},
    },
    open_hand_positions=(0.0,) * len(HAND_JOINTS),
    initial_joint_positions=INITIAL_JOINT_POSITIONS,
    planner_model=None,
    gripper_max_width_m=None,
    hand_joint_units="rad",
    articulation_factory=build_articulation_cfg,
)
