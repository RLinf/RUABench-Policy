"""ARX5 and Sharpa Wave01 profiles built from the authored left and right models."""

from functools import partial

from ruabench.env.robot.profile import RobotProfile


def _articulation_cfg(usd_path, *, model):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    hand_options = (
        {"stiffness": None, "damping": None}
        if model.get("hand_use_usd_drives", False)
        else {
            "stiffness": model.get("hand_stiffness", 20.0),
            "damping": model.get("hand_damping", 0.5),
            "effort_limit_sim": model.get("hand_effort_limit", 10.0),
            "friction": model.get("hand_friction", 0.01),
        }
    )
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=True,
                solver_position_iteration_count=model.get("solver_position_iteration_count", 32),
                solver_velocity_iteration_count=model.get("solver_velocity_iteration_count", 4),
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=dict(model["default_joint_positions"])
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(model["arm_joint_names"]),
                stiffness=model["arm_stiffness"],
                damping=model["arm_damping"],
                effort_limit_sim=model["arm_effort_limit"],
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=list(model["finger_joint_names"]), **hand_options
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )


def arx5_sharpa_profile(model):
    """Use the same named-joint and contact protocol as the other dexterous profile."""
    hand = tuple(model["finger_joint_names"])
    links = tuple(model["finger_links"])
    palm = set(model.get("palm_contact_links", ()))
    groups = {name: "palm" if name in palm else name.split("_", 2)[1] for name in links}
    initial = dict(model["default_joint_positions"])
    return RobotProfile(
        name=model["name"],
        asset_id="isaac/" + model["name"],
        tool_frame=model["tool_frame"],
        arm_joint_names=tuple(model["arm_joint_names"]),
        hand_joint_names=hand,
        contact_links=links,
        contact_link_groups=groups,
        body_paths={name: name for name in links},
        open_hand_positions=(0.0,) * len(hand),
        initial_joint_positions=initial,
        planner_model=model.get("planner_model"),
        gripper_max_width_m=None,
        hand_joint_units="rad",
        articulation_factory=partial(_articulation_cfg, model=model),
        supports_task_expert=True,
    )
