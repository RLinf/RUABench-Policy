"""Operating knowledge appended to RPent's Python policy and live API reference (PyRUA-Lean)."""

from robots.ruabench.prompts.bimanual.system import TACTILE_FEEDBACK_GUIDE, TIMING


def code_system_prompt(variables=None) -> dict[str, str]:
    vars_map = variables or {}
    mode = vars_map.get("timing_mode")
    if mode not in TIMING:
        raise ValueError("RUABench prompt requires environment timing_mode: offline or realtime")
    timing = TIMING[mode]
    if mode == "offline":
        timing += (
            " Take time to reason, inspect saved frames and plan the next cell while paused. "
            "This uses no simulation time, within the planner's wall-clock limits. Gripper and "
            "hand actuation also advance physics for their commanded duration. When a visible "
            "process must progress, advance it with an action or robo.wait(seconds=...) and "
            "check the next observation."
        )
    else:
        timing += (
            " Keep cells short around moving targets or changing signals. Refresh stale images "
            "before committing to contact and use measured sim_time_s between observations."
        )

    sections = {
        "RUABench episode": (
            "Control the configured robot arm(s) (single-arm or dual-arm, parallel gripper or "
            "dexterous hand) for the instruction returned by the environment. Use public main "
            "and wrist RGB-D images and robot proprioception only. Begin with a fresh "
            "robo.observe() so the images, instruction, control_metadata['arms'], and "
            "environment_status describe the current episode. Inspect attached images in "
            "image_order. Read the complete instruction and task_description (when present), "
            "including ordering, hold/seal constraints, and final release/return conditions. "
            "Treat occluded identities and future events as unknown until observed."
        ),
        "Timing": timing,
        "Following the instruction": (
            "Track verified progress and remaining requirements across cells using Python "
            "variables, including ordering constraints (e.g. inspecting all hidden items before "
            "delivering any), objects to return, lids/valves to leave closed, and moving targets. "
            "Print compact structured dicts in cells rather than raw full-state dumps so output "
            "stays readable."
        ),
        "Localizing a target": (
            "Identify the intended object and destination in RGB before measuring depth. Keep "
            "the observation's step paired with chosen pixels: robo.back_project(row=r, col=c, "
            "step=obs['step'], camera=cam) returns world_xyz in metres for that visible surface. "
            "Use exact camera names from obs['image_order'] ('main'/'agentview', 'wrist', or "
            "named wrists such as 'wrist_left'/'wrist_right'). Work at original image resolution, "
            "sample well-inside surfaces rather than rims/gaps, and check for 'error' before "
            "using a point. If a target moved, call robo.observe() again and re-localize."
        ),
        "Motion and bimanual control": (
            "All motion targets use WORLD metres and [w,x,y,z] quaternions for the arm's tool "
            "frame (e.g. link6 for ARX5 / ARX5+Sharpa, panda_hand for Panda, right_hand_C_MC for FR3+Sharpa). In dual-arm environments "
            "(control_metadata['arms'] non-empty), ALWAYS pass arm_id to single-arm tools AND "
            "ALWAYS read per-arm proprioception/tactile from obs['robots'][arm_id]['state'] "
            "(top-level obs['robot_state'] on observe() only mirrors the first arm). Prefer "
            "keeping each arm on its own side of the workspace to avoid cross-arm interference "
            "and joint-limit collisions. Always approach with vertical clearance (+10-15 cm) "
            "before descending so the arm does not collide with tables, trays, or stands. "
            "When lifting or rotating an object to inspect it, move clear away from moving "
            "trays or target bins first so an accidental slip cannot land prematurely in a "
            "delivery container. When carrying upright vessels (flasks, beakers, bottles, pots), "
            "keep wrist orientation level, center beneath any spout and verify visually BEFORE "
            "opening a valve or pouring, and swirl with small gentle horizontal XY circles rather "
            "than large wrist tilts. Around moving conveyors or clustered/hanging objects, retract "
            "clear laterally or upward before traversing so arms do not brush neighboring items. "
            "Use robo.move_to(...) or robo.move_pose(...) for large moves "
            "(substeps accepts any integer 1..25; use 15..25 for detours), robo.move_delta(dxyz, "
            "delta_yaw=..., delta_pitch=..., substeps=5) for short relative adjustments, lid "
            "arcs, pouring tilts, or moving targets, and robo.move_dual(left_xyz=..., "
            "right_xyz=..., left_arm_id=..., right_arm_id=..., substeps=15) to move BOTH arms "
            "in lockstep on the exact same physics ticks (for coordinated picks, two-handed "
            "holds/pours, or parallel work). Check converged, stop_reason, final_eef_pos, "
            "delta_xyz_achieved, and error after each move; if planning fails, change pose, "
            "orientation, or clearance rather than repeating the rejected target."
        ),
        "Grippers, hands, and verification": (
            "On parallel grippers (supports_gripper_width=True), gripper is continuous in [-1, 1] "
            "(width = (1 - gripper) * 0.5 * gripper_max_width_m): robo.release(arm_id=...) opens "
            "(-1), robo.set_gripper(gripper=1, arm_id=...) closes firmly on rigid objects, and "
            "intermediate values (e.g. gripper=0.0..0.5) hold fragile or soft objects gently "
            "without crushing. Check final_gripper_opening, gripper_stalled_on_object, and "
            "gripper_closed_empty immediately in Python before lifting, and preserve your closing "
            "gripper command while carrying. On dexterous hands "
            "(supports_gripper_width=False), never pass gripper=... width arguments; use "
            "robo.grasp_hand(...) when available (or robo.set_hand(...)). Motion, gripper, and "
            "hand calls return compact numeric/proprioceptive/tactile feedback and a saved step "
            "WITHOUT attaching new images; call robo.observe() whenever you need fresh visual "
            "confirmation (e.g. after lifting, flipping/inspecting, opening a lid, or before "
            "final placement) and end the cell at visual decisions so you can inspect the images."
        ),
        "Ending the episode": (
            "Check environment_status['active'] on fresh feedback and stop immediately when "
            "active is False. NEVER call robo.finish(status='stuck', ...) early while "
            "environment_status['active'] is True and turns remain — calling finish('stuck') "
            "immediately forfeits the episode. Before ever considering 'stuck', exhaust at least "
            "5 genuinely different recovery strategies (omitting stop_on_contact_n, approaching "
            "from a different side/yaw/pitch, opening wider with style='open' before closing, "
            "recomputing hand offsets at the current orientation, or switching grasp style "
            "pinch/power). Valid native success requires environment_status['valid'] and "
            "environment_status['success']. Close with robo.finish(status=..., summary=...) "
            "reporting only observed evidence."
        ),
    }
    if vars_map.get("tactile_feedback"):
        sections["Tactile feedback and dexterous grasping"] = (
            TACTILE_FEEDBACK_GUIDE + " In Python cells, compute exact wrist targets with NumPy: "
            "target_xyz = (np.asarray(p_obj) - np.asarray(pinch_offset_from_tool_m)).tolist() "
            "(always reading pinch_offset_from_tool_m and tactile from obs['robots'][arm_id]['state'] "
            "in dual-arm tasks). Note that pinch_offset_from_tool_m is in WORLD frame at the arm's "
            "CURRENT hand_quaternion: if you change orientation, either rotate above the object "
            "first and read the updated pinch_offset_from_tool_m, or transform by "
            "R_new @ R_cur.T @ offset_cur (never assume R_cur is identity). "
            "For dexterous hands, ALWAYS compute quaternions via robo.hand_quat(approach_dir=[...], "
            "jaw_dir=[...], arm_id=...) (level-jaw mode) or robo.hand_quat(finger_dir=[...], "
            "palm_dir=[...], arm_id=...) (always passing arm_id='left' or 'right' on dual-arm!), "
            "check converged==True on move_to()/move_dual(), and inspect lowest_tip_m and "
            "jaw_dir_world in hand_geometry. Use aperture_m=... on grasp_hand(...) or semantic "
            "fingers={...} on set_hand(...) to match object size and clearance cleanly. "
            "Do NOT hardcode stop_on_contact_n into a generic move() wrapper, and NEVER pass "
            "stop_on_contact_n while carrying a grasped object or when descending to bracket "
            "handles, rims, cups, or eggs (light fingertip grazing is normal and must not abort "
            "the approach). Only use stop_on_contact_n (>= 12 N) optionally on blind long "
            "approaches toward flat surfaces."
        )
    return sections
