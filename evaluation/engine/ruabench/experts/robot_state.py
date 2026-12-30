"""Per-arm views for serial skills; the authoritative state remains aggregate."""

from ruabench.core.state import contact_forces_by_arm, for_arm, grasping_arm_ids


def robot_view(state, robot_id):
    robots = state.get("robots")
    if robots is None:
        if state["robot"]["robot_id"] != robot_id:
            raise ValueError(f"unknown robot: {robot_id}")
        return state
    if robot_id not in robots:
        raise ValueError(f"unknown robot: {robot_id}")
    entities = {}
    for name, entity in state.get("entities", {}).items():
        value = dict(entity)
        contacts = contact_forces_by_arm(entity)
        if contacts:
            value["contact_force_n"] = {
                **entity.get("contact_force_n", {}),
                **contacts.get(
                    robot_id, {"left_finger_n": 0.0, "right_finger_n": 0.0, "robot_n": 0.0}
                ),
            }
        if "grasped_by_arms" in entity or "grasped_by" in entity:
            value["grasped"] = robot_id in grasping_arm_ids(entity)
        entities[name] = value
    return {**for_arm(state, robot_id), "entities": entities}
