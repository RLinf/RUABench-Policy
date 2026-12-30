"""Native two-arm expert for titration and stable valve closure."""

import math

import numpy as np

from ruabench.experts.tasks.dx_kinematics import HAND, q_axis, q_mul, quat_to_matrix
from ruabench.experts.tasks.dx_motion import (
    SEED_INDEX,
    SEED_THUMB,
    DexterousMotion,
    grasp_base,
    pinch_geometry,
    pinch_quat,
    run_scripted_expert,
    smooth,
)

BEAKER_RADIUS = 0.037
BEAKER_HEIGHT = 0.10
LIFT = 0.003
OPEN = 0.036
SQUEEZE = 0.012
THUMB_REACH = 0.018
WRAP_FINGERS = ("index", "middle")
WRAP_SPREAD_DEG = 8.0
# The open hand comes straight down around the glass (sweeping in from behind knocks it over),
# starting below the stopcock body.
DROP_HEIGHT = 0.08
RECENTRE_TOLERANCE = 0.004
# Palm heading for the right-hand beaker grasp, from an offline IK search (llk_titrate_reach.py):
# the hand wraps the beaker from behind on the left-arm side, clear of the stand rod and foot. Its
# thumb side points down: a thumb-up wrap this low would need the wrist under the bench
# (llk_titrate_beaker_grip.py), and the thumb cannot reach round the glass in a palm grip
# (llk_titrate_power_hand.py).
PALM_DEG = -15.0
# Stopcock key: 26 mm wide (x faces), centred 81 mm out along +Y from the valve body.
KEY_OFFSET_Y = 0.085
# The key is pinched across its x faces, so the left palm can only roll about x: from facing
# down (0) toward the burette, clockwise as seen from the task camera. Past about 50 deg joint 4
# runs out of range during the turn (llk_titrate_lefthand.py).
KEY_PALM_ROLL_DEG = 45.0
# The key is 20 mm tall; rolled, the middle finger would sit below it, so only the index opposes
# the thumb and the middle tucks away.
TUCKED_MIDDLE = {"middle_MCP_FE": 1.45, "middle_PIP": 1.6, "middle_DIP": 1.2}
KEY_GAP = 0.026
KEY_SQUEEZE = 0.010
OPEN_ANGLE = 0.55
CLOSE_TIME = 0.8
TARGET_RATIO = 0.985
SWIRL_AMPLITUDE = 0.18
SWIRL_PERIOD = 1.2
Y_AXIS = np.array([0.0, 1.0, 0.0])
Z_AXIS = np.array([0.0, 0.0, 1.0])


def unit(deg):
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a), 0.0])


def rotate_about(point, axis, angle, position, quat):
    """Pose (position, quat) turned by ``angle`` about the line through ``point`` along ``axis``."""
    spin = q_axis(axis, angle)
    return point + quat_to_matrix(spin) @ (np.asarray(position) - point), q_mul(spin, quat)


def wrap_frame(chain, quat, shift):
    """Cylinder frame in link6: axis ``up``, centre, and the across/side directions a0, b0."""
    axis_c, mid_c = pinch_geometry(chain.side)
    up = quat_to_matrix(quat).T @ np.array([0.0, 0.0, 1.0])
    a0 = axis_c - up * float(np.dot(axis_c, up))
    a0 /= np.linalg.norm(a0)
    return up, mid_c + a0 * shift, a0, np.cross(up, a0)


def finger_heights(chain, quat):
    """Height of each wrap finger above the index along the cylinder axis (palm upright)."""
    up = quat_to_matrix(quat).T @ np.array([0.0, 0.0, 1.0])
    seed = grasp_base()
    for start in (5, 9, 13):
        seed[start : start + 4] = SEED_INDEX
    tips = chain.hand_points(chain.clamp_hand(seed), link="elastomer")
    return {f: float(np.dot(tips[f] - tips["index"], up)) for f in WRAP_FINGERS}


def wrap_hand(chain, quat, radius, shift, log=print):
    """Upright-palm wrap of a vertical cylinder of ``radius`` around the link6-frame centre.

    The thumb pad presses on one side at the pinch height; index, middle and ring lie one above
    another with the palm upright, so each meets the opposite side at its own height instead of
    on one horizontal circle (which the middle and ring cannot reach).
    """
    up, centre, a0, b0 = wrap_frame(chain, quat, shift)
    heights = finger_heights(chain, quat)
    q = grasp_base()
    q[0:5] = SEED_THUMB
    for start in (5, 9):
        q[start : start + 4] = SEED_INDEX
    report = []
    q, err, angle = chain.pad_ik("thumb", centre - a0 * radius, q, facing=a0, weight=0.02)
    report.append(("thumb", err, angle))
    for k, finger in enumerate(WRAP_FINGERS):
        theta = math.radians(WRAP_SPREAD_DEG * (1 - k))
        direction = math.cos(theta) * a0 + math.sin(theta) * b0
        target = centre + direction * radius + up * heights[finger]
        q, err, angle = chain.pad_ik(finger, target, q, facing=-direction, weight=0.02)
        report.append((finger, err, angle))
    if max(e for _, e, _ in report) > 0.004:
        log(
            "  [warn] wrap r=%.0f mm: " % (radius * 1000)
            + " ".join(f"{f}:{e * 1000:.1f}mm/{a:.0f}deg" for f, e, a in report)
        )
    return q


def _titrate(env, bases):
    def log(text):
        print(text, flush=True)

    ex = DexterousMotion(env, bases, arm="right", log=log)
    ex.wait(0.3)

    def process():
        return ex.state()["process"]

    def valve_angle():
        return float(ex.entity("valve")["angle_rad"])

    def report(label):
        p = process()
        q = p["quality"]
        log(
            f"  {label}: valve {valve_angle():.3f} rad, committed {p['committed_ml']:.3f}/{p['equivalence_ml']:.3f} ml, "
            f"mixed {p['mixed_ratio']:.3f}, residual {p['residual_ml']:.3f} ml, flow {p['inlet_flow_ml_s']:.3f} ml/s, "
            f"indicator {p['indicator_fraction']:.2f}, quality {q['quality_ok']}, metrics catching {ex.info['metrics'][0].get('catching')}"
        )

    def grip_forces(name, arm):
        contact = ex.contact_summary(name).get(name, {}).get(arm, {})
        return contact.get("thumb_n", 0.0), contact.get("opposing_finger_n", 0.0)

    beaker = np.asarray(ex.entity("receiver")["position"], float)
    valve = np.asarray(ex.entity("valve")["position"], float)

    def rim_xy():
        """Rim centre of the beaker in the plane: its base origin moved up the tilted axis."""
        held = ex.entity("receiver")
        axis = np.asarray(held["rotation"], float)[:, 2]
        return (np.asarray(held["position"], float) + axis * BEAKER_HEIGHT)[:2]

    def recentre_rim(label):
        """Move the grip so the rim centre sits over the beaker's start, right under the outlet."""
        nonlocal grip
        for _ in range(3):
            error = beaker[:2] - rim_xy()
            if np.linalg.norm(error) < RECENTRE_TOLERANCE:
                break
            grip = grip + [error[0], error[1], 0.0]
            ex.move(ex.link6_for(grip, quat_r), quat_r, None, 0.6, label)
            ex.wait(0.2)
        log(
            f"  {label}: rim centre {np.linalg.norm(beaker[:2] - rim_xy()) * 1000:.1f} mm off the outlet axis"
        )

    p0 = process()
    log(
        f"beaker at {beaker.round(3).tolist()}, valve at {valve.round(3).tolist()}, "
        f"sample {p0['initial_receiver_ml']:.1f} ml, equivalence {p0['equivalence_ml']:.3f} ml"
    )

    # -- right hand: wrap the beaker from behind and lift it off the bench -----------------
    palm = unit(PALM_DEG)
    axis_r = np.cross(Z_AXIS, palm)
    quat_r = pinch_quat(axis_r, palm_world=palm, side="right")
    shift = BEAKER_RADIUS - THUMB_REACH
    # Keep every pad on the glass: the finger stack spans this much above/below the index.
    heights = list(finger_heights(ex.chain, quat_r).values()) + [0.0]
    low, high = beaker[2] + 0.018 - min(heights), beaker[2] + BEAKER_HEIGHT - 0.022 - max(heights)
    pinch_z = 0.5 * (low + high)
    log(
        f"  wrap finger heights {np.round(np.array(heights[:-1]) * 1000, 1).tolist()} mm, pinch at z {pinch_z:.3f}"
    )
    cache = {}

    def wrap(radius):
        key = round(radius, 4)
        if key not in cache:
            cache[key] = wrap_hand(ex.chain, quat_r, radius, shift, log=log)
        return cache[key]

    centre = np.array([beaker[0], beaker[1], pinch_z])
    grip = centre - axis_r * shift
    ex.hand_to(wrap(BEAKER_RADIUS + OPEN / 2), 0.4)
    ex.move(
        ex.link6_for(grip - 0.14 * palm + 0.008 * axis_r, quat_r),
        quat_r,
        None,
        2.2,
        "right behind beaker",
    )
    ex.move(
        ex.link6_for(grip + 0.006 * axis_r, quat_r),
        quat_r,
        None,
        1.1,
        "right around beaker",
    )
    ex.wait(0.2)
    sag = ex.tip_offset(("thumb", "index", "middle"))
    grip = grip - sag
    ex.move(ex.link6_for(grip, quat_r), quat_r, None, 0.3, "right sag fix")
    for r in np.linspace(BEAKER_RADIUS + OPEN / 2, BEAKER_RADIUS - SQUEEZE, 7)[1:]:
        ex.hand_to(wrap(float(r)), 0.12)
    ex.wait(0.3)
    thumb_n, opposing_n = grip_forces("receiver", "right")
    log(f"  right grip thumb {thumb_n:.2f} N opposing {opposing_n:.2f} N")
    grip = grip + [0, 0, LIFT]
    ex.move(ex.link6_for(grip, quat_r), quat_r, None, 0.5, "right lift")
    ex.wait(0.2)
    # Carry the beaker mouth back under the outlet if the grasp nudged or tilted it.
    recentre_rim("right recentre")
    link6_r, _ = ex.link6_world()
    held = ex.entity("receiver")
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(np.asarray(held["rotation"])[2][2])))))
    log(
        f"  beaker now {np.round(held['position'], 4).tolist()} "
        f"(off the outlet by {np.linalg.norm(np.asarray(held['position'][:2]) - beaker[:2]) * 1000:.1f} mm, tilt {tilt:.1f} deg)"
    )

    def swirl_cycle():
        """One back-and-forth twist of the beaker about its own vertical axis, as joint rows.

        Each row is solved from the previous one only: a fallback to another IK branch would
        make the arm lunge and drop the beaker. The twist shrinks until the path is smooth.
        """
        axis_point = np.asarray(ex.entity("receiver")["position"], float)
        steps = max(1, int(round(SWIRL_PERIOD * ex.control_hz)))
        amplitude = SWIRL_AMPLITUDE
        for _ in range(4):
            rows, seed, worst, jump = [], ex.q, 0.0, 0.0
            for i in range(1, steps + 1):
                phi = amplitude * math.sin(2 * math.pi * i / steps)
                pos, quat = rotate_about(axis_point, Z_AXIS, phi, link6_r, quat_r)
                q, pe, re = ex.chain.ik(pos - ex.base, quat, seeds=[seed], iterations=150)
                worst = max(worst, pe + 0.05 * re)
                jump = max(jump, float(np.abs(q - seed).max()))
                rows.append(q)
                seed = q
            if worst < 0.002 and jump < 0.05:
                break
            log(
                f"  [warn] swirl {amplitude:.2f} rad: residual {worst * 1000:.1f} mm, joint step {jump:.3f} rad"
            )
            amplitude *= 0.5
        log(f"  swirl cycle: +/-{amplitude:.2f} rad over {SWIRL_PERIOD:.1f} s")
        return rows

    cycle = []

    def swirl(periods=1):
        if not cycle:
            cycle.extend(swirl_cycle())
        for _ in range(periods):
            ex.label = "swirl"
            if ex.send(cycle, [ex.h] * len(cycle)):
                return True
        return ex.done

    # -- left hand: pinch the stopcock key from the left, palm toward the burette -------------
    ex.use("left")
    roll = math.radians(KEY_PALM_ROLL_DEG)
    palm_l = np.array([0.0, -math.sin(roll), -math.cos(roll)])
    quat_l = pinch_quat([1.0, 0.0, 0.0], palm_world=palm_l, side="left")
    key = valve + [0.0, KEY_OFFSET_Y, 0.0]

    def key_hand(gap):
        q = np.array(ex.opposition(float(gap), far=("index",)), float)
        for joint, value in TUCKED_MIDDLE.items():
            q[HAND.index(joint)] = value
        return q

    ex.hand_to(key_hand(KEY_GAP + OPEN), 0.4)
    ex.joint_move(ex.link6_for(key - 0.07 * palm_l, quat_l), quat_l, 2.2, "left beside key")
    ex.move(ex.link6_for(key, quat_l), quat_l, None, 1.0, "left onto key")
    ex.wait(0.3)
    key_pinch = key - ex.tip_offset(("thumb", "index"))
    ex.move(ex.link6_for(key_pinch, quat_l), quat_l, None, 0.4, "left sag fix")
    for gap in np.linspace(KEY_GAP + OPEN, KEY_GAP - KEY_SQUEEZE, 6)[1:]:
        ex.hand_to(key_hand(gap), 0.1)
    ex.wait(0.3)
    log(
        f"  key grip thumb {grip_forces('valve', 'left')[0]:.2f} N opposing {grip_forces('valve', 'left')[1]:.2f} N, "
        f"valve fields {sorted(ex.entity('valve'))}"
    )
    link6_k, _ = ex.link6_world()
    axis_point = np.array([valve[0], key_pinch[1], valve[2]])
    commanded = 0.0

    def twist(target, duration, label):
        nonlocal commanded
        steps = max(1, int(round(duration * ex.control_hz)))
        rows, seed = [], ex.q
        for i in range(1, steps + 1):
            theta = commanded + (target - commanded) * smooth(i / steps)
            pos, quat = rotate_about(axis_point, Y_AXIS, theta, link6_k, quat_l)
            q, pe, _ = ex.ik(pos, quat, seed=seed)
            rows.append(q)
            seed = q
        ex.label = label
        done = ex.send(rows, [ex.h] * steps)
        commanded = target
        return done

    report("before opening")
    target = OPEN_ANGLE
    twist(target, 1.2, "open")
    ex.wait(0.2)
    for _ in range(3):
        error = OPEN_ANGLE - valve_angle()
        if abs(error) < 0.04:
            break
        target += error
        twist(target, 0.4, "open trim")
        ex.wait(0.2)
    report("opened")

    # -- right hand swirls while titrant drips; shut when the closing turn reaches the end point -
    ex.use("right")
    while not ex.done:
        p = process()
        during_close = p["inlet_flow_ml_s"] * (CLOSE_TIME * 0.5 + 0.3)
        if p["committed_ml"] + during_close >= TARGET_RATIO * p["equivalence_ml"]:
            break
        swirl()
    report("closing")
    ex.use("left")
    # Keep pinching after the close: slackening lets the wound-up fingertips spring the key
    # back open by about 0.1 rad. Turn just past the stop and hold there.
    twist(-0.02, CLOSE_TIME, "close")
    ex.wait(0.3)
    for _ in range(2):
        if valve_angle() <= 0.02:
            break
        twist(commanded - 0.03, 0.4, "close more")
        ex.wait(0.3)
    report("closed")

    # -- swirl until the indicator settles, then hold still under the tip ----------------------
    ex.use("right")
    for k in range(30):
        if ex.done or process()["quality"]["quality_ok"]:
            break
        swirl()
        if k % 3 == 2:
            report(f"mixing {k + 1}")
    report("settled")
    # Swirling lets the beaker creep in the hand; bring its mouth back under the tip for the hold.
    recentre_rim("right rim recentre")
    thumb_n, opposing_n = grip_forces("receiver", "right")
    log(
        f"  holding the beaker: thumb {thumb_n:.2f} N opposing {opposing_n:.2f} N, "
        f"swirl metric {ex.info['metrics'][0].get('swirl_rad_s', 0):.2f} rad/s, "
        f"valve {valve_angle():.3f} rad at {float(ex.entity('valve')['angular_velocity_rad_s']):.3f} rad/s"
    )

    def end_checks(label, frames=25):
        """Count the frames failing each end condition (all must hold together for the dwell)."""
        fails = dict(angle=0, speed=0, catching=0, held=0, flow=0)
        peak = 0.0
        for _ in range(frames):
            if ex.done:
                break
            ex.wait(1.0 / ex.control_hz)
            v = ex.entity("valve")
            arms = (ex.entity("receiver").get("arm_contact_force_n") or {}).values()
            grip = max(
                [0.0]
                + [
                    float(f)
                    for a in arms
                    if isinstance(a, dict)
                    for f in (
                        a.get("thumb_n", 0.0),
                        a.get("opposing_finger_n", 0.0),
                        *(a.get("finger_forces_n") or {}).values(),
                    )
                ]
            )
            speed = abs(float(v["angular_velocity_rad_s"]))
            peak = max(peak, speed)
            fails["angle"] += float(v["angle_rad"]) > 0.03
            fails["speed"] += speed >= 0.05
            fails["catching"] += ex.info["metrics"][0].get("catching", 0.0) < 1.0
            fails["held"] += grip <= 0.5
            fails["flow"] += process()["inlet_flow_ml_s"] != 0
        log(
            f"  {label}: valve {valve_angle():.3f} rad, peak speed {peak:.3f} rad/s, failing frames {fails}, "
            f"stable {ex.info['metrics'][0].get('stable_closed_s', 0):.2f} s"
        )
        return fails

    # The pinch was turned past the stop: the wound-up fingertips press the key into it and it
    # chatters, and slackening them there springs the key back open. Unwind until the key just
    # lifts off the stop, then let go; the key settles back on the stop and stays.
    ex.use("left")
    for _ in range(10):
        if ex.done or valve_angle() >= 0.006:
            break
        twist(commanded + 0.015, 0.2, "ease off the stop")
        ex.wait(0.2)
    log(f"  eased off: valve {valve_angle():.3f} rad, hand turn {commanded:.3f} rad")
    for gap in np.linspace(KEY_GAP - KEY_SQUEEZE, KEY_GAP + 0.012, 6)[1:]:
        ex.hand_to(key_hand(gap), 0.15)
    end_checks("key let go")
    while not ex.done:
        ex.wait(0.5)


def run_native_expert(_session, config):
    return run_scripted_expert(config, _titrate)
