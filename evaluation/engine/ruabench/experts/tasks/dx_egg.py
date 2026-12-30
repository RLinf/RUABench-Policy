"""Native expert for packing plain eggs and rejecting marked eggs."""

import math

import numpy as np

from ruabench.experts.tasks.dx_kinematics import q_axis, q_mul
from ruabench.experts.tasks.dx_motion import (
    DexterousMotion,
    opposition_hand,
    pinch_quat,
    run_scripted_expert,
    side_hand,
    slerp,
    smooth,
)

BREADTH = 0.043
OPEN = 0.024
SQUEEZE = 0.010
RELEASE = 0.010
# Pads close on the egg's centre line. The widest girth is 2.5 mm above that (toward the big
# end), so the fingers hold the egg from underneath and it cannot slide down out of the pinch
# without spreading them. Lower would put the fingertips on the cup's seat ring.
GRIP_HEIGHT = 0.0
LIFT = 0.09
# An egg that rose this much is in the hand even if the sagging arm lifted it short.
HELD_RISE = 0.025
# A seated egg's centre is only 3 mm above the cup rim and the fingertips reach below the pads,
# so the egg is let go this far above its seat and drops into the cup.
RELEASE_ABOVE = 0.008
# Tilt beyond this is turned back out before carrying or lowering; past the upper bound the
# wrist cannot follow and the egg goes back in its cup.
STRAIGHTEN_MIN = math.radians(3)
STRAIGHTEN_MAX = math.radians(50)
# Palm-down pick and pack headings the right arm reaches from every supply cup (offline IK,
# llk_egg_heading.py), as offsets from HEADING.
HEADING_SPAN = (math.radians(-30), math.radians(45))
# Mirrored from dexterous_props.SUPPLY_PITCH.
SUPPLY_PITCH = 0.06
HELD_TOLERANCE = 0.04
# Index and middle side by side on the girth (the default 19 mm spacing puts them on the flanks).
FINGER_SPACING = 0.015
# The compliant arm sags 5-18 mm under these poses; measured sag up to this much is corrected.
MAX_SAG = 0.025
# Grip heading from an offline IK search (llk_egg_reach.py).
HEADING = math.radians(-45)
# Human-style mid-air handover: right holds egg palm-down at -45 deg; left approaches horizontally
# from +Y (palm inward, index+middle cradling from underneath, thumb above -> 132 mm knuckle gap).
HANDOVER_POS = np.array([0.08, -0.06, 1.05])
HANDOVER_L_AXIS = np.array([0.4, 0.0, -0.92])
HANDOVER_L_PALM = np.array([-0.3, -0.95, 0.0])
LEFT_READY_POS = np.array([0.08, 0.10, 1.05])
LEFT_HO_OPEN = 0.075
LEFT_HO_CLOSED = 0.022
LEFT_HO_RELEASE = 0.072
# Mirrored from dexterous_props.egg_assets / dx_egg: seat height above a tray base and the carton
# tray height on its carrier.
SEAT = 0.039
CARTON_TRAY_Z = 0.020
CUP_XY = tuple((x, (k - 2) * 0.05) for k in range(5) for x in (-0.025, 0.025))
# Every other cup, so the fingers lowering an egg only ever pass diagonal neighbours (7 cm away).
CHECKER = tuple(i for i in range(len(CUP_XY)) if (i // 2 + i % 2) % 2 == 0)
# Cups are filled nearest this point first (beside the supply tray, upstream on the rail).
FILL_FROM = np.array([0.20, -0.30])
REJECT_DROP = 0.965
Z_AXIS = np.array([0.0, 0.0, 1.0])


def heading_vector(angle):
    return np.array([math.cos(angle), math.sin(angle), 0.0])


def _pack_eggs(env, bases):
    def log(text):
        print(text, flush=True)

    ex = DexterousMotion(env, bases, log=log)
    state = ex.state()
    eggs = sorted(k for k in state["entities"] if k.startswith("egg_"))
    labeled = set(state["egg"]["labeled"])
    tray = np.asarray(state["entities"]["supply_bin"]["position"], float)
    reject = np.asarray(state["entities"]["reject_bin"]["position"], float)

    def position(name):
        return np.asarray(ex.entity(name)["position"], float)

    def big_end(name):
        return np.asarray(ex.entity(name)["rotation"], float)[:, 2]

    def now():
        return float(ex.info["timestamps"]["episode_sim_time_s"][0])

    cells = {n: position(n)[:2].copy() for n in eggs}
    log(
        f"labeled {sorted(labeled)}; "
        + ", ".join(f"{n} at {cells[n].round(3).tolist()}" for n in eggs)
    )

    def grip_quat(axis, side=None):
        return pinch_quat(axis, side=ex.arm if side is None else side)

    def go(centre, quat, duration, label, far=False):
        target = ex.link6_for(centre, quat)
        if far:
            return ex.joint_move(target, quat, duration, label)
        return ex.move(target, quat, None, duration, label)

    def holding(name, pinch):
        return np.linalg.norm(position(name) - pinch) < HELD_TOLERANCE

    hands = {}

    def hand(quat, gap, side=None):
        arm_name = ex.arm if side is None else side
        key = (arm_name, tuple(np.round(quat, 4)), round(gap, 4))
        if key not in hands:
            chain = ex._chains.get(arm_name)
            if chain is None:
                prev = ex.arm
                ex.use(arm_name)
                chain = ex.chain
                ex.use(prev)
            hands[key] = side_hand(
                chain, quat, gap, spacing=FINGER_SPACING, far=("index", "middle"), log=log
            )
        return hands[key]

    def send_both(rq_rows, rh_rows, lq_rows, lh_rows, label=""):
        if ex.done:
            return True
        rq_rows, rh_rows = np.asarray(rq_rows, float), np.asarray(rh_rows, float)
        lq_rows, lh_rows = np.asarray(lq_rows, float), np.asarray(lh_rows, float)
        ex.label = label
        payload = {
            "arms": {
                "right": {"values": rq_rows[None], "hand_positions": rh_rows[None]},
                "left": {"values": lq_rows[None], "hand_positions": lh_rows[None]},
            }
        }
        ex.obs, _, terminated, truncated, ex.info = ex.env.chunk_step(payload)
        if ex.arm == "right":
            ex.q, ex.h = rq_rows[-1].copy(), rh_rows[-1].copy()
            ex.q_other, ex.h_other = lq_rows[-1].copy(), lh_rows[-1].copy()
        else:
            ex.q, ex.h = lq_rows[-1].copy(), lh_rows[-1].copy()
            ex.q_other, ex.h_other = rq_rows[-1].copy(), rh_rows[-1].copy()
        if terminated[0] or truncated[0]:
            ex.done = True
            log(
                f"[episode end] reason={ex.info['reason'][0]} success={bool(ex.info['success'][0])}"
            )
        return ex.done

    def dual_joint_move(r_pos, r_quat, r_hand, l_pos, l_quat, l_hand, duration, label):
        prev = ex.arm
        ex.use("right")
        rq0, rh0 = ex.q.copy(), ex.h.copy()
        rq1, rpe, _ = (
            (rq0, 0.0, 0.0)
            if r_pos is None
            else ex.ik(ex.link6_for(r_pos, r_quat), r_quat, seed=rq0)
        )
        rh1 = rh0 if r_hand is None else ex.chain.clamp_hand(r_hand)
        ex.use("left")
        lq0, lh0 = ex.q.copy(), ex.h.copy()
        lq1, lpe, _ = (
            (lq0, 0.0, 0.0)
            if l_pos is None
            else ex.ik(ex.link6_for(l_pos, l_quat), l_quat, seed=lq0)
        )
        lh1 = lh0 if l_hand is None else ex.chain.clamp_hand(l_hand)
        ex.use(prev)
        if rpe > 0.004 or lpe > 0.004:
            log(f"  [warn] {label}: dual IK residual R={rpe * 1000:.1f}mm L={lpe * 1000:.1f}mm")
        steps = max(1, int(round(duration * ex.control_hz)))
        a = np.array([smooth(i / steps) for i in range(1, steps + 1)])[:, None]
        return send_both(
            (1 - a) * rq0 + a * rq1,
            (1 - a) * rh0 + a * rh1,
            (1 - a) * lq0 + a * lq1,
            (1 - a) * lh0 + a * lh1,
            label=label,
        )

    # Precompute left-hand side-receiving handover pose and bring left arm to ready hover.
    ho_r_quat = grip_quat(heading_vector(HEADING), side="right")
    ho_l_quat = pinch_quat(HANDOVER_L_AXIS, HANDOVER_L_PALM, side="left")
    ex.use("left")
    left_chain = ex.chain
    ex.use("right")
    left_opp = {}

    def left_hand(gap):
        key = round(gap, 4)
        if key not in left_opp:
            left_opp[key] = opposition_hand(left_chain, key, far=("index", "middle"), log=log)
        return left_opp[key]

    left_open_h = left_hand(LEFT_HO_OPEN)
    dual_joint_move(None, None, None, LEFT_READY_POS, ho_l_quat, left_open_h, 1.0, "left ready")

    def sag(label):
        """Observed-minus-commanded fingertip offset once the arm has stopped trailing."""
        previous = None
        for _ in range(6):
            ex.wait(0.15)
            real = ex.tips_world().reshape(-1, 3) + ex.base
            pred = ex.predicted_tips()
            offset = np.mean([real[i] - pred[f] for i, f in ((0, "thumb"), (1, "index"))], axis=0)
            if previous is not None and np.linalg.norm(offset - previous) < 0.001:
                break
            previous = offset
        if np.linalg.norm(offset) > MAX_SAG:
            log(f"  [warn] {label}: sag {(offset * 1000).round(1).tolist()} mm too large, ignored")
            return np.zeros(3)
        return offset

    def roll(pinch, quat0, quat1, label, duration):
        """Turn the hand about the pinch point itself, so the held egg stays in place."""
        steps = max(1, int(round(duration * ex.control_hz)))
        rows, seed = [], ex.q
        for i in range(1, steps + 1):
            quat = slerp(quat0, quat1, smooth(i / steps))
            q, _, _ = ex.ik(ex.link6_for(pinch, quat), quat, seed=seed)
            rows.append(q)
            seed = q
        ex.label = label
        return ex.send(rows, [ex.h] * steps)

    def pick(name, axis, attempts=3):
        """Palm-down pinch on the egg's centre line; returns the lifted pinch point, or None."""
        quat = grip_quat(axis)
        far = True
        for attempt in range(attempts):
            start, up = position(name), big_end(name)[2]
            centre = start + [0, 0, GRIP_HEIGHT]
            ex.hand_to(hand(quat, BREADTH + OPEN), 0.3)
            # A joint-space approach can sag mid-way, so it ends high and the hand comes down
            # straight from there.
            go(
                centre + [0, 0, 0.15 if far else 0.08],
                quat,
                2.0 if far else 1.2,
                f"over {name}",
                far=far,
            )
            go(centre, quat, 1.2 if far else 0.9, f"down to {name}")
            centre = centre - sag(f"down to {name}")
            go(centre, quat, 0.3, "sag fix")
            for gap in np.linspace(BREADTH + OPEN, BREADTH - 2 * SQUEEZE, 6)[1:]:
                ex.hand_to(hand(quat, float(gap)), 0.1)
            ex.wait(0.2)
            contact = ex.contact_summary(name).get(name, {}).get("right", {})
            # Only the pads carry force sensors. With index and middle pressing and no thumb-pad
            # force the hand sits toward the thumb side; with nothing pressing it simply missed.
            if (
                contact.get("thumb_n", 0.0) < 0.5
                and contact.get("opposing_finger_n", 0.0) > 2.0
                and attempt == 0
            ):
                touching = {
                    k: round(v, 1)
                    for k, v in (contact.get("finger_forces_n") or {}).items()
                    if v > 0.2
                }
                log(
                    f"  [warn] {name}: thumb pad not on the egg (touching {touching}); shifting toward it"
                )
                ex.hand_to(hand(quat, BREADTH + OPEN), 0.3)
                shifted = centre + axis * 0.004
                go(shifted, quat, 0.3, "shift to thumb")
                for gap in np.linspace(BREADTH + OPEN, BREADTH - 2 * SQUEEZE, 6)[1:]:
                    ex.hand_to(hand(quat, float(gap)), 0.1)
                ex.wait(0.2)
                contact = ex.contact_summary(name).get(name, {}).get("right", {})
                centre = shifted
            lifted = centre + [0, 0, LIFT]
            go(lifted, quat, 0.7, f"lift {name}")
            rise = position(name)[2] - start[2]
            log(
                f"  pick {name} #{attempt + 1} at {start.round(3).tolist()} (big end z {up:.2f}): "
                f"thumb {contact.get('thumb_n', 0):.2f} N opposing {contact.get('opposing_finger_n', 0):.2f} N, "
                f"egg rose {rise * 1000:.0f} mm"
            )
            if rise > HELD_RISE:
                return lifted
            # Not lifted: the egg is still in its cup, so opening here drops nothing.
            ex.hand_to(hand(quat, BREADTH + OPEN), 0.3)
            far = False
        return None

    def release(quat, label):
        ex.hand_to(hand(quat, BREADTH + RELEASE), 0.3)
        ex.wait(0.15)
        link6, current = ex.link6_world()
        ex.move(link6 + [0, 0, 0.06], current, None, 0.6, label)

    def grip_axis(name):
        """Grip axis square to a leaning egg's lean: the fingers close on the girth either side
        of the lean instead of landing on the leaning top."""
        a = big_end(name)
        if math.hypot(a[0], a[1]) < math.sin(math.radians(15)):
            return heading_vector(HEADING)
        square = math.atan2(a[1], a[0]) + math.pi / 2
        off = min(
            (math.remainder(h - HEADING, 2 * math.pi) for h in (square, square + math.pi)), key=abs
        )
        return heading_vector(HEADING + min(max(off, HEADING_SPAN[0]), HEADING_SPAN[1]))

    def tilt(name):
        return math.acos(max(-1.0, min(1.0, float(big_end(name)[2]))))

    def straighten(name, pinch, quat, label):
        """Turn the hand about the pinch so the held egg's big end points straight up.

        The egg swings freely only about the grip axis; a lean along the grip axis turns with
        the hand, so one turn from the big end to vertical takes out both.
        """
        a, angle = big_end(name), tilt(name)
        if angle < STRAIGHTEN_MIN:
            return quat
        turn = np.cross(a, Z_AXIS)
        fixed = q_mul(q_axis(turn / np.linalg.norm(turn), angle), quat)
        roll(pinch, quat, fixed, label, duration=0.4 + angle)
        log(
            f"  [{now():.1f}s] straightened {name} from {math.degrees(angle):.0f} deg: now "
            f"{math.degrees(tilt(name)):.0f} deg, big end z {big_end(name)[2]:.2f}"
        )
        return fixed

    def set_down(name, pinch, quat, egg_target, duration, label):
        """Lower the held egg so its centre lands on ``egg_target`` (measured hold offset)."""
        offset = position(name) - pinch
        target = np.asarray(egg_target) - offset
        go(target + [0, 0, 0.04], quat, duration, f"{label} above")
        offset = position(name) - (target + [0, 0, 0.04])
        target = np.asarray(egg_target) - offset
        go(target, quat, 0.8, label)
        return target

    used = set()

    def cup_world(index, ahead_s):
        carton = ex.entity("carton")
        p = (
            np.asarray(carton["position"], float)
            + np.asarray(carton.get("velocity", (0, 0, 0)), float) * ahead_s
        )
        cx, cy = CUP_XY[index]
        return np.array([p[0] + cx, p[1] + cy, p[2] + CARTON_TRAY_Z + SEAT])

    def pack(name):
        home = position(name)
        axis = grip_axis(name)
        pinch = pick(name, axis)
        if pinch is None:
            return False
        quat = grip_quat(axis)
        angle = tilt(name)
        log(
            f"  [{now():.1f}s] lifted {name} (grip heading {math.degrees(math.atan2(axis[1], axis[0])):.0f} deg): "
            f"tilt {math.degrees(angle):.0f} deg"
        )
        if angle > STRAIGHTEN_MAX:
            log(f"  [fail] {name} hangs {math.degrees(angle):.0f} deg in the grip; setting it back")
            set_down(
                name,
                pinch,
                quat,
                [home[0], home[1], tray[2] + SEAT + RELEASE_ABOVE],
                1.0,
                f"set back {name}",
            )
            release(quat, f"leave {name}")
            return False
        quat = straighten(name, pinch, quat, f"straighten {name}")
        free = [i for i in CHECKER if i not in used] or [
            i for i in range(len(CUP_XY)) if i not in used
        ]
        # Aim where the cup will be after the carry (2.0 s) and the lowering (1.0 s).
        index = min(free, key=lambda i: np.linalg.norm(cup_world(i, 3.0)[:2] - FILL_FROM))
        used.add(index)
        offset = position(name) - pinch
        above = cup_world(index, 3.0) + [0, 0, 0.053] - offset
        go(above, quat, 2.0, f"carry {name} to cup {index}")
        if not holding(name, above + offset):
            log(f"  [fail] {name} dropped on the way to the carton")
            used.discard(index)
            return False
        log(f"  [{now():.1f}s] over cup {index}: tilt {math.degrees(tilt(name)):.0f} deg")
        quat = straighten(name, above, quat, f"straighten {name}")
        offset = position(name) - above
        target = cup_world(index, 1.0) + [0, 0, RELEASE_ABOVE] - offset
        go(target, quat, 1.0, f"lower {name}")
        miss = position(name)[:2] - cup_world(index, 0.0)[:2]
        if np.linalg.norm(miss) > 0.003:
            target = (
                target - [miss[0], miss[1], 0.0] + (cup_world(index, 0.4) - cup_world(index, 0.0))
            )
            go(target, quat, 0.4, f"centre {name}")
            miss = position(name)[:2] - cup_world(index, 0.0)[:2]
        log(
            f"  [{now():.1f}s] lowered {name}: off the cup by {(miss * 1000).round(1).tolist()} mm, "
            f"tilt {math.degrees(tilt(name)):.0f} deg"
        )
        # Open along the axis the fingers hold the egg on: side_hand levels its pinch axis in the
        # world, so a hand turned by straightening would ask the thumb for an unreachable pose.
        release(grip_quat(axis), f"leave {name} in cup {index}")
        log(
            f"  [{now():.1f}s] packed {name} into cup {index}: egg at {position(name).round(3).tolist()}, "
            f"big end z {big_end(name)[2]:.2f}"
        )
        return True

    cull_count = 0

    def cull(name):
        """Right arm picks the stickered egg and hands it off mid-air to the left arm (side-cradle),
        which carries it to reject_bin while the right arm returns to the supply tray."""
        nonlocal cull_count
        ex.use("right")
        axis = heading_vector(HEADING)
        pinch = pick(name, axis)
        if pinch is None:
            return False
        # Simultaneously carry the egg to HANDOVER_POS (keeping right palm-down -45 deg, zero wrist
        # twist!) while left arm moves to pre-handover (+12 cm in +Y) with fingers open.
        dual_joint_move(
            HANDOVER_POS,
            ho_r_quat,
            None,
            HANDOVER_POS + [0.0, 0.12, 0.0],
            ho_l_quat,
            left_open_h,
            1.2,
            f"handover approach {name}",
        )
        if ex.done:
            return True
        # Left arm slides horizontally in -Y onto the live measured egg centre (index+middle below,
        # thumb above -> 132 mm knuckle separation from right hand!). Step 14 mm deeper in -Y so
        # the egg sits squarely in the centre of Left's thumb/index/middle cradle rather than the tips.
        ex.use("left")
        egg_pos = position(name)
        centre_l = egg_pos + np.array([0.0, -0.014, 0.0])
        go(centre_l + [0.0, 0.10, 0.0], ho_l_quat, 0.25, f"left align {name}")
        go(centre_l, ho_l_quat, 0.55, f"left receive {name}")
        centre_l = centre_l - sag(f"left handover {name}")
        go(centre_l, ho_l_quat, 0.2, "left sag fix")
        # Close left cradling pinch while gently easing right pinch so peak force stays well < 50 N.
        r_ease = hand(ho_r_quat, BREADTH - 0.6 * SQUEEZE, side="right")
        gaps = np.linspace(LEFT_HO_OPEN, LEFT_HO_CLOSED, 6)[1:]
        for idx_g, gap in enumerate(gaps):
            l_step_h = left_hand(float(gap))
            r_step_h = r_ease if idx_g >= 3 else None
            dual_joint_move(None, None, r_step_h, None, None, l_step_h, 0.1, f"left pinch {name}")
        ex.wait(0.15)
        l_contact = ex.contact_summary(name).get(name, {}).get("left", {})
        log(
            f"  [{now():.1f}s] handover {name}: left thumb {l_contact.get('thumb_n', 0):.2f} N "
            f"opposing {l_contact.get('opposing_finger_n', 0):.2f} N"
        )
        # Right hand opens cleanly and lifts straight up clear of the egg before retreating.
        r_rel = hand(ho_r_quat, BREADTH + OPEN, side="right")
        dual_joint_move(None, None, r_rel, None, None, None, 0.25, f"right release {name}")
        dual_joint_move(
            HANDOVER_POS + [0.0, -0.03, 0.07],
            ho_r_quat,
            r_rel,
            None,
            None,
            None,
            0.3,
            f"right lift clear {name}",
        )
        # Simultaneously retreat right arm back over supply_bin while left arm carries the
        # stickered egg to a distinct side-by-side drop slot inside reject_bin so eggs settle cleanly.
        drop_slots = ((-0.022, -0.020), (0.022, 0.020), (-0.022, 0.020))
        dx_slot, dy_slot = drop_slots[cull_count % len(drop_slots)]
        cull_count += 1
        offset_l = position(name) - centre_l
        over_rej = np.array([reject[0] + dx_slot, reject[1] + dy_slot, 1.01]) - offset_l
        r_clear = np.array([tray[0], tray[1], 1.08])
        r_open = hand(ho_r_quat, BREADTH + OPEN, side="right")
        dual_joint_move(
            r_clear,
            ho_r_quat,
            r_open,
            over_rej,
            ho_l_quat,
            None,
            1.0,
            f"left carry {name} to reject",
        )
        ex.use("left")
        go(over_rej - [0.0, 0.0, 0.045], ho_l_quat, 0.4, f"left lower {name} into reject")
        ex.hand_to(left_hand(LEFT_HO_RELEASE), 0.25)
        ex.wait(0.15)
        go(LEFT_READY_POS, ho_l_quat, 0.55, f"left return ready after {name}", far=True)
        log(f"  [{now():.1f}s] culled {name} (bimanual): egg at {position(name).round(3).tolist()}")
        ex.use("right")
        return True

    # Work column by column from +x, each from its -y end: the index and middle close from
    # +x -y of an egg, so the eggs that would crowd them are already gone. Cups are ordered
    # by column and row from the tray centre (measured cup centres scatter by 1 mm).
    def column_row(n):
        return int(cells[n][0] > tray[0]), round(float(cells[n][1] - tray[1]) / SUPPLY_PITCH)

    for name in sorted(eggs, key=lambda n: (-column_row(n)[0], column_row(n)[1])):
        if ex.done:
            break
        if name in labeled:
            cull(name)
        else:
            pack(name)
    while not ex.done:
        ex.wait(0.5)


def run_native_expert(_session, config):
    return run_scripted_expert(config, _pack_eggs)
