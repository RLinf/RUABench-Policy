"""Motion and grip primitives shared by dexterous experts."""

import json
import math
import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ruabench.env.robot.config import arm_configs
from ruabench.experts.tasks.dx_kinematics import (
    HAND,
    SharpaKinematics,
    matrix_to_quat,
    quat_to_matrix,
)

FINGERS_ORDER = ("thumb", "index", "middle", "ring", "pinky")
FAR_OFFSET = {"index": 0.0, "middle": 0.019, "ring": 0.038}

TUCK = {
    "ring_MCP_FE": 1.45,
    "ring_PIP": 1.6,
    "ring_DIP": 1.2,
    "pinky_MCP_FE": 1.45,
    "pinky_PIP": 1.6,
    "pinky_DIP": 1.2,
    "pinky_CMC": 0.2,
}
# Thumb/index opposition from llk_opposition_search.py: pads face each other along AXIS
# (thumb on -AXIS) around MID, both in the link6 frame.
AXIS = np.array([0.041, -0.022, 0.017]) / np.linalg.norm([0.041, -0.022, 0.017])
MID = np.array([0.166, 0.03, -0.081])
PALM = np.array([0.0, 0.0, -1.0])
# The left hand is the right hand mirrored in link6 y (checked by FK, 0.0 mm).
MIRROR = np.array([1.0, -1.0, 1.0])


def pinch_geometry(side):
    """Opposition axis and pinch midpoint in the link6 frame of the ``side`` hand."""
    return (AXIS * MIRROR, MID * MIRROR) if side == "left" else (AXIS, MID)


def slerp(q0, q1, a):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(min(1.0, dot))
    return (math.sin((1 - a) * theta) * q0 + math.sin(a * theta) * q1) / math.sin(theta)


def smooth(a):
    return a * a * (3 - 2 * a)


SEED_THUMB = [1.6, 0.12, -0.4, 0.35, 0.0]
SEED_INDEX = [0.82, 0.17, 0.1, 0.4]


class DexterousMotion:
    def __init__(self, env, bases, arm="right", log=print):
        self.env, self.arm, self.log = env, arm, log
        self.other = "left" if arm == "right" else "right"
        self.chain = SharpaKinematics(arm)
        self.bases = {name: np.asarray(pos, dtype=float) for name, pos in bases.items()}
        self.base = self.bases[arm]
        self.obs, self.info = env.reset()
        self.control_hz = env.action_spec["control_hz"]
        self.q = self._proprio(arm, "joint_position")[:6]
        self.h = self.chain.clamp_hand(self._proprio(arm, "hand_joint_position"))
        self.q_other = self._proprio(self.other, "joint_position")[:6]
        self.h_other = self._proprio(self.other, "hand_joint_position")
        self.done = False
        self.label = ""
        self._chains = {arm: self.chain}

    def use(self, arm):
        """Drive ``arm`` with the motion primitives from now on; the other arm holds its joints."""
        if arm == self.arm:
            return
        self.arm, self.other = arm, self.arm
        self.q, self.q_other = self.q_other, self.q
        self.h, self.h_other = self.h_other, self.h
        if arm not in self._chains:
            self._chains[arm] = SharpaKinematics(arm)
        self.chain = self._chains[arm]
        self.base = self.bases[arm]
        self.h = self.chain.clamp_hand(self.h)

    def _proprio(self, arm, key):
        return np.asarray(self.obs["proprio"][arm][key][0], dtype=float)

    def state(self):
        return self.env.world_state()[0]

    def entity(self, name):
        return self.state()["entities"][name]

    def link6_world(self, q=None):
        T, _ = self.chain.link6(self.q if q is None else q)
        return T[:3, 3] + self.base, matrix_to_quat(T[:3, :3])

    def tips_world(self):
        """Fingertips from the latest observation (frame as reported by the env)."""
        return np.asarray(self.obs["proprio"][self.arm]["fingertip_positions"][0], dtype=float)

    def predicted_tips(self, link="elastomer", hand=None):
        """FK fingertip points in world for the commanded arm/hand."""
        T, _ = self.chain.link6(self.q)
        points = self.chain.hand_points(self.h if hand is None else hand, link=link)
        return {f: T[:3, :3] @ p + T[:3, 3] + self.base for f, p in points.items()}

    def tip_offset(self, fingers=("thumb", "index"), limit=0.006):
        """Mean observed-minus-commanded elastomer position in world (arm sag); hand must be free.

        A larger offset means the arm is still moving, not sagging, so it is ignored.
        """
        real = self.tips_world().reshape(-1, 3)
        pred = self.predicted_tips()
        offset = np.mean(
            [real[FINGERS_ORDER.index(f)] + self.base - pred[f] for f in fingers], axis=0
        )
        if np.linalg.norm(offset) > limit:
            self.log(
                f"  [warn] tip offset {(offset * 1000).round(1).tolist()} mm ignored (arm not settled)"
            )
            return np.zeros(3)
        return offset

    def contact_summary(self, name=None):
        entities = self.state()["entities"]
        rows = {}
        for key, entity in entities.items():
            if name is not None and key != name:
                continue
            forces = entity.get("arm_contact_force_n") or entity.get("contact_force_n")
            if forces:
                rows[key] = forces
        return rows

    def send(self, q_rows, h_rows, other_rows=None):
        if self.done:
            return True
        q_rows, h_rows = np.asarray(q_rows, float), np.asarray(h_rows, float)
        n = len(q_rows)
        other = (
            np.repeat(self.q_other[None], n, axis=0)
            if other_rows is None
            else np.asarray(other_rows, float)
        )
        payload = {
            "arms": {
                self.arm: {"values": q_rows[None], "hand_positions": h_rows[None]},
                self.other: {
                    "values": other[None],
                    "hand_positions": np.repeat(self.h_other[None, None], n, axis=1),
                },
            }
        }
        self.q_other = other[-1].copy()
        self.obs, _, terminated, truncated, self.info = self.env.chunk_step(payload)
        self.q, self.h = q_rows[-1].copy(), h_rows[-1].copy()
        reached = self._proprio(self.arm, "joint_position")[:6]
        lag = float(np.abs(reached - self.q).max())
        # A chunk cut short by the episode ending leaves the arm short of its last row.
        if lag > 0.05 and not (terminated[0] or truncated[0]):
            T, _ = self.chain.link6(reached)
            want, _ = self.chain.link6(self.q)
            self.log(
                f"  [track] {self.arm} {self.label}: arm lags {lag:.2f} rad (joint {int(np.abs(reached - self.q).argmax()) + 1}), "
                f"link6 off by {np.linalg.norm(T[:3, 3] - want[:3, 3]) * 1000:.0f} mm"
            )
        if terminated[0] or truncated[0]:
            self.done = True
            self.log(
                f"[episode end] reason={self.info['reason'][0]} success={bool(self.info['success'][0])}"
            )
        return self.done

    def ik(self, position_world, quat, seed=None, iterations=60):
        """Seeded IK; on a poor fit, fall back to multi-seed IK and keep the solution nearest the seed."""
        seed = self.q if seed is None else np.asarray(seed, float)
        target = np.asarray(position_world) - self.base
        q, pe, re = self.chain.ik(target, quat, seeds=[seed], iterations=iterations)
        if pe < 1.5e-3 and re < 0.02:
            return q, pe, re
        best = (q, pe, re, pe + 0.05 * re + 0.002 * float(np.linalg.norm(q - seed)))
        for start in self.chain.default_seeds() + [
            seed + np.random.default_rng(k).normal(0, 0.3, 6) for k in range(4)
        ]:
            cand, cpe, cre = self.chain.ik(target, quat, seeds=[start], iterations=200)
            score = cpe + 0.05 * cre + 0.002 * float(np.linalg.norm(cand - seed))
            if score < best[3]:
                best = (cand, cpe, cre, score)
        return best[0], best[1], best[2]

    def park_other(self, shoulder=0.6, duration=1.2):
        """Swing the idle arm outward about joint1 so it stays clear of the working arm."""
        self.label = "park other"
        sign = 1.0 if self.other == "left" else -1.0
        start = self.q_other.copy()
        goal = start.copy()
        goal[0] = float(np.clip(start[0] + sign * shoulder, -3.1, 3.1))
        steps = max(1, int(round(duration * self.control_hz)))
        rows = [
            (1 - smooth(i / steps)) * start + smooth(i / steps) * goal for i in range(1, steps + 1)
        ]
        return self.send([self.q] * steps, [self.h] * steps, other_rows=rows)

    def move(self, position_world, quat, hand=None, duration=1.0, label=""):
        """Straight-line link6 motion (smoothstep timing) with the hand blending to ``hand``."""
        self.label = label
        steps = max(1, int(round(duration * self.control_hz)))
        p0, q0 = self.link6_world()
        hand = self.h if hand is None else self.chain.clamp_hand(hand)
        q_rows, h_rows, seed, worst, jump = [], [], self.q, 0.0, 0.0
        for i in range(1, steps + 1):
            a = smooth(i / steps)
            p = (1 - a) * p0 + a * np.asarray(position_world, float)
            r = slerp(q0, quat, a)
            q, pe, re = self.ik(p, r, seed=seed)
            worst = max(worst, pe)
            jump = max(jump, float(np.abs(q - seed).max()))
            q_rows.append(q)
            h_rows.append((1 - a) * self.h + a * hand)
            seed = q
        if worst > 0.004:
            self.log(f"  [warn] {label}: IK residual {worst * 1000:.1f} mm")
        if jump > 0.3:
            self.log(f"  [warn] {label}: IK branch jump of {jump:.2f} rad between waypoints")
        return self.send(q_rows, h_rows)

    def joint_move(self, position_world, quat, duration=1.5, label=""):
        """Move link6 to a pose by interpolating joints, not the Cartesian path.

        Every joint turns in proportion, so a held object swings along a natural arc instead of
        the arm contorting to keep it on a straight line.
        """
        self.label = label
        goal, pe, _ = self.ik(position_world, quat, seed=self.q)
        if pe > 0.004:
            self.log(f"  [warn] {label}: IK residual {pe * 1000:.1f} mm")
        steps = max(1, int(round(duration * self.control_hz)))
        rows = [
            (1 - smooth(i / steps)) * self.q + smooth(i / steps) * goal for i in range(1, steps + 1)
        ]
        return self.send(rows, [self.h] * steps)

    def hand_to(self, hand, duration=0.5):
        steps = max(1, int(round(duration * self.control_hz)))
        hand = self.chain.clamp_hand(hand)
        rows = [
            (1 - smooth(i / steps)) * self.h + smooth(i / steps) * hand for i in range(1, steps + 1)
        ]
        return self.send([self.q] * steps, rows)

    def wait(self, duration):
        steps = max(1, int(round(duration * self.control_hz)))
        return self.send([self.q] * steps, [self.h] * steps)

    def link6_for(self, center_world, quat, pinch=None):
        """link6 position that puts the pinch midpoint (of the active hand) on ``center_world``."""
        pinch = pinch_geometry(self.arm)[1] if pinch is None else pinch
        return np.asarray(center_world, float) - quat_to_matrix(quat) @ pinch

    def opposition(self, gap, far=("index", "middle")):
        key = (self.arm, round(gap, 3), tuple(far))
        if not hasattr(self, "_hands"):
            self._hands = {}
        if key not in self._hands:
            self._hands[key] = opposition_hand(self.chain, key[1], far, log=self.log)
        return self._hands[key]


def pinch_quat(axis_world, palm_world=(0, 0, -1), side="right"):
    """Hand orientation mapping the opposition AXIS onto ``axis_world``, palm toward ``palm_world``."""
    axis_c, _ = pinch_geometry(side)

    def frame(a, n):
        a = np.asarray(a, float) / np.linalg.norm(a)
        n = np.asarray(n, float) - a * float(np.dot(n, a))
        n /= np.linalg.norm(n)
        return np.column_stack([a, n, np.cross(a, n)])

    return matrix_to_quat(frame(axis_world, palm_world) @ frame(axis_c, PALM).T)


def side_hand(chain, quat, gap, spacing=0.019, far=("index", "middle", "ring"), log=print):
    """Thumb on one face, ``far`` fingers in a row on the opposite face, centred on the thumb.

    The row runs world-horizontal across the opposition axis, so the far contacts straddle
    the thumb and resist rotation about the opposition axis (needed to roll a held card).
    """
    axis_c, mid_c = pinch_geometry(chain.side)
    R = quat_to_matrix(quat)
    up = R.T @ np.array([0.0, 0.0, 1.0])
    axis = axis_c - up * float(np.dot(axis_c, up))
    axis /= np.linalg.norm(axis)
    row = np.cross(up, axis)
    if (row[1] < 0) != (chain.side == "left"):
        row = -row
    slots = {"index": 1.0, "middle": 0.0, "ring": -1.0, "pinky": -2.0}
    centre = float(np.mean([slots[f] for f in far]))
    q = grasp_base()
    q[0:5] = SEED_THUMB
    for finger, start in (("index", 5), ("middle", 9), ("ring", 13)):
        if finger in far:
            q[start : start + 4] = SEED_INDEX
    report = []
    q, err, angle = chain.pad_ik("thumb", mid_c - axis * gap / 2, q, facing=axis, weight=0.02)
    report.append(("thumb", err, angle))
    for finger in far:
        target = mid_c + axis * gap / 2 + row * spacing * (slots[finger] - centre)
        q, err, angle = chain.pad_ik(finger, target, q, facing=-axis, weight=0.02)
        report.append((finger, err, angle))
    if max(e for _, e, _ in report) > 0.004:
        log(
            "  [warn] side hand gap %.0f mm: " % (gap * 1000)
            + " ".join(f"{f}:{e * 1000:.1f}mm/{a:.0f}deg" for f, e, a in report)
        )
    return q


def grasp_base():
    q = np.zeros(22)
    for name, value in {"thumb_CMC_FE": 1.1, "thumb_MCP_FE": 0.6, "thumb_IP": 0.8, **TUCK}.items():
        q[HAND.index(name)] = value
    for f in ("index", "middle"):
        q[HAND.index(f"{f}_MCP_FE")], q[HAND.index(f"{f}_PIP")], q[HAND.index(f"{f}_DIP")] = (
            0.4,
            0.8,
            0.6,
        )
    return q


def opposition_hand(chain, gap, far=("index", "middle"), log=print):
    """Hand joints putting the thumb pad ``gap`` from the ``far`` finger pads along AXIS."""
    q = grasp_base()
    q[0:5] = SEED_THUMB
    for finger, start in (("index", 5), ("middle", 9), ("ring", 13)):
        if finger in far:
            q[start : start + 4] = SEED_INDEX
    axis_c, mid_c = pinch_geometry(chain.side)
    lateral = np.array([0.0, -1.0, 0.0]) * (MIRROR if chain.side == "left" else 1.0)
    lateral -= axis_c * float(np.dot(lateral, axis_c))
    lateral /= np.linalg.norm(lateral)
    q, err, angle = chain.pad_ik("thumb", mid_c - axis_c * gap / 2, q, facing=axis_c, weight=0.02)
    report = [(err, angle)]
    for finger in far:
        q, err, angle = chain.pad_ik(
            finger,
            mid_c + axis_c * gap / 2 + lateral * FAR_OFFSET[finger],
            q,
            facing=-axis_c,
            weight=0.02,
        )
        report.append((err, angle))
    if max(e for e, _ in report) > 0.003:
        text = " ".join(f"{e * 1000:.1f}mm/{a:.0f}deg" for e, a in report)
        log(f"  [warn] opposition gap {gap * 1000:.0f} mm ({'+'.join(far)}): {text}")
    return q


def run_scripted_expert(config, script):
    from ruabench.runner.environment import RUABenchEnvironment

    # Submit manual chunks to an isolated SDK worker, as in the original expert.
    manual = replace(
        config,
        policy=OmegaConf.merge(config.policy, {"kind": "none"}),
        resolution_args=None,
    )
    previous = os.environ.get("RUABENCH_OFFLINE_EXPERT_STATE")
    os.environ["RUABENCH_OFFLINE_EXPERT_STATE"] = "1"
    try:
        env = RUABenchEnvironment(manual, action_mode="joint_abs")
    finally:
        if previous is None:
            os.environ.pop("RUABENCH_OFFLINE_EXPERT_STATE")
        else:
            os.environ["RUABENCH_OFFLINE_EXPERT_STATE"] = previous

    with closing(env):
        bases = {
            name: arm.position_m for name, arm in arm_configs(config.environment.robot).items()
        }
        script(env, bases)
    return json.loads((Path(config.run.output) / "result.json").read_text())
