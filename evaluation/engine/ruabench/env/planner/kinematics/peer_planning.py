"""Synchronized admission and measured pre-step guard for Panda arms."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from ruabench.core.state import grasping_arm_ids

_JOINT_ORDER_CACHE = {}
_TRAJ_ARRAY_CACHE = {}
_TRAJ_SPHERE_CACHE = {}
_CLEAR_CHUNK_SIZE = 64


def configure_panda_content(planner_python):
    if os.environ.get("RUABENCH_BOWL_MODEL_CONTENT"):
        return

    prefix = Path(planner_python).absolute().parent.parent
    content = next(
        (
            path
            for path in sorted(prefix.glob("lib/python*/site-packages/curobo/content"))
            if path.is_dir()
        ),
        None,
    )
    if content is None:
        # Overlay and editable installs can place cuRobo outside the planner prefix.
        probe = subprocess.run(
            [
                str(planner_python),
                "-c",
                "from pathlib import Path; import curobo; "
                "print(Path(curobo.__file__).resolve().parent / 'content')",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        content = Path(probe.stdout.strip().splitlines()[-1])
        if not content.is_dir():
            raise FileNotFoundError(f"cuRobo content directory does not exist: {content}")
    os.environ["RUABENCH_BOWL_MODEL_CONTENT"] = str(content)


def _quat_to_rot(quat):
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    n2 = w * w + x * x + y * y + z * z
    if n2 == 0.0:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n2
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def matrix(p, quat):
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = _quat_to_rot(quat)
    out[:3, 3] = p
    return out


def _joint_indices(robot_joint_names, target_joint_names):
    key = (tuple(robot_joint_names), tuple(target_joint_names))
    indices = _JOINT_ORDER_CACHE.get(key)
    if indices is None:
        indices = tuple(robot_joint_names.index(j) for j in target_joint_names)
        if len(_JOINT_ORDER_CACHE) > 64:
            _JOINT_ORDER_CACHE.clear()
        _JOINT_ORDER_CACHE[key] = indices
    return indices


def _trajectory_arrays(trajectory):
    tid = id(trajectory)
    cached = _TRAJ_ARRAY_CACHE.get(tid)
    if cached is not None and cached[0] is trajectory:
        return cached[1], cached[2]
    times_np = np.asarray(trajectory.times_s, dtype=np.float64)
    pos_np = np.asarray(trajectory.positions_rad, dtype=np.float64)
    if len(_TRAJ_ARRAY_CACHE) > 64:
        _TRAJ_ARRAY_CACHE.clear()
    _TRAJ_ARRAY_CACHE[tid] = (trajectory, times_np, pos_np)
    return times_np, pos_np


def future(motion, robot, now):
    indices = _joint_indices(robot["joint_names"], motion.robot.joint_names)
    jpos = robot["joint_pos"]
    q = np.array([jpos[i] for i in indices], dtype=np.float64)
    now_f = float(now)
    trajectory = motion.trajectory
    if motion.status == "executing" and trajectory is not None:
        start = float(motion.trajectory_start_s)
        traj_t, traj_q = _trajectory_arrays(trajectory)
        if start > now_f:
            prefix_t = [now_f, start]
            prefix_q = [q, q]
            last_t = start
        else:
            prefix_t = [now_f]
            prefix_q = [q]
            last_t = now_f
        # Trajectory times_s are strictly increasing; slice remaining knots directly.
        if len(traj_t):
            abs_t = start + traj_t
            idx = int(np.searchsorted(abs_t, last_t + 1e-9, side="right"))
            if idx < len(abs_t):
                # Filter any near-duplicate knot intervals <= 1e-9 s identically to the loop.
                rem_t = abs_t[idx:]
                rem_q = traj_q[idx:]
                if len(rem_t) > 1 and np.any(np.diff(rem_t) <= 1e-9):
                    t_list, q_list = list(prefix_t), list(prefix_q)
                    for tk, qk in zip(rem_t, rem_q):
                        if tk > t_list[-1] + 1e-9:
                            t_list.append(float(tk))
                            q_list.append(qk)
                    return np.asarray(t_list, dtype=np.float64), np.asarray(
                        q_list, dtype=np.float64
                    )
                out_t = np.concatenate((np.asarray(prefix_t, dtype=np.float64), rem_t))
                out_q = np.vstack((np.asarray(prefix_q, dtype=np.float64), rem_q))
                return out_t, out_q
        if len(prefix_t) == 1:
            return (
                np.array([now_f, now_f + 0.008], dtype=np.float64),
                np.vstack((q[None, :], traj_q[-1:])),
            )
        return np.asarray(prefix_t, dtype=np.float64), np.asarray(prefix_q, dtype=np.float64)
    return np.array([now_f], dtype=np.float64), q[None, :]


def interp(path, times):
    t, q = path
    if len(t) == 1:
        return np.repeat(q[:1], len(times), axis=0)
    return np.column_stack([np.interp(times, t, q[:, k]) for k in range(q.shape[1])])


class TimedArms:
    def __init__(self, slot):
        self.base = {}
        self._base_bytes = {}
        self.model_name = {}
        self.arm_ids = tuple(slot.motion.executors)
        for rid, motion in slot.motion.executors.items():
            base = motion.robot.description()["base_pose"]
            mat = np.ascontiguousarray(
                matrix(base["position_m"], base["orientation_wxyz"]), dtype=np.float64
            )
            self.base[rid] = mat
            self._base_bytes[rid] = mat.tobytes()
            self.model_name[rid] = getattr(motion.robot, "model", {}).get("name", "panda")
        self.key = None
        self.waiter = None
        self.deadline = None
        self.last_record = -1.0
        self.log = (
            Path(os.environ["RUABENCH_BOWL_AUDIT_DIR"])
            if "RUABENCH_BOWL_AUDIT_DIR" in os.environ
            else None
        )

    def _collision_module(self, rid):
        if self.model_name.get(rid) == "arx5":
            from ruabench.env.planner.kinematics import arx5_collision as arx5_collision_model

            return arx5_collision_model, 6, "link6", 0.044
        from ruabench.env.planner.kinematics import panda_collision as panda_collision_model

        return panda_collision_model, 7, "panda_hand", 0.04

    def write(self, name, record):
        if self.log is not None:
            with (self.log / name).open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")

    def cargo(self, motion, robot, entities):
        rid = motion.robot.robot_id
        payload = []
        r_tool = None
        p_tool = None
        for name, obj in entities.items():
            owners = grasping_arm_ids(obj)
            if rid not in owners:
                continue
            if len(owners) != 1:
                raise ValueError(f"two owners of {name}")
            if r_tool is None:
                r_tool = _quat_to_rot(robot["hand_quaternion"])
                p_tool = np.asarray(robot["hand_position"], dtype=np.float64)
            r_obj = _quat_to_rot(obj["orientation_wxyz"])
            p_obj = np.asarray(obj["position"], dtype=np.float64)
            # Exact SE(3) inverse: tool^-1 @ obj without 4x4 LU solve.
            rel_rot = r_tool.T @ r_obj
            rel_pos = r_tool.T @ (p_obj - p_tool)
            # Enclose the entire measured local collision bounds in one sphere.
            lo, hi = np.asarray(motion.scene.bounds[name], dtype=np.float64)
            center = rel_rot @ ((lo + hi) * 0.5) + rel_pos
            payload.append((name, center, float(np.linalg.norm(hi - lo) * 0.5)))
        return payload

    def spheres(self, rid, q, cargo):
        mod, _dof, hand_name, opening = self._collision_module(rid)
        fk = mod.transforms(q, self.base[rid], opening)
        body = mod.cover(fk)
        body[mod.FINGER_MASK, 3] += 0.020
        if not cargo:
            return body
        hand = fk[hand_name]
        h_rot, h_pos = hand[:3, :3], hand[:3, 3]
        extra = np.array(
            [[*(h_rot @ center + h_pos), radius] for _, center, radius in cargo],
            dtype=np.float64,
        )
        return np.vstack((body, extra))

    def _spheres_batch(self, rid, q_batch, cargo):
        mod, _dof, _hand_name, opening = self._collision_module(rid)
        link_rot, link_pos = mod.transforms_batch(q_batch, self.base[rid], opening)
        body = mod.cover_batch(link_rot, link_pos, pad_fingers_020=True)
        if not cargo:
            return body
        h_rot = link_rot[:, mod._HAND_LINK_IDX]
        h_pos = link_pos[:, mod._HAND_LINK_IDX]
        m_count = body.shape[0]
        extra = np.empty((m_count, len(cargo), 4), dtype=np.float64)
        for idx, (_, center, radius) in enumerate(cargo):
            extra[:, idx, :3] = h_rot @ np.asarray(center, dtype=np.float64) + h_pos
            extra[:, idx, 3] = radius
        return np.concatenate((body, extra), axis=1)

    def _cached_single_arm_tail(self, rid, times, q_arm, cargo):
        """Cache invariant FK body spheres and hand frames for stationary-peer checks."""
        mod, dof, _hand_name, opening = self._collision_module(rid)

        if len(times) <= 2:
            return None
        # Key by exact immutable tail joint knot buffer bytes plus arm base transform.
        tail_q = np.ascontiguousarray(q_arm[1:], dtype=np.float64)
        cache_key = (
            rid,
            self.model_name.get(rid, "panda"),
            self._base_bytes[rid],
            tail_q.shape,
            tail_q.tobytes(),
        )
        cached = _TRAJ_SPHERE_CACHE.get(cache_key)
        if cached is None:
            dq = np.vstack((tail_q[1:] - tail_q[:-1], np.zeros((1, dof), dtype=np.float64)))
            bounds = 1.6 * np.sum(np.abs(dq), axis=1)
            subs = np.maximum(1, np.ceil(bounds / 0.025).astype(np.int64))
            total = int(subs.sum())
            seg_local = np.repeat(np.arange(len(tail_q), dtype=np.int64), subs)
            starts = np.cumsum(subs) - subs
            j_idx = np.arange(total, dtype=np.float64) - np.repeat(starts, subs)
            frac = (j_idx / subs[seg_local])[:, None]
            q_sub = tail_q[seg_local] + dq[seg_local] * frac
            penalties = bounds[seg_local] / subs[seg_local]
            link_rot, link_pos = mod.transforms_batch(q_sub, self.base[rid], opening)
            body = mod.cover_batch(link_rot, link_pos, pad_fingers_020=True)
            h_rot = link_rot[:, mod._HAND_LINK_IDX].copy()
            h_pos = link_pos[:, mod._HAND_LINK_IDX].copy()
            if len(_TRAJ_SPHERE_CACHE) > 32:
                _TRAJ_SPHERE_CACHE.clear()
            cached = (body, h_rot, h_pos, seg_local + 1, penalties)
            _TRAJ_SPHERE_CACHE[cache_key] = cached
        body, h_rot, h_pos, seg_idx, penalties = cached
        if not cargo:
            return body, seg_idx, penalties
        m_count = body.shape[0]
        extra = np.empty((m_count, len(cargo), 4), dtype=np.float64)
        for idx, (_, center, radius) in enumerate(cargo):
            extra[:, idx, :3] = h_rot @ np.asarray(center, dtype=np.float64) + h_pos
            extra[:, idx, 3] = radius
        return np.concatenate((body, extra), axis=1), seg_idx, penalties

    @staticmethod
    def _bounding_spheres(spheres_batch):
        """Compute per-sample bounding sphere center (M, 3) and radius (M,) for exact culling."""
        centers = spheres_batch[:, :, :3].mean(axis=1)
        rel = spheres_batch[:, :, :3] - centers[:, None, :]
        dists = np.sqrt(np.einsum("msi,msi->ms", rel, rel)) + spheres_batch[:, :, 3]
        radii = np.max(dists, axis=1)
        return centers, radii

    @staticmethod
    def _scan_chunks(a_all, b_all, penalties, seg_idx, times, minimum=99.0):
        """Evaluate exact min pairwise sphere clearance using triangle-inequality culling + C cdist."""
        m_total = max(a_all.shape[0], b_all.shape[0])
        a_const = a_all.shape[0] == 1
        b_const = b_all.shape[0] == 1
        r_sum = a_all[0, :, None, 3] + b_all[0, None, :, 3]

        if a_const and b_const:
            min_pair = float(np.min(cdist(a_all[0, :, :3], b_all[0, :, :3]) - r_sum))
            gaps = min_pair - penalties
            below = np.flatnonzero(gaps < 0.040)
            if len(below):
                first = int(below[0])
                minimum = min(minimum, float(np.min(gaps[: first + 1])))
                return False, minimum, float(times[seg_idx[first]])
            return True, min(minimum, float(np.min(gaps))), None

        ca, ra = TimedArms._bounding_spheres(a_all)
        cb, rb = TimedArms._bounding_spheres(b_all)
        dc = ca - cb
        lb = np.sqrt(np.einsum("mi,mi->m", dc, dc)) - ra - rb - penalties - 1e-12

        a_xyz = a_all[:, :, :3]
        b_xyz = b_all[:, :, :3]

        if np.all(lb >= 0.040):
            # Guaranteed collision-free; seed minimum at argmin(lb) to cull distant samples.
            m0 = int(np.argmin(lb))
            ia0 = 0 if a_const else m0
            ib0 = 0 if b_const else m0
            best = min(
                minimum, float(np.min(cdist(a_xyz[ia0], b_xyz[ib0]) - r_sum) - penalties[m0])
            )
            for m in np.flatnonzero(lb < best):
                m_int = int(m)
                if m_int == m0 or lb[m_int] >= best:
                    continue
                ia = 0 if a_const else m_int
                ib = 0 if b_const else m_int
                g = float(np.min(cdist(a_xyz[ia], b_xyz[ib]) - r_sum) - penalties[m_int])
                if g < best:
                    best = g
            return True, best, None

        for m_int in range(m_total):
            thresh = 0.040 if minimum < 0.040 else minimum
            if lb[m_int] >= thresh and lb[m_int] >= 0.040:
                continue
            ia = 0 if a_const else m_int
            ib = 0 if b_const else m_int
            g = float(np.min(cdist(a_xyz[ia], b_xyz[ib]) - r_sum) - penalties[m_int])
            if g < minimum:
                minimum = g
            if g < 0.040:
                return False, minimum, float(times[seg_idx[m_int]])
        return True, minimum, None

    def clear(self, paths, cargo, end=None):
        times = np.unique(np.concatenate([p[0] for p in paths]))
        if end is not None:
            times = np.unique(np.append(times[times < end], end))
        t_len = len(times)
        if t_len == 0:
            return True, 99.0, None
        rid0, rid1 = self.arm_ids[0], self.arm_ids[1]
        stat0 = len(paths[0][0]) == 1
        stat1 = len(paths[1][0]) == 1
        q0 = np.repeat(paths[0][1][:1], t_len, axis=0) if stat0 else interp(paths[0], times)
        q1 = np.repeat(paths[1][1][:1], t_len, axis=0) if stat1 else interp(paths[1], times)

        # Fast cached path when one arm is stationary (waiter hold or idle peer) and end is None.
        if end is None and (stat0 ^ stat1) and t_len > 2:
            if stat0:
                s0_const = self._spheres_batch(rid0, q0[:1], cargo[0])
                dq1_0 = q1[1] - q1[0]
                b0 = 1.6 * float(np.sum(np.abs(dq1_0)))
                sub0 = max(1, int(np.ceil(b0 / 0.025)))
                frac0 = (np.arange(sub0, dtype=np.float64) / sub0)[:, None]
                s1_head = self._spheres_batch(rid1, q1[0] + dq1_0 * frac0, cargo[1])
                pen0 = np.full(sub0, b0 / sub0, dtype=np.float64)
                seg0 = np.zeros(sub0, dtype=np.int64)
                ok, minimum, hit = self._scan_chunks(s0_const, s1_head, pen0, seg0, times, 99.0)
                if not ok:
                    return False, minimum, hit
                s1_tail, seg_tail, pen_tail = self._cached_single_arm_tail(
                    rid1, times, q1, cargo[1]
                )
                return self._scan_chunks(s0_const, s1_tail, pen_tail, seg_tail, times, minimum)
            else:
                s1_const = self._spheres_batch(rid1, q1[:1], cargo[1])
                dq0_0 = q0[1] - q0[0]
                b0 = 1.6 * float(np.sum(np.abs(dq0_0)))
                sub0 = max(1, int(np.ceil(b0 / 0.025)))
                frac0 = (np.arange(sub0, dtype=np.float64) / sub0)[:, None]
                s0_head = self._spheres_batch(rid0, q0[0] + dq0_0 * frac0, cargo[0])
                pen0 = np.full(sub0, b0 / sub0, dtype=np.float64)
                seg0 = np.zeros(sub0, dtype=np.int64)
                ok, minimum, hit = self._scan_chunks(s0_head, s1_const, pen0, seg0, times, 99.0)
                if not ok:
                    return False, minimum, hit
                s0_tail, seg_tail, pen_tail = self._cached_single_arm_tail(
                    rid0, times, q0, cargo[0]
                )
                return self._scan_chunks(s0_tail, s1_const, pen_tail, seg_tail, times, minimum)

        dq0 = (
            np.zeros_like(q0)
            if stat0 or t_len == 1
            else np.vstack((q0[1:] - q0[:-1], np.zeros((1, 7), dtype=np.float64)))
        )
        dq1 = (
            np.zeros_like(q1)
            if stat1 or t_len == 1
            else np.vstack((q1[1:] - q1[:-1], np.zeros((1, 7), dtype=np.float64)))
        )
        bounds = 1.6 * (np.sum(np.abs(dq0), axis=1) + np.sum(np.abs(dq1), axis=1))
        subs = np.maximum(1, np.ceil(bounds / 0.025).astype(np.int64))
        total = int(subs.sum())
        seg_idx = np.repeat(np.arange(t_len, dtype=np.int64), subs)
        starts = np.cumsum(subs) - subs
        j_idx = np.arange(total, dtype=np.float64) - np.repeat(starts, subs)
        frac = (j_idx / subs[seg_idx])[:, None]
        penalties = bounds[seg_idx] / subs[seg_idx]

        # Stream FK + exact clearance in chunks of 192 samples so early trajectory conflicts
        # return immediately without evaluating downstream knots.
        minimum = 99.0
        s0_const = self._spheres_batch(rid0, q0[:1], cargo[0]) if stat0 else None
        s1_const = self._spheres_batch(rid1, q1[:1], cargo[1]) if stat1 else None
        step_block = 192
        for start in range(0, total, step_block):
            stop = min(total, start + step_block)
            sl = slice(start, stop)
            seg_sl = seg_idx[sl]
            frac_sl = frac[sl]
            a_blk = (
                s0_const
                if stat0
                else self._spheres_batch(rid0, q0[seg_sl] + dq0[seg_sl] * frac_sl, cargo[0])
            )
            b_blk = (
                s1_const
                if stat1
                else self._spheres_batch(rid1, q1[seg_sl] + dq1[seg_sl] * frac_sl, cargo[1])
            )
            ok, minimum, hit = self._scan_chunks(
                a_blk, b_blk, penalties[sl], seg_sl, times, minimum
            )
            if not ok:
                return False, minimum, hit
        return True, minimum, None

    def advance(self, slot, dt):
        state = slot.world_state
        now = state["sim_time_s"]
        motions = [slot.motion.executors[r] for r in self.arm_ids]
        robots = [state["robots"][r] for r in self.arm_ids]
        cargo = [self.cargo(m, r, state["entities"]) for m, r in zip(motions, robots)]
        paths = [future(m, r, now) for m, r in zip(motions, robots)]
        key = tuple(
            (m.sequence, m.status, id(m.trajectory), tuple(c[0] for c in carried))
            for m, carried in zip(motions, cargo)
        )
        full = self.key != key or self.waiter is not None
        if now - self.last_record >= 0.095 or full:
            self.last_record = now
            if self.log is not None:
                self.write(
                    "measured.jsonl",
                    dict(
                        t=now,
                        arms={
                            r: {
                                k: v[k]
                                for k in (
                                    "hand_position",
                                    "hand_quaternion",
                                    "finger_gap",
                                    "joint_pos",
                                )
                            }
                            for r, v in zip(self.arm_ids, robots)
                        },
                        bodies={
                            n: {
                                k: v.get(k)
                                for k in (
                                    "position",
                                    "orientation_wxyz",
                                    "velocity",
                                    "grasped_by",
                                    "contact_force_by_robot",
                                    "support_contact_n",
                                )
                            }
                            for n, v in state["entities"].items()
                            if n.startswith("part") or n == "carrier5"
                        },
                        jobs=slot.expert.jobs,
                        phase=slot.expert.phase,
                    ),
                )
        ok, gap, hit = self.clear(paths, cargo, None if full else now + dt)
        if ok:
            if self.waiter is not None and self.log is not None:
                self.write(
                    "coordination.jsonl", dict(t=now, resumed=self.arm_ids[self.waiter], gap_m=gap)
                )
            self.waiter = None
            self.key = key
            return
        if self.waiter is None:
            candidates = [
                k
                for k, m in enumerate(motions)
                if m.status == "executing" and m.trajectory_start_s >= now - dt * 1.01
            ]
            if candidates:
                self.waiter = max(candidates, key=lambda k: motions[k].trajectory_start_s)
                self.deadline = now + 2.0
        if self.waiter is not None and now < self.deadline:
            k = self.waiter
            fixed = list(paths)
            fixed[k] = (paths[k][0][:1], paths[k][1][:1])
            if self.clear(fixed, cargo)[0]:
                m = motions[k]
                m._hold()
                m.trajectory_start_s += dt
                if self.log is not None:
                    self.write(
                        "coordination.jsonl",
                        dict(
                            t=now,
                            yielding=self.arm_ids[k],
                            conflict_s=hit,
                            certified_gap_m=gap,
                            deadline_s=self.deadline,
                        ),
                    )
                return
        for m in motions:
            m._hold()
        if self.log is not None:
            self.write("coordination.jsonl", dict(t=now, stopped=True, gap_m=gap, conflict_s=hit))
        slot.expert.failure = f"measured synchronized clearance guard: {gap:.4f} m at {hit:.3f}s"
