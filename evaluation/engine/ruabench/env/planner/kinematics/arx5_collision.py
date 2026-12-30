"""CPU forward kinematics and collision sphere cover for the 6-DoF ARX5 arm."""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R


def _resolve_arx5_dir() -> Path:
    candidates = []
    if os.environ.get("RUABENCH_USD_ASSETS"):
        candidates.append(Path(os.environ["RUABENCH_USD_ASSETS"]) / "models/robots/arx5/v1")
    if os.environ.get("RUABENCH_PROJECT_ROOT"):
        candidates.append(Path(os.environ["RUABENCH_PROJECT_ROOT"]) / "assets/models/robots/arx5/v1")
    repo_root = Path(__file__).resolve().parents[4]
    candidates.append(repo_root / "assets/models/robots/arx5/v1")
    for cand in candidates:
        if (cand / "robot.urdf").is_file() and (cand / "curobo_compact.yml").is_file():
            return cand
    raise FileNotFoundError(f"Could not locate ARX5 URDF/curobo_compact.yml in {candidates}")


_ARX5_DIR = _resolve_arx5_dir()
model = yaml.safe_load((_ARX5_DIR / "curobo_compact.yml").read_text())["robot_cfg"]["kinematics"]
urdf = ET.parse(_ARX5_DIR / model["urdf_path"])

DOF = 6
HAND_LINK_NAME = "link6"

joints = []
labels = []
limits = []
for joint in urdf.findall("joint"):
    name = joint.get("name")
    child = joint.find("child").get("link")
    if child == "base_link":
        continue
    origin = joint.find("origin")
    mat = np.eye(4)
    if origin is not None:
        mat[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        mat[:3, :3] = R.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
    axis = joint.find("axis")
    axis = np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else np.zeros(3)
    kind = joint.get("type")
    if kind == "revolute":
        lim = joint.find("limit")
        limits.append([float(lim.get("lower")), float(lim.get("upper"))])
    joints.append((name, kind, joint.find("parent").get("link"), child, mat, axis))

lo, hi = np.array(limits).T
home = np.array([-2.84, 1.825, 1.743, -1.489, 0.0, -1.266], dtype=np.float64)

_raw_spheres = model["collision_spheres"]
spheres = {}
for link, rows in _raw_spheres.items():
    if link not in model["collision_link_names"] or not rows:
        continue
    spheres[link] = np.array(
        [[*s["center"], s["radius"]] for s in rows if s["radius"] > 0],
        dtype=np.float64,
    ).reshape(-1, 4)
    labels.extend([link] * len(spheres[link]))
labels = np.array(labels)

FINGER_MASK = np.isin(labels, ["link7", "link8"])

_LINK_INDEX = {"base_link": 0}
_COMPILED_JOINTS = []
for _name, _kind, _parent, _child, _mat, _axis in joints:
    if _parent not in _LINK_INDEX:
        continue
    _p_idx = _LINK_INDEX[_parent]
    _c_idx = _LINK_INDEX.setdefault(_child, len(_LINK_INDEX))
    _q_idx = int(_name.replace("joint", "")) - 1 if _kind == "revolute" else -1
    _ax = np.asarray(_axis, dtype=np.float64)
    _ax_norm = float(np.linalg.norm(_ax))
    _unit_ax = _ax / _ax_norm if _ax_norm > 0.0 else _ax
    _is_z = bool(
        _kind == "revolute"
        and abs(_ax[0]) < 1e-12
        and abs(_ax[1]) < 1e-12
        and abs(_ax[2] - 1.0) < 1e-12
    )
    _kx, _ky, _kz = _unit_ax
    _K = np.array(
        [[0.0, -_kz, _ky], [_kz, 0.0, -_kx], [-_ky, _kx, 0.0]],
        dtype=np.float64,
    )
    _KKT = np.outer(_unit_ax, _unit_ax)
    _COMPILED_JOINTS.append(
        (
            _kind,
            _p_idx,
            _c_idx,
            _child,
            _q_idx,
            np.ascontiguousarray(_mat, dtype=np.float64),
            np.ascontiguousarray(_mat[:3, :3], dtype=np.float64),
            np.ascontiguousarray(_mat[:3, 3], dtype=np.float64),
            _ax,
            _ax_norm,
            _is_z,
            _K,
            _KKT,
        )
    )

_NUM_LINKS = len(_LINK_INDEX)
_HAND_LINK_IDX = _LINK_INDEX[HAND_LINK_NAME]
_SPHERE_LINK_INDICES = []
_SPHERE_CENTERS_LIST = []
_SPHERE_RADII_LIST = []
for _link, _ar in spheres.items():
    if len(_ar):
        _SPHERE_LINK_INDICES.extend([_LINK_INDEX[_link]] * len(_ar))
        _SPHERE_CENTERS_LIST.append(_ar[:, :3])
        _SPHERE_RADII_LIST.append(_ar[:, 3])

_SPHERE_LINK_IDX = np.asarray(_SPHERE_LINK_INDICES, dtype=np.intp)
_SPHERE_CENTERS = (
    np.ascontiguousarray(np.vstack(_SPHERE_CENTERS_LIST), dtype=np.float64)
    if _SPHERE_CENTERS_LIST
    else np.empty((0, 3), dtype=np.float64)
)
_SPHERE_RADII = (
    np.ascontiguousarray(np.concatenate(_SPHERE_RADII_LIST), dtype=np.float64)
    if _SPHERE_RADII_LIST
    else np.empty((0,), dtype=np.float64)
)
_SPHERE_RADII_PAD_020 = _SPHERE_RADII + np.where(FINGER_MASK, 0.020, 0.0)


def transforms(q, base, opening=0.044):
    frames = [None] * _NUM_LINKS
    base_arr = np.asarray(base, dtype=np.float64)
    frames[0] = base_arr
    out = {"base_link": base_arr}
    half_open = 0.5 * float(opening)
    for (
        kind,
        p_idx,
        c_idx,
        child,
        q_idx,
        _m4,
        m_rot,
        m_pos,
        axis,
        ax_norm,
        is_z,
        K,
        KKT,
    ) in _COMPILED_JOINTS:
        parent_mat = frames[p_idx]
        p_rot = parent_mat[:3, :3]
        loc = np.eye(4, dtype=np.float64)
        loc_rot = p_rot @ m_rot
        loc[:3, 3] = p_rot @ m_pos + parent_mat[:3, 3]
        if kind == "revolute":
            angle = float(q[q_idx])
            if is_z:
                c = np.cos(angle)
                s = np.sin(angle)
                r00, r01 = loc_rot[0, 0], loc_rot[0, 1]
                r10, r11 = loc_rot[1, 0], loc_rot[1, 1]
                r20, r21 = loc_rot[2, 0], loc_rot[2, 1]
                loc_rot = loc_rot.copy()
                loc_rot[0, 0] = r00 * c + r01 * s
                loc_rot[0, 1] = -r00 * s + r01 * c
                loc_rot[1, 0] = r10 * c + r11 * s
                loc_rot[1, 1] = -r10 * s + r11 * c
                loc_rot[2, 0] = r20 * c + r21 * s
                loc_rot[2, 1] = -r20 * s + r21 * c
            elif ax_norm > 0.0:
                theta = angle * ax_norm
                c = np.cos(theta)
                s = np.sin(theta)
                rot = c * np.eye(3) + s * K + (1.0 - c) * KKT
                loc_rot = loc_rot @ rot
        elif kind == "prismatic":
            loc[:3, 3] += loc_rot @ (axis * half_open)
        loc[:3, :3] = loc_rot
        frames[c_idx] = loc
        out[child] = loc
    return out


def cover(t):
    if len(_SPHERE_RADII) == 0:
        return np.empty((0, 4), dtype=np.float64)
    return np.concatenate(
        [
            np.column_stack((ar[:, :3] @ t[link][:3, :3].T + t[link][:3, 3], ar[:, 3]))
            for link, ar in spheres.items()
            if len(ar)
        ]
    )


def transforms_batch(q_batch, base, opening=0.044):
    """Vectorized forward kinematics over (M, 6) joint configurations."""
    q_arr = np.asarray(q_batch, dtype=np.float64).reshape(-1, DOF)
    m_count = q_arr.shape[0]
    base_arr = np.asarray(base, dtype=np.float64)
    link_rot = np.empty((m_count, _NUM_LINKS, 3, 3), dtype=np.float64)
    link_pos = np.empty((m_count, _NUM_LINKS, 3), dtype=np.float64)
    link_rot[:, 0] = base_arr[:3, :3]
    link_pos[:, 0] = base_arr[:3, 3]
    half_open = 0.5 * float(opening)
    eye3 = np.eye(3, dtype=np.float64)
    for (
        kind,
        p_idx,
        c_idx,
        _child,
        q_idx,
        _m4,
        m_rot,
        m_pos,
        axis,
        ax_norm,
        is_z,
        K,
        KKT,
    ) in _COMPILED_JOINTS:
        p_rot = link_rot[:, p_idx]
        loc_rot = p_rot @ m_rot
        loc_pos = p_rot @ m_pos + link_pos[:, p_idx]
        if kind == "revolute":
            angles = q_arr[:, q_idx]
            if is_z:
                c = np.cos(angles)
                s = np.sin(angles)
                out_rot = loc_rot.copy()
                out_rot[:, :, 0] = loc_rot[:, :, 0] * c[:, None] + loc_rot[:, :, 1] * s[:, None]
                out_rot[:, :, 1] = -loc_rot[:, :, 0] * s[:, None] + loc_rot[:, :, 1] * c[:, None]
                loc_rot = out_rot
            elif ax_norm > 0.0:
                theta = angles * ax_norm
                c = np.cos(theta)[:, None, None]
                s = np.sin(theta)[:, None, None]
                rot = c * eye3 + s * K + (1.0 - c) * KKT
                loc_rot = loc_rot @ rot
        elif kind == "prismatic":
            loc_pos = loc_pos + loc_rot @ (axis * half_open)
        link_rot[:, c_idx] = loc_rot
        link_pos[:, c_idx] = loc_pos
    return link_rot, link_pos


def cover_batch(link_rot, link_pos, *, pad_fingers_020=False):
    """Vectorized body collision spheres (M, S, 4) from transforms_batch outputs."""
    m_count = link_rot.shape[0]
    s_count = len(_SPHERE_RADII)
    out = np.empty((m_count, s_count, 4), dtype=np.float64)
    if s_count == 0:
        return out
    s_rot = link_rot[:, _SPHERE_LINK_IDX]
    s_pos = link_pos[:, _SPHERE_LINK_IDX]
    out[:, :, :3] = np.einsum("msij,sj->msi", s_rot, _SPHERE_CENTERS) + s_pos
    out[:, :, 3] = _SPHERE_RADII_PAD_020 if pad_fingers_020 else _SPHERE_RADII
    return out
