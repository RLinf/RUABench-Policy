"""Robot state reads, tactile sampling, and hand geometry."""

import math


def bind_facade(module):
    """Read replaceable facade bindings at call time without importing the facade."""
    global _facade
    _facade = module


class RobotStateReads:
    def read_substep_hand_pose(self):
        """Read current hand world position and wxyz quaternion at substep cadence."""
        body = self.articulation
        if body is None:
            return None
        data = body.data
        if body.device == "cpu":
            sim_view = getattr(data, "_physics_sim_view", None)
            if sim_view is not None:
                sim_view.update_articulations_kinematic()
            poses = body.root_physx_view.get_link_transforms()
            row = poses[self.env_index, self.hand_id].tolist()
            return (float(row[0]), float(row[1]), float(row[2])), (
                float(row[6]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
        body.update(0.0)
        pos = data.body_pos_w[self.env_index, self.hand_id].cpu().tolist()
        quat = data.body_quat_w[self.env_index, self.hand_id].cpu().tolist()
        return (float(pos[0]), float(pos[1]), float(pos[2])), (
            float(quat[0]),
            float(quat[1]),
            float(quat[2]),
            float(quat[3]),
        )

    def attach_tactile_sensor(self, sensor, *, env_index=0):
        self._tactile_sensor = sensor
        self._tactile_env_index = int(env_index)
        self._tactile_link_map = None
        self._tactile_latest_w = {}
        self.reset_tactile_peaks()
        self.set_tactile_stopped_fingers(())

    def reset_tactile_peaks(self):
        self._tactile_link_peaks = {ln: 0.0 for ln in self.finger_links}
        groups = self.contact_link_groups or {}
        self._tactile_group_peaks = {groups.get(ln, ln): 0.0 for ln in self.finger_links}
        self._tactile_peak_total = 0.0

    def set_tactile_stopped_fingers(self, digits):
        self._tactile_stopped_fingers = sorted(set(digits))

    def _resolve_tactile_link_map(self):
        if self._tactile_link_map is not None:
            return self._tactile_link_map
        sensor = self._tactile_sensor
        if sensor is None:
            return ()
        body_names = getattr(sensor, "body_names", None)
        if not body_names:
            return ()
        by_path_tail = {
            self.profile.body_paths[ln].rsplit("/", 1)[-1]: ln for ln in self.finger_links
        }
        mapping = []
        for idx, bname in enumerate(body_names):
            tail = str(bname).rsplit("/", 1)[-1]
            ln = by_path_tail.get(tail)
            if ln is not None:
                mapping.append((idx, ln))
        self._tactile_link_map = tuple(mapping)
        return self._tactile_link_map

    def _read_tactile_forces_w(self):
        sensor = self._tactile_sensor
        if sensor is None:
            return {}
        view = getattr(sensor, "contact_physx_view", None)
        if view is None:
            return {}
        mapping = self._resolve_tactile_link_map()
        if not mapping:
            return {}
        filter_count = getattr(view, "filter_count", 0) or 0
        if (
            sensor.device == "cpu"
            and sensor.cfg.history_length == 0
            and sensor.cfg.update_period == 0
        ):
            dt = sensor._sim_physics_dt
            rows = view.get_net_contact_forces(dt=dt).view(-1, sensor.num_bodies, 3)
            env_row = rows[self._tactile_env_index].numpy()
            if filter_count > 0:
                mat = view.get_contact_force_matrix(dt=dt).view(
                    -1, sensor.num_bodies, filter_count, 3
                )
                self_sum = mat[self._tactile_env_index].numpy().sum(axis=1)
                env_row = env_row + self._tactile_self_sign * self_sum
        else:
            env_row = sensor.data.net_forces_w[self._tactile_env_index].cpu().numpy()
            if filter_count > 0 and getattr(sensor.data, "force_matrix_w", None) is not None:
                self_sum = (
                    sensor.data.force_matrix_w[self._tactile_env_index].cpu().numpy().sum(axis=1)
                )
                env_row = env_row + self._tactile_self_sign * self_sum
        result = {}
        for idx, ln in mapping:
            fx = float(env_row[idx][0])
            fy = float(env_row[idx][1])
            fz = float(env_row[idx][2])
            if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
                fx = fy = fz = 0.0
            elif fx * fx + fy * fy + fz * fz < 1e-8:
                # Zero out sub-0.0001 N float32 cancellation dust from self-collision subtraction.
                fx = fy = fz = 0.0
            result[ln] = (fx, fy, fz)
        return result

    def external_group_forces_n(self, *, refresh=True):
        if self._tactile_sensor is None:
            return {}
        forces_w = (
            self._read_tactile_forces_w()
            if (refresh or not self._tactile_latest_w)
            else self._tactile_latest_w
        )
        groups = self.contact_link_groups or {}
        group_n = {groups.get(ln, ln): 0.0 for ln in self.finger_links}
        for ln, vec in forces_w.items():
            mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
            if not math.isfinite(mag):
                mag = 0.0
            g = groups.get(ln, ln)
            group_n[g] = group_n.get(g, 0.0) + mag
        return group_n

    def record_tactile_step(self):
        if self._tactile_sensor is None:
            return
        forces_w = self._read_tactile_forces_w()
        self._tactile_latest_w = forces_w
        if not forces_w:
            return
        groups = self.contact_link_groups or {}
        group_n = {groups.get(ln, ln): 0.0 for ln in self.finger_links}
        total_n = 0.0
        for ln, vec in forces_w.items():
            mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
            if not math.isfinite(mag):
                mag = 0.0
            total_n += mag
            if mag > self._tactile_link_peaks.get(ln, 0.0):
                self._tactile_link_peaks[ln] = mag
            g = groups.get(ln, ln)
            group_n[g] = group_n.get(g, 0.0) + mag
        if total_n > self._tactile_peak_total:
            self._tactile_peak_total = total_n
        for g, val in group_n.items():
            if val > self._tactile_group_peaks.get(g, 0.0):
                self._tactile_group_peaks[g] = val

    def tactile_state(self, *, frame_quat_wxyz=None, frame_name="palm"):
        forces_w = self._tactile_latest_w or self._read_tactile_forces_w()
        groups = self.contact_link_groups or {}
        group_order = list(dict.fromkeys(groups.get(ln, ln) for ln in self.finger_links))
        group_n = {g: 0.0 for g in group_order}
        group_vec_w = {g: [0.0, 0.0, 0.0] for g in group_order}
        link_n = {}
        total_n = 0.0
        for ln in self.finger_links:
            vec = forces_w.get(ln, (0.0, 0.0, 0.0))
            mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
            if not math.isfinite(mag):
                mag = 0.0
                vec = (0.0, 0.0, 0.0)
            link_n[ln] = mag
            total_n += mag
            g = groups.get(ln, ln)
            group_n[g] += mag
            group_vec_w[g][0] += vec[0]
            group_vec_w[g][1] += vec[1]
            group_vec_w[g][2] += vec[2]
        thresh = _facade.TACTILE_CONTACT_THRESHOLD_N
        by_finger = {}
        for g in group_order:
            vec_local = (
                _facade._rotate_vec_by_quat_inv(group_vec_w[g], frame_quat_wxyz)
                if frame_quat_wxyz is not None
                else list(group_vec_w[g])
            )
            cur = group_n[g]
            peak = max(cur, self._tactile_group_peaks.get(g, 0.0))
            by_finger[g] = {
                "in_contact": bool(cur >= thresh),
                "force_n": round(cur, 3),
                "peak_force_n": round(peak, 3),
                "force_local_n": [round(c, 3) for c in vec_local],
            }
        peak_total = max(total_n, self._tactile_peak_total)
        return {
            "frame": frame_name,
            "contact_threshold_n": thresh,
            "in_contact": bool(total_n >= thresh),
            "total_force_n": round(total_n, 3),
            "peak_total_force_n": round(peak_total, 3),
            "active_fingers": [g for g in group_order if group_n[g] >= thresh],
            "peak_active_fingers": [
                g
                for g in group_order
                if max(group_n[g], self._tactile_group_peaks.get(g, 0.0)) >= thresh
            ],
            "by_finger": by_finger,
            "by_link_n": {ln: round(v, 3) for ln, v in link_n.items() if v >= thresh},
            "peak_by_link_n": {
                ln: round(max(link_n.get(ln, 0.0), self._tactile_link_peaks.get(ln, 0.0)), 3)
                for ln in self.finger_links
                if max(link_n.get(ln, 0.0), self._tactile_link_peaks.get(ln, 0.0)) >= thresh
            },
            **(
                {"stopped_fingers": list(self._tactile_stopped_fingers)}
                if self._tactile_stopped_fingers
                else {}
            ),
        }

    def get_state(self):
        if self.articulation is None:
            return {}
        if not self.supports_gripper_width:
            return self._dexterous_state()
        data = self.articulation.data
        cache = getattr(self.articulation, "_ruabench_state_cache", None)
        if cache is None:
            kin_updated = False
            if self.articulation.device == "cpu":
                cache, kin_updated = _facade.RobotManager._shared_robot_rows(
                    self.articulation,
                    self.hand_id,
                    self.left_finger_id,
                    self.right_finger_id,
                    return_kinematics_updated=True,
                )
                at_np = data.applied_torque.numpy()
                if at_np.shape[0] == 1:
                    at_r0 = at_np[0]
                    efforts = [[float(at_r0[fi]) for fi in self.finger_ids]]
                else:
                    efforts = at_np[:, list(self.finger_ids)].tolist()
            else:
                cache = (
                    (
                        data.body_pos_w[:, self.hand_id].cpu().tolist(),
                        data.body_pos_w[:, self.left_finger_id].cpu().tolist(),
                        data.body_pos_w[:, self.right_finger_id].cpu().tolist(),
                    ),
                    data.body_quat_w[:, self.hand_id].cpu().tolist(),
                    data.joint_pos.cpu().tolist(),
                )
                efforts = data.applied_torque[:, list(self.finger_ids)].cpu().tolist()
            cache = (*cache, efforts)
            self.articulation._ruabench_state_cache = cache
            if kin_updated:
                data._physics_sim_view._ruabench_kinematics_token = (self.articulation, cache)
        env = self.env_index
        hand, left, right = cache[0][0][env], cache[0][1][env], cache[0][2][env]
        joints = cache[2][env]
        jn_l = self.__dict__.get("_jnames_list")
        if jn_l is None:
            jn_l = self._jnames_list = list(self.joint_names)
        fids = self.finger_ids
        fgap = (
            joints[fids[0]] + joints[fids[1]]
            if len(fids) == 2
            else sum(joints[index] for index in fids)
        )
        return {
            "robot_id": self.robot_id,
            "joint_names": jn_l.copy(),
            "tool_frame": self.tool_frame,
            "finger_links": self.finger_links,
            "gripper_max_width_m": self.gripper_max_width_m,
            "gripper_mode": self.gripper_mode,
            "gripper_step_m": self.gripper_step_m,
            "hand_position": (hand[0], hand[1], hand[2]),
            "hand_quaternion": list(cache[1][env]),
            "finger_mid_position": (
                (left[0] + right[0]) * 0.5,
                (left[1] + right[1]) * 0.5,
                (left[2] + right[2]) * 0.5,
            ),
            "left_finger_position": list(left),
            "right_finger_position": list(right),
            "joint_pos": list(joints),
            "finger_gap": fgap,
            "gripper_closing_effort_n": self.gripper_closing_effort_n,
            "finger_applied_effort_n": list(cache[3][env]),
            **(
                {
                    "tactile": self.tactile_state(
                        frame_quat_wxyz=list(cache[1][env]), frame_name="hand"
                    )
                }
                if self._tactile_sensor is not None
                else {}
            ),
        }

    def _dexterous_state(self):
        data = self.articulation.data
        palm_id = getattr(self, "_dex_palm_id", False)
        if palm_id is False:
            palm_frame = self.model.get("palm_frame") if self.model else None
            palm_id = self.articulation.body_names.index(palm_frame) if palm_frame else None
            self._dex_palm_id = palm_id
        cache = getattr(self.articulation, "_ruabench_state_cache", None)
        if cache is None:
            kin_updated = False
            h_slice = getattr(self, "_hand_slice", None)
            if h_slice is None:
                h_slice = list(self.hand_ids)
            if self.articulation.device == "cpu":
                sim_view = data._physics_sim_view
                token = getattr(sim_view, "_ruabench_kinematics_token", None)
                if token is None or getattr(token[0], "_ruabench_state_cache", None) is not token[1]:
                    sim_view.update_articulations_kinematic()
                    kin_updated = True
                poses = self.articulation.root_physx_view.get_link_transforms()
                self.articulation._ruabench_link_transforms = poses
                p_np = poses.numpy()
                if palm_id is not None:
                    sel = p_np[:, [self.hand_id, palm_id]].tolist()
                    hand_pos = [row[0][:3] for row in sel]
                    hand_quat = [[row[0][6], row[0][3], row[0][4], row[0][5]] for row in sel]
                    palm_pos = [row[1][:3] for row in sel]
                    palm_quat = [[row[1][6], row[1][3], row[1][4], row[1][5]] for row in sel]
                else:
                    sel = p_np[:, self.hand_id].tolist()
                    hand_pos = [row[:3] for row in sel]
                    hand_quat = [[row[6], row[3], row[4], row[5]] for row in sel]
                    palm_pos = None
                    palm_quat = None
                joints_all = data.joint_pos.numpy().tolist()
                hand_efforts = data.applied_torque.numpy()[:, h_slice].tolist()
                cache = (
                    (hand_pos, palm_pos, palm_quat),
                    hand_quat,
                    joints_all,
                    hand_efforts,
                    True,
                )
            else:
                hand_pos = data.body_pos_w[:, self.hand_id].cpu().tolist()
                hand_quat = data.body_quat_w[:, self.hand_id].cpu().tolist()
                if palm_id is not None:
                    palm_pos = data.body_pos_w[:, palm_id].cpu().tolist()
                    palm_quat = data.body_quat_w[:, palm_id].cpu().tolist()
                else:
                    palm_pos = None
                    palm_quat = None
                joints_all = data.joint_pos.cpu().tolist()
                hand_efforts = data.applied_torque[:, h_slice].cpu().tolist()
                cache = (
                    (hand_pos, palm_pos, palm_quat),
                    hand_quat,
                    joints_all,
                    hand_efforts,
                    True,
                )
            self.articulation._ruabench_state_cache = cache
            if kin_updated:
                data._physics_sim_view._ruabench_kinematics_token = (self.articulation, cache)
        env = self.env_index
        joints = cache[2][env]
        h_slice = getattr(self, "_contiguous_hand_slice", None)
        hand_joint_pos = (
            joints[h_slice] if h_slice is not None else [joints[i] for i in self.hand_ids]
        )
        if len(cache) >= 5 and cache[4] is True:
            hand_pos_env = cache[0][0][env]
            palm_pos_all, palm_quat_all = cache[0][1], cache[0][2]
            hand_effort_env = list(cache[3][env])
        else:
            hand_pos_env = cache[0][env][self.hand_id]
            palm_pos_all = palm_quat_all = None
            hand_effort_env = [cache[3][env][i] for i in self.hand_ids]
        state = {
            "robot_id": self.robot_id,
            "profile": self.profile.name,
            "tool_frame": self.tool_frame,
            "joint_names": list(self.articulation.joint_names),
            "arm_joint_names": list(self.joint_names),
            "hand_joint_names": list(self.hand_joint_names),
            "hand_joint_units": self.profile.hand_joint_units,
            "hand_joint_pos": hand_joint_pos,
            "hand_applied_effort": hand_effort_env,
            "contact_link_names": self.finger_links,
            "contact_link_groups": self.contact_link_groups,
            "finger_links": self.finger_links,
            "hand_position": tuple(hand_pos_env),
            "hand_quaternion": list(cache[1][env]),
            "joint_pos": list(joints),
        }
        if palm_id is not None:
            if palm_pos_all is not None:
                state["palm_position"] = list(palm_pos_all[env])
                state["palm_quaternion"] = list(palm_quat_all[env])
            else:
                pose = self.frame_pose(self.model["palm_frame"])
                state["palm_position"] = pose[:3]
                state["palm_quaternion"] = pose[3:]
        # Opening the hand is only one part of the task's release check.
        state["release_ready"] = all(
            abs(q - reference) <= 0.15
            for q, reference in zip(hand_joint_pos, self.profile.open_hand_positions)
        )
        if self._tactile_sensor is not None:
            quat = state.get("palm_quaternion") or state["hand_quaternion"]
            fname = (
                "palm"
                if ("palm_quaternion" in state or str(self.tool_frame).endswith("_C_MC"))
                else "hand"
            )
            tac = self.tactile_state(frame_quat_wxyz=quat, frame_name=fname)
            geom = self._dexterous_hand_geometry(
                hand_pos_env, hand_quat_wxyz=quat, quat_frame=fname
            )
            if geom is not None:
                tac["hand_geometry"] = geom
            state["tactile"] = tac
        return state

    # Distal rubber pad collision-sphere centers & radii in each Sharpa elastomer link frame
    # (from ruabench/motion/robots/fr3_sharpa.yaml) for single-arm FR3 + Sharpa (*_C_MC).
    _FR3_SHARPA_ELASTOMER_PAD = {
        "thumb": ((-0.000976, -0.026193, 0.001750), 0.007672),
        "index": ((-0.001674, -0.018084, -0.003388), 0.011122),
        "middle": ((0.000530, -0.018267, -0.004283), 0.011388),
        "ring": ((-0.000443, -0.016632, -0.003794), 0.012131),
        "pinky": ((-0.000581, -0.022997, -0.001251), 0.006447),
    }

    def _dexterous_hand_geometry(self, hand_position, *, hand_quat_wxyz=None, quat_frame="palm"):
        """Estimate world-frame contact points on the Sharpa finger pads from link poses."""
        from ruabench.env.scene.objects import rotation_matrix

        use_elastomer_pad = str(getattr(self, "tool_frame", "")).endswith("_C_MC")
        tip_specs = getattr(self, "_dex_tip_specs", False)
        if tip_specs is False:
            body_names = tuple(map(str, self.articulation.body_names))

            def _find_spec(digit):
                length, depth = (0.0220, 0.0068) if digit == "thumb" else (0.0195, 0.0060)
                # The fingertip pad and distal link use different local axes.
                for suffix, offset in (
                    ("elastomer", (0.0, -length, -depth)),
                    ("DP", (length, depth, 0.0)),
                    ("tip", (0.0, 0.0, 0.0)),
                ):
                    tail = f"_{digit}_{suffix}"
                    name = next((name for name in body_names if name.endswith(tail)), None)
                    if name is not None:
                        if (
                            use_elastomer_pad
                            and suffix == "elastomer"
                            and digit in self._FR3_SHARPA_ELASTOMER_PAD
                        ):
                            pad_offset, pad_radius = self._FR3_SHARPA_ELASTOMER_PAD[digit]
                            return name, pad_offset, pad_radius
                        return name, offset, 0.0
                return None

            tip_specs = {
                digit: spec
                for digit in ("thumb", "index", "middle", "ring", "pinky")
                if (spec := _find_spec(digit)) is not None
            }
            if "thumb" not in tip_specs or "index" not in tip_specs:
                tip_specs = None
            self._dex_tip_specs = tip_specs
        if tip_specs is None:
            return None

        def _pulp_world(spec):
            name, offset, radius = spec
            px, py, pz, *quat = map(float, self.frame_pose(name))
            position = [px, py, pz]
            if not any(offset) or not 1e-9 < math.hypot(*quat) < math.inf:
                return position, radius
            return (
                [
                    origin
                    + sum(axis * component for axis, component in zip(row, offset, strict=True))
                    for origin, row in zip(position, rotation_matrix(quat), strict=True)
                ],
                radius,
            )

        resolved = {digit: _pulp_world(spec) for digit, spec in tip_specs.items()}
        tips = {digit: pos for digit, (pos, _) in resolved.items()}
        radii = {digit: rad for digit, (_, rad) in resolved.items()}
        thumb, index = tips["thumb"], tips["index"]
        r_thumb, r_index = radii["thumb"], radii["index"]
        middle = tips.setdefault("middle", index)
        r_middle = radii.get("middle", r_index)
        opposed_tip = [0.5 * (a + b) for a, b in zip(index, middle, strict=True)]
        r_opposed = 0.5 * (r_index + r_middle)
        pinch_center = [0.5 * (a + b) for a, b in zip(thumb, opposed_tip, strict=True)]
        pinch_offset = [a - float(b) for a, b in zip(pinch_center, hand_position, strict=True)]
        jaw_vec = [a - b for a, b in zip(opposed_tip, thumb, strict=True)]
        center_dist = math.hypot(*jaw_vec)
        jaw_dir = [v / center_dist for v in jaw_vec] if center_dist > 1e-6 else [0.0, 0.0, 0.0]
        aperture = max(0.0, center_dist - (r_thumb + r_opposed))
        lowest_name, lowest_pos, lowest_surf_z = min(
            ((digit, pos, pos[2] - radii.get(digit, 0.0)) for digit, pos in tips.items()),
            key=lambda item: item[2],
        )

        axes = {}
        if hand_quat_wxyz is not None and len(hand_quat_wxyz) == 4:
            quat = tuple(map(float, hand_quat_wxyz))
            if 1e-9 < math.hypot(*quat) < math.inf:
                x_axis, y_axis, z_axis = zip(*rotation_matrix(quat), strict=True)
                if quat_frame != "palm" and self.tool_frame == "link6":
                    palm_dir = [-v for v in z_axis]
                    finger_dir = x_axis
                else:
                    palm_dir = x_axis
                    finger_dir = z_axis
                thumb_from_index = [a - b for a, b in zip(thumb, index, strict=True)]
                if sum(a * b for a, b in zip(y_axis, thumb_from_index, strict=True)) < 0.0:
                    y_axis = [-v for v in y_axis]
                axes = {
                    "palm_normal_world": [round(v, 4) for v in palm_dir],
                    "finger_dir_world": [round(v, 4) for v in finger_dir],
                    "thumb_dir_world": [round(v, 4) for v in y_axis],
                }
        return {
            "frame": "world",
            "pinch_center_m": [round(v, 4) for v in pinch_center],
            "pinch_offset_from_tool_m": [round(v, 4) for v in pinch_offset],
            **{f"{digit}_tip_m": [round(v, 4) for v in tip] for digit, tip in tips.items()},
            "lowest_tip_name": lowest_name,
            "lowest_tip_m": [round(v, 4) for v in lowest_pos],
            "lowest_surface_z_m": round(lowest_surf_z, 4),
            "pinch_aperture_m": round(aperture, 4),
            "jaw_dir_world": [round(v, 4) for v in jaw_dir],
            **axes,
        }
