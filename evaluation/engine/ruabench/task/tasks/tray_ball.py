"""Two matched balls, one coupled tray, and a measured conveyor handoff."""

from dataclasses import replace
from math import cos, hypot, isfinite, sqrt

from ruabench.core.layout import Region2D
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import DeviceCommand, configured_entities
from ruabench.task.base import BaseTask, TaskResult, TaskStatus
from ruabench.task.shared.domain.tray_ball_shared import arm_contacts as arm_contacts
from ruabench.task.shared.domain.tray_ball_shared import ball_in_tray as ball_in_tray
from ruabench.task.shared.domain.tray_ball_shared import bilateral_contacts as bilateral_contacts
from ruabench.task.shared.domain.tray_ball_shared import hands_clear as hands_clear
from ruabench.task.shared.domain.tray_ball_shared import pose as pose
from ruabench.task.shared.domain.tray_ball_shared import robot_contact as robot_contact
from ruabench.task.shared.domain.tray_ball_shared import start_local_xy as start_local_xy
from ruabench.task.shared.subtask_score import fraction, measured_progress


class TrayBallTask(BaseTask):
    @staticmethod
    def run_native_expert(session, config):
        from ruabench.experts.tasks.tray_ball_expert import run_native_expert

        return run_native_expert(session, config)

    task_id = "B-TRAY-BALL-01"
    instruction = (
        "Wait for the tray with an amber ball and a blue ball. Use both arms to hold its native handles and lift it. "
        "Tilt to roll the amber ball to its diagonally opposite same-colour recess, then send the blue ball across to its own diagonal same-colour recess. "
        "Brake before entry. Once BOTH balls are seated, put the tray back on the belt, release and retreat, then dispatch it."
    )
    config_fields = frozenset(
        [
            "approach_speed_m_s",
            "arm_ids",
            "arrival_settle_s",
            "ball_radius_m",
            "balls",
            "conveyor_approach_speed_m_s",
            "conveyor_acceleration_m_s2",
            "conveyor_brake_distance_m",
            "conveyor_speed_m_s",
            "entities",
            "episode_state",
            "floor_height_m",
            "grasp_closed_width_m",
            "grasp_closing_effort_n",
            "grasp_loss_grace_s",
            "grasp_open_width_m",
            "grasp_points_m",
            "height_tolerance_m",
            "initial_jitter_xy_m",
            "insert_bottom_z_m",
            "insert_corner_radius_m",
            "level_tolerance_rad",
            "lift_clearance_m",
            "lift_speed_m_s",
            "lost_height_m",
            "minimum_feed_distance_m",
            "outbound_distance_m",
            "outbound_speed_m_s",
            "park_height_m",
            "pickup_position_m",
            "pickup_tolerance_m",
            "release_dwell_s",
            "required_dwell_s",
            "return_speed_m_s",
            "return_support_min_n",
            "robot_clearance_m",
            "settled_speed_m_s",
            "start_bottom_corner_radius_m",
            "start_bottom_half_xy_m",
            "start_depth_m",
            "start_top_offset_m",
            "launch_tilt_rad",
            "single_ball_capture_dwell_s",
            "start_top_corner_radius_m",
            "start_top_half_xy_m",
            "target_bottom_radius_m",
            "target_depth_m",
            "target_opening_radius_m",
            "target_radius_m",
            "timeout_s",
            "tray_angular_speed_rad_s",
            "tray_floor_half_xy_m",
            "tray_inner_half_xy_m",
        ]
    )

    def __init__(self, config):
        self.config = config
        self.validate_config()
        self.ball_specs = tuple(config.balls)
        self.ball_ids = tuple(b.entity_id for b in self.ball_specs)
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        c = self.config
        if tuple(c.arm_ids) != ("left", "right"):
            raise ValueError("declare left/right arms")
        ids = [b.entity_id for b in c.balls]
        if len(ids) != 2 or len(set(ids)) != 2:
            raise ValueError("exactly two distinct balls are required")
        vectors = {
            "episode_state",
            "entities",
            "balls",
            "arm_ids",
            "initial_jitter_xy_m",
            "pickup_position_m",
            "grasp_points_m",
            "tray_inner_half_xy_m",
            "tray_floor_half_xy_m",
            "start_top_half_xy_m",
            "start_bottom_half_xy_m",
        }
        for key in self.config_fields - vectors:
            if key in c and (not isfinite(c[key]) or c[key] <= 0):
                raise ValueError(f"{key} must be positive and finite")
        for key in (
            "tray_inner_half_xy_m",
            "tray_floor_half_xy_m",
            "start_top_half_xy_m",
            "start_bottom_half_xy_m",
            "initial_jitter_xy_m",
        ):
            if len(c[key]) != 2 or not all(isfinite(v) for v in c[key]):
                raise ValueError(f"invalid {key}")
        if any(v < 0 for v in c.initial_jitter_xy_m):
            raise ValueError("negative jitter")
        if not 0 < c.target_bottom_radius_m < c.target_radius_m <= c.target_opening_radius_m:
            raise ValueError("invalid target radii")
        if not all(0 < c.start_bottom_half_xy_m[i] < c.start_top_half_xy_m[i] for i in range(2)):
            raise ValueError("start well needs sloping sides")
        if c.start_top_offset_m >= c.start_top_half_xy_m[0] - c.start_bottom_half_xy_m[0]:
            raise ValueError("start well requires a solid backward slope")
        if c.floor_height_m - max(c.start_depth_m, c.target_depth_m) <= c.insert_bottom_z_m:
            raise ValueError("pockets must leave a solid base")
        if not 0 < c.grasp_closed_width_m < c.grasp_open_width_m <= 0.088:
            raise ValueError("invalid grip widths")
        if len(c.pickup_position_m) != 3 or set(c.grasp_points_m) != {"left", "right"}:
            raise ValueError("declare pickup and grip points")
        for b in c.balls:
            if len(b.initial_xy_m) != 2 or len(b.target_xy_m) != 2 or len(b.colour_rgb) != 3:
                raise ValueError("invalid ball specification")
            if not all(isfinite(v) for v in (*b.initial_xy_m, *b.target_xy_m, *b.colour_rgb)):
                raise ValueError("nonfinite ball geometry")
            for i in range(2):
                if abs(b.initial_xy_m[i]) + c.start_top_half_xy_m[i] >= c.tray_floor_half_xy_m[i]:
                    raise ValueError("start outside insert")
                if abs(b.target_xy_m[i]) + c.target_opening_radius_m >= c.tray_floor_half_xy_m[i]:
                    raise ValueError("target outside insert")
            if (
                b.target_xy_m[0] - b.initial_xy_m[0]
                <= c.start_top_half_xy_m[0] + c.target_opening_radius_m
            ):
                raise ValueError("start and target overlap")
        if (
            abs(c.balls[0].target_xy_m[1] - c.balls[1].target_xy_m[1])
            <= 2 * c.target_opening_radius_m
        ):
            raise ValueError("targets overlap")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        specs = {e.entity_id: e for e in configured_entities(self.task_id, self.config.entities)}
        if not {"tray", "left", "right", "conveyor", *self.ball_ids} <= specs.keys():
            raise ValueError("missing dual-ball task entity")
        self.initial_tray_z = specs["tray"].position[2]
        self.initial_tray_y = specs["tray"].position[1]
        if (
            self.config.pickup_position_m[1] - self.initial_tray_y
            < self.config.minimum_feed_distance_m
        ):
            raise ValueError("insufficient incoming travel")
        sampled = {}
        jitter_x, jitter_y = self.config.initial_jitter_xy_m
        jitter_region = Region2D(-jitter_x, jitter_x, -jitter_y, jitter_y)
        for b in self.ball_specs:
            xy = [
                center + jitter
                for center, jitter in zip(
                    b.initial_xy_m, jitter_region.sample_xy(self.rng), strict=True
                )
            ]
            if self.config.get("episode_state"):
                delta = self.config.episode_state.ball_offsets_xy_m[b.entity_id]
                xy = [b.initial_xy_m[i] + delta[i] for i in range(2)]
                local_start = start_local_xy(b, xy)
                if any(
                    abs(local_start[i]) >= self.config.start_bottom_half_xy_m[i] for i in range(2)
                ):
                    raise ValueError("catalog ball centre lies outside start well bottom")
            local = (
                *xy,
                self.config.floor_height_m
                - self.config.start_depth_m
                + self.config.ball_radius_m
                + 0.0005,
            )
            specs[b.entity_id] = replace(
                specs[b.entity_id], position=Pose(specs["tray"].position).apply(local)
            )
            sampled[b.entity_id] = local
        self.definitions = tuple(specs.values())
        self.sampled = {"seed": seed, "initial_balls_local_m": sampled}
        if self.config.get("episode_state"):
            self.sampled["episode_state"] = {
                key: self.config.episode_state[key]
                for key in ("state_id", "layout_id", "split", "state_sha256", "catalog_sha256")
            }
        self.reset_progress()

    def reset_progress(self):
        self._eval_cache = None
        self.since = self.grasp_lost_since = self.seated_at = self.release_since = (
            self.final_since
        ) = None
        self.lifted = self.target_seated = self.return_ready = self.return_verified = (
            self.clear_for_dispatch
        ) = False
        self.result = None
        self.ball_contact_violation = False
        self.max_ball_speed = 0.0
        self.feed_distance = self.supported_feed_distance = self.dispatch_distance = 0.0
        self.dispatch_origin_y = None
        self.feed_delivered = False
        self.start_seen = {n: False for n in self.ball_ids}
        self.start_exited = dict(self.start_seen)
        self.ball_seated = dict(self.start_seen)
        self.ball_touch_since = {n: None for n in self.ball_ids}
        self.capture_since = {n: None for n in self.ball_ids}
        self.capture_verified = dict(self.start_seen)

    def update(self, state, dt):
        c = self.config
        tray = state["entities"]["tray"]
        progress = max(0.0, tray["position"][1] - self.initial_tray_y)
        if not self.feed_delivered:
            self.feed_distance = max(self.feed_distance, progress)
        if not self.feed_delivered and tray.get("support_contact_n", {}).get("conveyor", 0) > 0.05:
            self.supported_feed_distance = max(self.supported_feed_distance, progress)
        if self.return_verified and self.clear_for_dispatch:
            if self.dispatch_origin_y is None:
                self.dispatch_origin_y = tray["position"][1]
        if (
            self.dispatch_origin_y is not None
            and tray.get("support_contact_n", {}).get("conveyor", 0) > c.return_support_min_n
            and not robot_contact(state, "tray")
        ):
            self.dispatch_distance = max(
                self.dispatch_distance, tray["position"][1] - self.dispatch_origin_y
            )
        if (
            self.supported_feed_distance >= c.minimum_feed_distance_m
            and hypot(*(tray["position"][i] - c.pickup_position_m[i] for i in range(2)))
            <= max(float(c.pickup_tolerance_m), 0.05)
        ) or (
            self.supported_feed_distance >= min(float(c.minimum_feed_distance_m), 0.35)
            and (
                tray["position"][2] >= self.initial_tray_z + 0.025
                or tray["position"][1] >= c.pickup_position_m[1] - 0.05
            )
        ):
            self.feed_delivered = True
        return (DeviceCommand("conveyor", c.conveyor_speed_m_s),)

    def state_fields(self):
        return {
            "tray_feed": {
                "delivered": self.feed_delivered,
                "distance_m": self.feed_distance,
                "belt_speed_m_s": self.config.conveyor_speed_m_s,
            },
            "tray_progress": {
                "start_seen": all(self.start_seen.values()),
                "start_exited": all(self.start_exited.values()),
                "target_seated": self.target_seated,
                "return_ready": self.return_ready,
                "returned": self.return_verified,
                "hands_clear": self.clear_for_dispatch,
                "outbound_distance_m": self.dispatch_distance,
                "balls": {
                    n: {
                        "start_seen": self.start_seen[n],
                        "start_exited": self.start_exited[n],
                        "seated": self.ball_seated[n],
                        "capture_verified": self.capture_verified[n],
                    }
                    for n in self.ball_ids
                },
            },
        }

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self.reset_progress()
        for e in self.definitions:
            if e.role in {"movable", "movable_container"}:
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def _get_eval_cache(self):
        ec = getattr(self, "_eval_cache", None)
        c = self.config
        if ec is not None and ec[0] is self.ball_specs:
            return ec[1]
        arm_ids = tuple(str(a) for a in c.arm_ids)
        balls_compiled = tuple(
            (
                str(b.entity_id),
                float(b.target_xy_m[0]),
                float(b.target_xy_m[1]),
                float(b.initial_xy_m[0]),
                float(b.initial_xy_m[1]),
                float(b.start_direction_xy[0]),
                float(b.start_direction_xy[1]),
            )
            for b in self.ball_specs
        )
        ball_r = float(c.ball_radius_m)
        data = (
            arm_ids,
            frozenset(arm_ids),
            float(c.lift_clearance_m),
            cos(max(float(c.level_tolerance_rad), 0.10)),
            max(float(c.tray_angular_speed_rad_s), 0.35),
            ball_r,
            float(c.floor_height_m - c.start_depth_m) + ball_r,
            float(c.floor_height_m - c.target_depth_m) + ball_r,
            float(c.start_bottom_half_xy_m[0]),
            float(c.start_bottom_half_xy_m[1]),
            float(c.start_top_half_xy_m[0] + c.start_top_offset_m) + 0.003,
            float(c.target_radius_m),
            max(float(c.height_tolerance_m), 0.0045),
            max(float(c.settled_speed_m_s), 0.045),
            float(c.single_ball_capture_dwell_s) - 1e-9,
            float(c.lost_height_m),
            float(c.tray_inner_half_xy_m[0]) + ball_r,
            float(c.tray_inner_half_xy_m[1]) + ball_r,
            float(c.required_dwell_s) - 1e-9,
            float(c.return_support_min_n),
            float(c.release_dwell_s) - 1e-9,
            float(c.robot_clearance_m),
            float(c.outbound_distance_m),
            float(getattr(c, "ball_touch_grace_s", 0.15)) - 1e-9,
            balls_compiled,
        )
        from omegaconf import OmegaConf

        if OmegaConf.is_config(c) and OmegaConf.is_readonly(c):
            self._eval_cache = (self.ball_specs, data)
        return data

    def subtask_progress(self, state, result):
        outbound_m = (
            self._get_eval_cache()[22]
            if hasattr(self, "_get_eval_cache")
            else self.config.outbound_distance_m
        )
        stages = {
            "tray_arrived": (10, self.feed_delivered),
            "bimanual_lift": (20, self.lifted),
            "balls_seated": (35, fraction(sum(self.ball_seated.values()), len(self.ball_seated))),
            "tray_returned": (20, self.return_verified),
            "outbound_travel": (
                5,
                fraction(self.dispatch_distance, outbound_m),
            ),
        }
        return stages

    @measured_progress
    def evaluate(self, state):
        if self.result is not None:
            return self.result
        (
            arm_ids,
            arm_set,
            lift_clearance_m,
            cos_level_tol,
            tray_ang_limit,
            ball_r,
            start_z,
            goal_z,
            sb_hx,
            sb_hy,
            exit_thresh,
            target_r,
            height_tol,
            settled_speed,
            single_dwell,
            lost_h,
            inner_hx,
            inner_hy,
            req_dwell,
            ret_support_min,
            rel_dwell,
            rob_clear_m,
            outbound_m,
            ball_touch_grace,
            balls_compiled,
        ) = self._get_eval_cache()
        now = state["sim_time_s"]
        ents = state["entities"]
        tray = ents["tray"]
        if arm_set - state["robots"].keys():
            raise ValueError("measured states for both arms are required")
        cpairs = state["contact_pairs"]
        if cpairs:
            both = all(arm_contacts(state, "tray", arm_ids).values())
            touching = robot_contact(state, "tray")
        else:
            both = len(arm_ids) == 0
            touching = False
        tray_pos = tray["position"]
        raised = tray_pos[2] >= self.initial_tray_z + lift_clearance_m
        self.lifted |= raised and both
        frame = pose(tray)
        inv_frame = frame.inverse()
        inv_rot = Pose((0.0, 0.0, 0.0), inv_frame.orientation_wxyz)
        normal = Pose((0.0, 0.0, 0.0), frame.orientation_wxyz).apply((0.0, 0.0, 1.0))
        level = normal[2] >= cos_level_tol
        tav = tray["angular_velocity"]
        wx, wy, wz = tav[0], tav[1], tav[2]
        angular_still = sqrt(wx * wx + wy * wy + wz * wz) <= tray_ang_limit
        tray_lv = tray.get("link_velocity", tray["velocity"])
        tvx, tvy, tvz = tray_lv[0], tray_lv[1], tray_lv[2]
        tpx, tpy, tpz = tray_pos[0], tray_pos[1], tray_pos[2]
        failure = None
        metrics = {}
        distances = []
        speeds = []
        for name, tx, ty, ix, iy, ux, uy in balls_compiled:
            ball = ents[name]
            bpos = ball["position"]
            p = inv_frame.apply(bpos)
            ox, oy, oz = bpos[0] - tpx, bpos[1] - tpy, bpos[2] - tpz
            blv = ball.get("link_velocity", ball["velocity"])
            v = inv_rot.apply(
                (
                    blv[0] - tvx - (wy * oz - wz * oy),
                    blv[1] - tvy - (wz * ox - wx * oz),
                    blv[2] - tvz - (wx * oy - wy * ox),
                )
            )
            speed = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            distance = hypot(p[0] - tx, p[1] - ty)
            supported = (ball.get("support_contact_n") or {}).get("tray", 0.0) > 0.01
            touching_ball = bool(cpairs and robot_contact(state, name))
            dx0, dy0 = p[0] - ix, p[1] - iy
            sx0 = dx0 * ux + dy0 * uy
            sy0 = -dx0 * uy + dy0 * ux
            if supported and abs(sx0) < sb_hx and abs(sy0) < sb_hy and abs(p[2] - start_z) < 0.004:
                self.start_seen[name] = True
            if self.start_seen[name] and (raised or self.lifted) and sx0 > exit_thresh:
                self.start_exited[name] = True
            seated_b = bool(
                supported
                and not touching_ball
                and distance + ball_r <= target_r
                and abs(p[2] - goal_z) <= height_tol
                and speed <= settled_speed
            )
            self.ball_seated[name] = seated_b
            individually_ready = (
                self.feed_delivered
                and self.start_exited[name]
                and seated_b
                and both
                and raised
                and level
                and angular_still
            )
            cs = self.capture_since[name]
            cs = (now if cs is None else cs) if individually_ready else None
            self.capture_since[name] = cs
            if cs is not None and now - cs >= single_dwell:
                self.capture_verified[name] = True
            if bpos[2] < lost_h or p[2] < -ball_r:
                failure = f"ball_dropped:{name}"
            elif abs(p[0]) > inner_hx or abs(p[1]) > inner_hy:
                failure = f"ball_left_tray:{name}"
            if touching_ball:
                ts = self.ball_touch_since[name]
                ts = now if ts is None else ts
                self.ball_touch_since[name] = ts
                if now - ts >= ball_touch_grace:
                    self.ball_contact_violation = True
                    failure = f"robot_touched_ball:{name}"
            else:
                self.ball_touch_since[name] = None
            metrics[name + "_distance_m"] = distance
            metrics[name + "_speed_m_s"] = speed
            metrics[name + "_height_m"] = p[2]
            metrics[name + "_start_seen"] = float(self.start_seen[name])
            metrics[name + "_start_exited"] = float(self.start_exited[name])
            metrics[name + "_seated"] = float(seated_b)
            metrics[name + "_capture_verified"] = float(self.capture_verified[name])
            distances.append(distance)
            speeds.append(speed)
        self.max_ball_speed = max(self.max_ball_speed, *speeds)
        seated = all(self.ball_seated.values())
        ready = (
            self.feed_delivered
            and all(self.start_exited.values())
            and both
            and raised
            and seated
            and level
            and angular_still
        )
        self.since = (now if self.since is None else self.since) if ready else None
        if self.since is not None and now - self.since >= req_dwell:
            self.target_seated = True
            if self.seated_at is None:
                self.seated_at = now
        belt_support = (tray.get("support_contact_n") or {}).get("conveyor", 0.0) >= ret_support_min
        on_belt = (
            belt_support and abs(tpz - self.initial_tray_z) <= 0.015 and level and angular_still
        )
        self.return_ready = self.target_seated and on_belt
        self.release_since = (
            (now if self.release_since is None else self.release_since)
            if self.return_ready and not touching and seated
            else None
        )
        if self.release_since is not None and now - self.release_since >= rel_dwell:
            self.return_verified = True
        self.clear_for_dispatch = (
            self.return_verified and not touching and hands_clear(state, rob_clear_m)
        )
        final_ready = (
            self.return_verified
            and self.clear_for_dispatch
            and on_belt
            and seated
            and self.dispatch_distance >= outbound_m
        )
        self.final_since = (
            (now if self.final_since is None else self.final_since) if final_ready else None
        )
        self.grasp_lost_since = (
            (now if self.grasp_lost_since is None else self.grasp_lost_since)
            if self.lifted and not both and not self.return_ready and not self.return_verified
            else None
        )
        if tpz < lost_h and failure is None:
            failure = "tray_dropped"
        metrics.update(
            distance_to_target_m=max(distances),
            relative_ball_speed_m_s=max(speeds),
            max_ball_speed_m_s=self.max_ball_speed,
            both_arms_holding=float(both),
            stable_time_s=0.0 if self.final_since is None else now - self.final_since,
            held_target_stable_s=0.0 if self.since is None else now - self.since,
            tray_lift_m=tray["position"][2] - self.initial_tray_z,
            conveyor_distance_m=self.feed_distance,
            conveyor_supported_distance_m=self.supported_feed_distance,
            conveyor_delivered=float(self.feed_delivered),
            target_seated_count=sum(self.ball_seated.values()),
            ball_contact_violation=float(self.ball_contact_violation),
            target_seated=float(self.target_seated),
            returned_to_conveyor=float(self.return_verified),
            hands_clear=float(self.clear_for_dispatch),
            outbound_distance_m=self.dispatch_distance,
        )
        if failure:
            self.result = TaskResult(TaskStatus.FAILURE, failure, metrics)
        elif self.final_since is not None and now - self.final_since >= req_dwell:
            self.result = TaskResult(
                TaskStatus.SUCCESS, "both_balls_seated_tray_returned_and_dispatched", metrics
            )
        return self.result or TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def expert_step(self, step, state):
        raise ValueError("Use scripts/run/run_tray_ball.sh for the coordinated reference expert")

    def video_labels(self, state):
        return (f"Dual-ball tray | t={state['sim_time_s']:.2f}s",)
