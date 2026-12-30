"""Capture video, replay traces and dataset frames."""

from __future__ import annotations


def _start_render_recording(self):
    self._mark_visuals_synced()
    for slot in self.slots:
        slot.world.scene.set_defer_visual_usd(self.renderer is not None)
    self.sync_render_frame()
    self.start_recording()
    if getattr(self.config.run, "record_hdf5", False):
        import importlib.util

        from ruabench.runner.recording.hdf5 import HDF5Recorder

        self._resolve_eval_decimation()
        world = self.slots[0].world
        robots = getattr(world, "robots", None)
        single_arm_v1 = (
            (not robots or len(robots) == 1)
            and getattr(world.robot, "supports_gripper_width", True)
            and len(world.robot.arm_ids) == 7
        )
        if (
            not single_arm_v1
            and importlib.util.find_spec("ruabench.runner.recording.hdf5_named_arms") is not None
        ):
            from ruabench.runner.recording.hdf5_named_arms import NamedArmHDF5Recorder

            recorder_cls = NamedArmHDF5Recorder
        else:
            recorder_cls = HDF5Recorder
        self.dataset_recorder = self.session.own(recorder_cls(self.output, self.config))
        self.dataset_recorder.effective_eval_decimation = self.effective_eval_decimation
        if self.replay is not None and self.replay.export_hdf5:
            self.dataset_recorder.save_replay = True
            self.dataset_recorder.controller = self.replay.source_controller
            self.dataset_recorder.action_source_stopped_step = (
                self.replay.action_source_stopped_step
            )
            self.dataset_recorder.effective_eval_decimation = getattr(
                self.replay, "eval_decimation", 1
            )
            self.dataset_recorder.replayed_from_mode = self.replay.source_mode
            self.dataset_recorder.replayed_from_schema = self.replay.source_schema
        self._capture_dataset_frame()


def _start_replay_recording(self):
    if len(self.slots) != 1:
        return
    self._resolve_eval_decimation()
    slot = self.slots[0]
    if (
        self.dataset_recorder is None
        and self.replay is None
        and getattr(self.config, "save_replay", False)
    ):
        from ruabench.runner.recording.control_trace import ControlTraceRecorder

        self.replay_recorder = self.session.own(
            ControlTraceRecorder(
                self.output,
                self.config,
                effective_eval_decimation=self.effective_eval_decimation,
            )
        )
        self.replay_recorder.capture_reference(0, slot.world, slot.state)
    active_recorder = self.dataset_recorder or self.replay_recorder
    if active_recorder is not None:
        slot.world.tool_command_observer = lambda entity_id, speed, duration, rec=active_recorder: (
            rec.tool(self.steps, entity_id, speed, duration)
        )
    if self.replay is not None and hasattr(self.replay, "observe_step"):
        self.replay.observe_step(0, slot.world, slot.state)


def _capture_dataset_frame(self):
    slot = self.slots[0]
    wrist_views = [
        view for view in getattr(self.renderer, "view_names", ()) if view.startswith("wrist_")
    ]
    if wrist_views:
        primary = self.renderer._view_alias("wrist")
        wrists = {
            view: self.renderer.snapshot(slot.index, view)
            for view in (primary, *(view for view in wrist_views if view != primary))
        }
    else:
        wrists = self.renderer.snapshot(slot.index, "wrist")
    self.dataset_recorder.capture(
        slot.world,
        slot.state,
        self.frame_time,
        self.renderer.snapshot(slot.index),
        wrists,
    )


def start_recording(self):
    """Reuse the ordinary video writer; finish encoder startup before episode time starts."""
    from ruabench.runner.recording.writers import BatchFrameRecorder

    camera = self.config.environment.camera
    self.video_stream_indices = {}
    streams = []
    overlay_labels = not getattr(self.config.run, "record_hdf5", False)
    for view in self.renderer.view_names:
        for slot in self.slots:
            self.video_stream_indices[slot.index, view] = len(streams)
            streams.append(
                {
                    "directory": str(slot.output / "video"),
                    "camera_name": view,
                    "overlay_labels": overlay_labels,
                }
            )
    frame_bytes = max(1, len(streams) * camera.width * camera.height * 4)
    recording_capacity = min(
        64,
        max(BatchFrameRecorder.BUFFER_CAPACITY, (256 * 1024 * 1024) // frame_bytes),
    )
    self.video_writer = self.session.own(
        BatchFrameRecorder(
            self.output / "recording",
            streams,
            fps=camera.frequency_hz,
            size=(camera.width, camera.height),
            capacity=recording_capacity,
        )
    )
    if self.resource_meter is not None:
        self.resource_meter.pids.add(self.video_writer.process.pid)
    for slot in self.slots:
        for view in self.renderer.view_names:
            slot.recorders[view] = self.video_writer.statistics[
                self.video_stream_indices[slot.index, view]
            ]
    if not self.video_writer.submit(
        self.renderer.rgba_frames,
        0.0,
        metadata={index: {} for index in range(len(streams))},
    ):
        raise RuntimeError("initial video frame was rejected")
    self.video_writer.wait_initial(self.stop.wait)
    self.renderer.bind_frame_recorder(self.video_writer)
    self.recorded_frame_id = self.renderer.last["frame_id"]


def record_frame(self, frame, *, terminal_only=False):
    if not any(slot.recorders for slot in self.slots):
        return
    if self.epoch is None or self.recorded_frame_id == frame["frame_id"]:
        return
    metadata = {}
    frame_time = frame["sim_time_s"]
    for slot in self.slots:
        terminal_time = (
            slot.start_step / self.config.environment.simulation.physics_hz
            + slot.terminal_state.get("sim_time_s", 0)
        )
        if terminal_only:
            if slot.active or not slot.valid or abs(frame_time - terminal_time) > 1e-9:
                continue
        elif not slot.active and frame_time > terminal_time:
            continue
        for view in slot.recorders:
            index = self.video_stream_indices[slot.index, view]
            metadata[index] = {
                "frame_id": frame["frame_id"],
                "env_id": slot.index,
                "episode_id": slot.episode_id,
                "pose": frame["cameras"][view]["poses"][slot.index],
            }
    if metadata and not self.video_writer.submit(
        self.renderer.rgba_frames, frame_time, metadata=metadata
    ):
        raise RuntimeError(self.video_writer.error or "video recording queue full")
    self.recorded_frame_id = frame["frame_id"]
