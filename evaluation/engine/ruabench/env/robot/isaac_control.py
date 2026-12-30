"""Guarded Isaac CPU articulation and drive optimizations."""

from functools import lru_cache


class IsaacControlAdapter:
    """Own CPU implicit-control optimizations and guarded SDK descriptor bindings.

    Other devices, actuator layouts and tensor representations retain the SDK path.
    SDK-private field access for these optimizations stays in this adapter.
    """

    KERNEL_WARMUP_STEPS = 20

    @staticmethod
    @lru_cache(maxsize=1)
    def control_kernel():
        import torch

        @torch.jit.script
        def calculate(
            stiffness,
            target,
            position,
            damping,
            velocity_target,
            velocity,
            effort,
            limit,
            position_sim,
            velocity_sim,
            effort_sim,
            computed_out,
            applied_out,
            velocity_limits_out,
            velocity_limit,
        ):
            computed = (
                stiffness * (target - position) + damping * (velocity_target - velocity) + effort
            )
            applied = torch.clip(computed, min=-limit, max=limit)
            # Preserve target and diagnostic buffer identity while completing per-step writes in one scripted call.
            position_sim.copy_(target)
            velocity_sim.copy_(velocity_target)
            effort_sim.copy_(effort)
            computed_out.copy_(computed)
            applied_out.copy_(applied)
            velocity_limits_out.copy_(velocity_limit)
            return computed, applied

        # The first shared control write occurs during initialization, before timed physics.
        zero = torch.zeros((1, 1))
        one = torch.ones_like(zero)
        outputs = [torch.zeros_like(zero) for _ in range(6)]
        for _ in range(IsaacControlAdapter.KERNEL_WARMUP_STEPS):
            calculate(one, zero, zero, one, zero, zero, zero, one, *outputs, one)
        return calculate

    @staticmethod
    def _contig_joint_slice(actuator):
        cached = getattr(actuator, "_ruabench_contig_slice", False)
        if cached is not False:
            return cached
        jidx = actuator.joint_indices
        if jidx == slice(None):
            res = slice(None)
        elif hasattr(jidx, "ndim") and jidx.ndim == 1 and len(jidx) > 0:
            jl = jidx.tolist()
            res = slice(jl[0], jl[-1] + 1) if jl == list(range(jl[0], jl[-1] + 1)) else None
        elif isinstance(jidx, (list, tuple)) and len(jidx) > 0:
            jl = list(jidx)
            res = slice(jl[0], jl[-1] + 1) if jl == list(range(jl[0], jl[-1] + 1)) else None
        else:
            res = None
        actuator._ruabench_contig_slice = res
        return res

    @staticmethod
    def apply_implicit_targets(body, actuator, j_sl=slice(None)):
        """Retain implicit drive targets and torque diagnostics with fewer temporary wrappers."""
        data = body.data
        jp = data.joint_pos
        jv = data.joint_vel
        np_pd = actuator.__dict__.get("_ruabench_cpu_np_pd")
        if (
            np_pd is not None
            and np_pd[0] is data
            and np_pd[1] == data.joint_pos_target.data_ptr()
            and np_pd[2] == body._joint_pos_target_sim.data_ptr()
            and np_pd[3] == j_sl
            and np_pd[12] == jp.data_ptr()
            and np_pd[13] == jv.data_ptr()
        ):
            (
                stiff_n,
                jpt_n,
                jp_n,
                damp_n,
                jvt_n,
                jv_n,
                jet_n,
                lim_n,
                spt_n,
                svt_n,
                set_n,
                ct_n,
                at_n,
                svl_n,
                vlim_n,
            ) = np_pd[4]
            tmp1, tmp2, neg_lim = np_pd[5], np_pd[6], np_pd[7]
            np_sub, np_mul, np_add, np_neg, np_clip, np_copyto = np_pd[10]
            np_sub(jpt_n, jp_n, out=tmp1)
            np_mul(stiff_n, tmp1, out=ct_n)
            np_sub(jvt_n, jv_n, out=tmp2)
            np_mul(damp_n, tmp2, out=tmp1)
            np_add(ct_n, tmp1, out=ct_n)
            np_add(ct_n, jet_n, out=ct_n)
            np_neg(lim_n, out=neg_lim)
            np_clip(ct_n, neg_lim, lim_n, out=at_n)
            np_copyto(spt_n, jpt_n)
            np_copyto(svt_n, jvt_n)
            np_copyto(set_n, jet_n)
            np_copyto(svl_n, vlim_n)
            actuator.computed_effort, actuator.applied_effort = np_pd[8], np_pd[9]
            return
        if jp.device.type == "cpu":
            import numpy as np
            import torch

            if not torch.jit.is_tracing():
                src11 = (
                    data.joint_pos_target,
                    jp,
                    data.joint_vel_target,
                    jv,
                    data.joint_effort_target,
                    body._joint_pos_target_sim,
                    body._joint_vel_target_sim,
                    body._joint_effort_target_sim,
                    data.computed_torque,
                    data.applied_torque,
                    data.soft_joint_vel_limits,
                )
                sl11 = src11 if j_sl == slice(None) else tuple(t[:, j_sl] for t in src11)
                jpt_c, jp_c, jvt_c, jv_c, jet_c, spt_c, svt_c, set_c, ct_c, at_c, svl_c = sl11
                all15 = (
                    actuator.stiffness,
                    jpt_c,
                    jp_c,
                    actuator.damping,
                    jvt_c,
                    jv_c,
                    jet_c,
                    actuator.effort_limit,
                    spt_c,
                    svt_c,
                    set_c,
                    ct_c,
                    at_c,
                    svl_c,
                    actuator.velocity_limit,
                )
                sh0 = jpt_c.shape
                if all(
                    t.device.type == "cpu" and t.dtype == torch.float32 and t.shape == sh0
                    for t in all15
                ):
                    np15 = tuple(t.numpy() for t in all15)
                    tmp1 = np.empty(sh0, dtype=np.float32)
                    tmp2 = np.empty(sh0, dtype=np.float32)
                    neg_lim = np.empty(sh0, dtype=np.float32)
                    np_ops = (np.subtract, np.multiply, np.add, np.negative, np.clip, np.copyto)
                    actuator._ruabench_cpu_np_pd = (
                        data,
                        data.joint_pos_target.data_ptr(),
                        body._joint_pos_target_sim.data_ptr(),
                        j_sl,
                        np15,
                        tmp1,
                        tmp2,
                        neg_lim,
                        ct_c,
                        at_c,
                        np_ops,
                        sl11,
                        jp.data_ptr(),
                        jv.data_ptr(),
                    )
                    (
                        stiff_n,
                        jpt_n,
                        jp_n,
                        damp_n,
                        jvt_n,
                        jv_n,
                        jet_n,
                        lim_n,
                        spt_n,
                        svt_n,
                        set_n,
                        ct_n,
                        at_n,
                        svl_n,
                        vlim_n,
                    ) = np15
                    np.subtract(jpt_n, jp_n, out=tmp1)
                    np.multiply(stiff_n, tmp1, out=ct_n)
                    np.subtract(jvt_n, jv_n, out=tmp2)
                    np.multiply(damp_n, tmp2, out=tmp1)
                    np.add(ct_n, tmp1, out=ct_n)
                    np.add(ct_n, jet_n, out=ct_n)
                    np.negative(lim_n, out=neg_lim)
                    np.clip(ct_n, neg_lim, lim_n, out=at_n)
                    np.copyto(spt_n, jpt_n)
                    np.copyto(svt_n, jvt_n)
                    np.copyto(set_n, jet_n)
                    np.copyto(svl_n, vlim_n)
                    actuator.computed_effort, actuator.applied_effort = ct_c, at_c
                    return
        if j_sl == slice(None):
            computed, applied = IsaacControlAdapter.control_kernel()(
                actuator.stiffness,
                data.joint_pos_target,
                data.joint_pos,
                actuator.damping,
                data.joint_vel_target,
                data.joint_vel,
                data.joint_effort_target,
                actuator.effort_limit,
                body._joint_pos_target_sim,
                body._joint_vel_target_sim,
                body._joint_effort_target_sim,
                data.computed_torque,
                data.applied_torque,
                data.soft_joint_vel_limits,
                actuator.velocity_limit,
            )
        else:
            sc_v = actuator.__dict__.get("_ruabench_slice_views")
            if (
                sc_v is None
                or sc_v[2] is not data
                or sc_v[3] != data.joint_pos_target.data_ptr()
                or sc_v[0][0] != j_sl
            ):
                src_ts = (
                    data.joint_pos_target,
                    data.joint_pos,
                    data.joint_vel_target,
                    data.joint_vel,
                    data.joint_effort_target,
                    body._joint_pos_target_sim,
                    body._joint_vel_target_sim,
                    body._joint_effort_target_sim,
                    data.computed_torque,
                    data.applied_torque,
                    data.soft_joint_vel_limits,
                )
                sig_s = (j_sl, *(t.data_ptr() for t in src_ts))
                sc_v = (
                    sig_s,
                    tuple(t[:, j_sl] for t in src_ts),
                    data,
                    data.joint_pos_target.data_ptr(),
                )
                actuator._ruabench_slice_views = sc_v
            jpt_s, jp_s, jvt_s, jv_s, jet_s, spt_s, svt_s, set_s, ct_s, at_s, svl_s = sc_v[1]
            computed, applied = IsaacControlAdapter.control_kernel()(
                actuator.stiffness,
                jpt_s,
                jp_s,
                actuator.damping,
                jvt_s,
                jv_s,
                jet_s,
                actuator.effort_limit,
                spt_s,
                svt_s,
                set_s,
                ct_s,
                at_s,
                svl_s,
                actuator.velocity_limit,
            )
        actuator.computed_effort, actuator.applied_effort = computed, applied

    @staticmethod
    @lru_cache(maxsize=1)
    def articulation_type(base):
        """Share one CPU implicit-actuator implementation between individual and batched
        environments."""
        from isaaclab.actuators import ImplicitActuator

        class ImplicitArticulation(base):
            def update(self, dt: float):
                if self.device == "cpu" and hasattr(self, "_data"):
                    self._data._sim_timestamp += dt
                else:
                    super().update(dt)

            def _apply_actuator_model(self):
                if self.device != "cpu" or not self.actuators:
                    return super()._apply_actuator_model()
                if len(self.actuators) == 1:
                    actuator = next(iter(self.actuators.values()))
                    if actuator.__class__ is not ImplicitActuator or hasattr(
                        actuator, "gear_ratio"
                    ):
                        return super()._apply_actuator_model()
                    j_sl = IsaacControlAdapter._contig_joint_slice(actuator)
                    if j_sl is None:
                        return super()._apply_actuator_model()
                    IsaacControlAdapter.apply_implicit_targets(self, actuator, j_sl)
                    return
                plan = []
                for actuator in self.actuators.values():
                    if actuator.__class__ is not ImplicitActuator or hasattr(
                        actuator, "gear_ratio"
                    ):
                        return super()._apply_actuator_model()
                    j_sl = IsaacControlAdapter._contig_joint_slice(actuator)
                    if j_sl is None:
                        return super()._apply_actuator_model()
                    plan.append((actuator, j_sl))
                for actuator, j_sl in plan:
                    IsaacControlAdapter.apply_implicit_targets(self, actuator, j_sl)

        return ImplicitArticulation

    @staticmethod
    def cache_drive_descriptors(body):
        """Reuse fixed CPU drive descriptors; retain SDK setters for other inputs."""
        if body.device != "cpu":
            return False
        view = body.root_physx_view
        frontend = getattr(view, "_frontend", None)
        backend = getattr(view, "_backend", None)
        if frontend.__class__.__name__ != "FrontendTorch" or backend is None:
            return False

        import torch

        all_indices = body._ALL_INDICES
        buffers = (
            body._joint_effort_target_sim,
            body._joint_pos_target_sim,
            body._joint_vel_target_sim,
        )
        if all_indices.device.type != "cpu" or any(
            data.device.type != "cpu" or data.dtype != torch.float32 or not data.is_contiguous()
            for data in buffers
        ):
            return False
        signature = (view, frontend, backend, all_indices, *buffers)
        prior = getattr(body, "_ruabench_drive_descriptor_binding", ())
        if len(prior) == len(signature) and all(a is b for a, b in zip(prior, signature)):
            return True

        # Keep converted indices alive with the descriptors. Copy their current values
        # at each write so in-place index changes cannot route targets to stale rows.
        converted_indices = frontend.as_contiguous_uint32(all_indices)
        indices_desc = frontend.get_tensor_desc(converted_indices)
        indices_shape = tuple(all_indices.shape)
        idx_ver_box = [all_indices._version]
        names = ("set_dof_actuation_forces", "set_dof_position_targets", "set_dof_velocity_targets")
        labels = ("actuation forces", "position targets", "velocity targets")
        for name, label, buffer in zip(names, labels, buffers):
            public = getattr(view, name)
            public = getattr(public, "_ruabench_public_setter", public)
            native = getattr(backend, name)
            descriptor = frontend.get_tensor_desc(buffer)
            exp_ptr = buffer.data_ptr()
            exp_shape = buffer.shape
            exp_stride = buffer.stride()
            exp_dtype = buffer.dtype
            exp_dev = buffer.device

            def setter(
                data,
                indices,
                *,
                fixed=buffer,
                desc=descriptor,
                e_ptr=exp_ptr,
                e_shape=exp_shape,
                e_stride=exp_stride,
                e_dtype=exp_dtype,
                e_dev=exp_dev,
                original=public,
                write=native,
                description=label,
            ):
                if (
                    data is fixed
                    and indices is all_indices
                    and data.data_ptr() == e_ptr
                    and view._frontend is frontend
                    and view._backend is backend
                    and indices.shape == indices_shape
                    and data.shape == e_shape
                    and data.dtype is e_dtype
                    and data.device == e_dev
                    and data.stride() == e_stride
                ):
                    cur_iv = indices._version
                    if cur_iv != idx_ver_box[0]:
                        converted_indices.copy_(indices)
                        idx_ver_box[0] = cur_iv
                    if not write(desc, indices_desc):
                        raise Exception(f"Failed to set DOF {description} in backend")
                    return
                return original(data, indices)

            setter._ruabench_public_setter = public
            setattr(view, name, setter)
        body._ruabench_drive_descriptor_binding = signature
        return True
