"""Faucet wet-contact evidence and causal leak integration between task snapshots."""


def sample_leak_evidence(
    self, state, sample, ray, origin, *, box_vertices, placement_checks, placement_ready
):
    config = self._measurement_config
    entities = state["entities"]
    origin_key = tuple(origin)
    floor_z = entities[config.catchsite_id]["floor_z"]
    angle = float(entities[config.valve_id]["angle_rad"])
    sig = (
        state.get("sim_time_s"),
        origin_key,
        ray.get("entity_id"),
        tuple(ray.get("footprint_entities", ())),
        floor_z,
        angle,
        tuple(
            (
                name,
                tuple(entities[name]["position"]),
                tuple(tuple(row) for row in entities[name]["rotation"]),
                tuple(entities[name].get("velocity", ())),
                entities[name].get("grasped"),
                (entities[name].get("contact_force_n") or {}).get("robot_n"),
                (entities[name].get("support_contact_n") or {}).get(dest),
                tuple((entities[name].get("support_contact_force_w") or {}).get(dest, ())),
                tuple(entities[dest]["position"]),
                tuple(tuple(row) for row in entities[dest]["rotation"]),
            )
            for name, dest in zip(
                self._sample_config.work_ids, self._sample_config.destination_ids, strict=True
            )
        ),
    )
    cached = getattr(self, "_cached_leak_evidence", None)
    if cached is not None and cached[0] == sig:
        pool_z, pool_xy, item_data, checks_map, opening = cached[1]
        sample["pool_surface_z"] = pool_z
        sample["pool_origin_xy"] = list(pool_xy)
        self._delivery_checks = dict(checks_map)
        for item, (delivered, verts, hit) in zip(sample["items"], item_data, strict=True):
            item["delivered"] = delivered
            item["pool_vertices"] = verts
            item["stream_hit"] = hit
        sample["valve_angle_rad"] = angle
        sample["valve_opening"] = opening
        return sample
    sample["pool_surface_z"] = floor_z
    sample["pool_origin_xy"] = list(origin_key[:2])
    self._delivery_checks = {}
    caches = getattr(self, "_delivery_envelope_caches", None)
    if caches is None:
        caches = self._delivery_envelope_caches = {}
    item_cache = []
    for name, destination, item in zip(
        self._sample_config.work_ids,
        self._sample_config.destination_ids,
        sample["items"],
        strict=True,
    ):
        parcel = entities[name]
        checks = placement_checks(
            parcel,
            entities[destination],
            destination,
            full_containment=False,
            speed_m_s=0.06,
            envelope_cache=caches.setdefault(name, {}),
        )
        delivered = placement_ready(checks)
        verts = box_vertices(parcel).tolist()
        hit = ray["entity_id"] == name or name in ray.get("footprint_entities", ())
        item["delivered"] = delivered
        item["pool_vertices"] = verts
        item["stream_hit"] = hit
        self._delivery_checks[name] = checks
        item_cache.append((delivered, verts, hit))
    opening = self._valve_opening(angle)
    sample["valve_angle_rad"] = angle
    sample["valve_opening"] = opening
    self._cached_leak_evidence = (
        sig,
        (
            sample["pool_surface_z"],
            tuple(sample["pool_origin_xy"]),
            tuple(item_cache),
            dict(self._delivery_checks),
            opening,
        ),
    )
    return sample


def advance_leak_substep(self, scene, dt, *, box_vertices, hypot):
    if getattr(self, "_substep_leak_skip_first", False):
        self._substep_leak_skip_first = False
        return
    pending = getattr(self, "_substep_leak_pending", 0)
    if pending <= 0:
        return
    self._substep_leak_pending = pending - 1
    model = self.model
    if model.failure:
        return
    from ruabench.env.scene.physics.ray_footprint import witness_origins
    from ruabench.task.shared.liquids import (
        cylindrical_retained_capacity_ml,
        ray_enters_cup,
        ray_enters_cylinder,
        retained_capacity_ml,
    )

    config = self._measurement_config
    origin = tuple(config.flow_origin_m)
    ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
    base = self._substep_base_sample or model.last_sample or {}
    floor_z = base.get("pool_surface_z")
    if floor_z is None:
        catchsite = scene.get(config.catchsite_id)
        floor_z = (
            catchsite.spec.position[2] - oz + catchsite.spec.parameters.get("support_height_m", 0.0)
        )
    valve_obj = scene.objects.get(config.valve_id) if hasattr(scene, "objects") else None
    if valve_obj is None and hasattr(scene, "get"):
        try:
            valve_obj = scene.get(config.valve_id)
        except KeyError:
            valve_obj = None
    if valve_obj is not None and hasattr(valve_obj, "read_substep_hinge"):
        angle = float(valve_obj.read_substep_hinge(dt)[0])
    else:
        angle = float(base.get("valve_angle_rad", config.valve_closed_rad))
    opening = self._valve_opening(angle)
    stream_active = model.flow > 0 or opening > 0
    need_pool_verts = model.pool > 0 or stream_active
    stream_half_xy = self._stream_half_xy() if stream_active else None
    supply_ray = next(
        (r for r in (getattr(scene, "rays", None) or ()) if getattr(r, "ray_id", None) == "supply"),
        None,
    )
    # Never truncate finite-width footprint witness rays by the center ray's flow_end_z:
    # a partially covered center ray must not mask an uncovered parcel below it.
    stream_distance = (
        float(supply_ray.distance_m)
        if supply_ray is not None and hasattr(supply_ray, "distance_m")
        else max(1e-6, origin[2] - floor_z)
    )

    items = []
    world_stubs = {}
    stream_candidates = {}
    for name in self._sample_config.work_ids:
        obj = scene.get(name)
        wpos, _, rot, _, _ = obj.read_substep_kinematics(dt)
        pos = (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz)
        half = getattr(obj, "_cached_half_size", None) or obj.spec.parameters["half_size"]
        world_stubs[name] = {"position": wpos, "rotation": rot, "half_size": half}
        stub = {"position": pos, "rotation": rot, "half_size": half}
        entry = {
            "p": pos,
            "distance_to_leak": hypot(pos[0] - origin[0], pos[1] - origin[1]),
            "stream_hit": False,
        }
        if need_pool_verts:
            entry["pool_vertices"] = box_vertices(stub).tolist()
        if stream_active and witness_origins(origin, stream_half_xy, stream_distance, stub):
            stream_candidates[name] = len(items)
        items.append(entry)

    has_catch = self.has_catch_vessel()
    caught = False
    catch_capacity = 90
    flow_end = list(base.get("flow_end", (origin[0], origin[1], floor_z)))
    supply = None
    if stream_active and (stream_candidates or has_catch):
        if hasattr(scene, "get_ray_results") and getattr(scene, "rays", None):
            # Populate ALL footprint targets required by scene.get_ray_results with current
            # substep kinematics so partial target sets never raise or falsely mark wet.
            if supply_ray is not None:
                for extra in getattr(supply_ray, "footprint_targets", ()):
                    if extra not in world_stubs:
                        eobj = scene.get(extra)
                        epos, _, erot, _, _ = eobj.read_substep_kinematics(dt)
                        ehalf = (
                            getattr(eobj, "_cached_half_size", None)
                            or eobj.spec.parameters["half_size"]
                        )
                        world_stubs[extra] = {
                            "position": epos,
                            "rotation": erot,
                            "half_size": ehalf,
                        }
            rays = scene.get_ray_results(world_stubs, ray_ids=("supply",))
            supply = rays.get("supply")
            if supply is not None:
                flow_end = list(supply["position"])
                ray_confirmed = set(supply.get("footprint_entities", ()))
                if supply.get("entity_id"):
                    ray_confirmed.add(supply["entity_id"])
                for name, idx in stream_candidates.items():
                    if name in ray_confirmed:
                        items[idx]["stream_hit"] = True
        else:
            for idx in stream_candidates.values():
                items[idx]["stream_hit"] = True

    if has_catch:
        catch_obj = scene.get(self.config.catch_id)
        cpos, _, crot, _, _ = catch_obj.read_substep_kinematics(dt)
        c_local = (cpos[0] - ox, cpos[1] - oy, cpos[2] - oz)
        vessel = self.vessel_geometry(self.config.catch_id)
        cylindrical = vessel.get("shape") == "cylinder"
        capacity = (
            cylindrical_retained_capacity_ml(
                crot,
                radius=vessel["inner_radius_m"],
                height=vessel["rim_m"] - vessel["floor_m"],
            )
            if cylindrical
            else retained_capacity_ml(crot)
        )
        catch_capacity = min(90, capacity)
        if supply is not None:
            caught = (
                supply.get("entity_id") == self.config.catch_id
                and supply.get("part_id") == ("collision_floor" if cylindrical else "floor")
                and (
                    ray_enters_cylinder(
                        origin,
                        c_local,
                        crot,
                        radius=vessel["inner_radius_m"],
                        rim=vessel["rim_m"],
                    )
                    if cylindrical
                    else ray_enters_cup(origin, c_local, crot)
                )
            )
            if caught:
                flow_end[2] += model.caught * 1e-6 / vessel.get("section_area_m2", 0.048**2)
    flow_end[2] = min(origin[2], flow_end[2])
    substep_sample = {
        "items": items,
        "valve_angle_rad": angle,
        "valve_opening": opening,
        "caught": caught,
        "catch_capacity_ml": catch_capacity,
        "pool_surface_z": floor_z,
        "pool_origin_xy": list(origin[:2]),
        "flow_start": list(origin),
        "flow_end": flow_end,
    }
    model.advance(dt, substep_sample)
