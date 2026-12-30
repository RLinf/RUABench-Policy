"""Single- and dual-stamp scene setup and seeded document and clutter layouts."""


def sample_document(api, rng, pickup_region, target_extent):
    xy = [rng.uniform(-e, e) for e in target_extent]
    return dict(
        pickup=[*api.Region2D(*pickup_region).sample_xy(rng), 0.811],
        target=dict(
            xy_m=xy, yaw_rad=0.0, size_xy_m=list(api.TARGET_SIZE_M), containment="print_rectangle"
        ),
        document=dict(
            kind=rng.choice(api.DOCUMENTS),
            content_side="left" if xy[0] >= 0 else "right",
            target_extent_xy_m=list(target_extent),
            paper_edge_margin_m=api.EDGE_M,
        ),
    )


def distractor_pose(api, geometry, rng):
    axes = api.np.asarray(geometry["obb_half_axes_local_m"])
    orientations = (
        api.multiply(api.quat_from_yaw(yaw), geometry["broad_face_down_wxyz"])
        for yaw in (0, api.pi / 2)
    )
    orientation = min(
        orientations,
        key=lambda q: api.np.abs(axes @ api.np.array(api.rotation_matrix(q)).T).sum(0)[0],
    )
    orientation = api.multiply(
        api.quat_from_yaw(rng.uniform(-api.pi / 24, api.pi / 24)), orientation
    )
    rotation = api.np.array(api.rotation_matrix(orientation))
    extent = api.np.abs(axes @ rotation.T).sum(0)
    offset = rotation @ api.np.array(geometry["grasp_center_local_m"])
    return orientation, extent, offset


def stamp_bundle(api, code):
    return (
        api.asset_root()
        / "models/objects/embodiedgen_stamp/variants"
        / code.lower()
        / ("v4" if code == "S04" else "v2")
    )


def stamp_metadata(api, code):
    return api.json.loads((api.stamp_bundle(code) / "metadata.json").read_text())


def sample_episode(api, self, seed):
    self.begin_episode(seed)
    declared = api.configured_entities(self.task_id, self.config.entities)
    paper = next(e for e in declared if e.entity_id == "carrier0")
    papers = tuple(
        api.replace(
            paper,
            entity_id=f"carrier{i}",
            prim_path=f"/World/Assembly/carrier{i}",
            position=(
                0.13,
                self.config.first_paper_y_m - i * self.config.paper_spacing_m,
                0.845,
            ),
        )
        for i in range(self.config.paper_count)
    )
    self._set_entities(
        (*[e for e in declared if e.entity_id != "carrier0"], *papers),
        [
            dict(
                entity_id=e.entity_id,
                floor_part="body_floor",
                yaw_rad=0,
                moving=True,
                source=False,
            )
            for e in papers
        ],
        [(0, 0)],
        ["stamp"],
        seed,
    )
    self.ink_pattern = api.ink_pattern(str(self.paper_asset_bundle()))
    pickup = tuple(
        api.sample_document(
            self.rng, self.config.pickup_region_xy_m, self.config.target_xy_extent_m
        )["pickup"]
    )
    self.definitions = tuple(
        api.replace(e, position=pickup) if e.entity_id == "part0" else e for e in self.definitions
    )
    prestamped = set(self.rng.sample(range(self.config.paper_count), self.config.prestamped_count))
    self.papers = {}
    for i in range(self.config.paper_count):
        sample = api.sample_document(
            self.rng, self.config.pickup_region_xy_m, self.config.target_xy_extent_m
        )
        self.papers[f"carrier{i}"] = api.PaperState(
            target=sample["target"],
            document=sample["document"],
            prestamped=i in prestamped,
            mark_count=int(i in prestamped),
        )
    self._static_paper_state = None
    self.preset_ink_sent = set()
    self.sampled.update(
        stamp_variant=self.config.stamp_variant,
        stamp_initial_position_m=list(pickup),
        paper_size_xy_m=[0.21, 0.148],
        paper_model="rigid paper mounted to moving carrier",
        papers=[
            dict(
                entity_id=e.entity_id,
                position_m=list(e.position),
                prestamped=self.papers[e.entity_id].prestamped,
                target=api.deepcopy(self.papers[e.entity_id].target),
                document=api.deepcopy(self.papers[e.entity_id].document),
            )
            for e in self.definitions
            if e.entity_id in self.papers
        ],
    )
    self._sample_clutter(seed)
    bundle = self.paper_asset_bundle()
    self.definitions += (
        api.EntitySpec(
            "stamp_exit_line",
            "static",
            "template/compound",
            (0.15, float(self.config.departure_y_m), 0.842),
            dict(
                usd_path=str(bundle / "parts/exit_line.usd"),
                half_size=[0.14, 0.003, 0.0001],
            ),
            "/World/Assembly/stamp_exit_line",
        ),
    )


def scene_spec(api, owner, self):
    spec = super(owner, self).scene_spec()
    expected = {
        "part0": api.stamp_bundle(self.config.stamp_variant),
        "carrier0": self.paper_asset_bundle(),
    }
    from pathlib import Path

    for entity in spec.entities:
        if (
            entity.entity_id in expected
            and (expected[entity.entity_id] / "asset.usd").resolve()
            != Path(entity.parameters.get("usd_path", "")).resolve()
        ):
            raise ValueError(f"{api.public_task_id('W-U08')} geometry and selected frames disagree")
    entities = []
    for entity in spec.entities:
        if entity.entity_id in self.papers:
            paper = self.papers[entity.entity_id]
            params = api.deepcopy(entity.parameters)
            params["initial_subtree_poses"] = [
                dict(
                    paths=["moving/target_" + str(i) for i in range(7)],
                    translation_m=[*paper.target["xy_m"], 0],
                    yaw_rad=paper.target["yaw_rad"],
                )
            ]
            for kind in api.DOCUMENTS:
                params["initial_subtree_poses"].append(
                    dict(
                        paths=["moving/doc_" + kind],
                        translation_m=[
                            -0.065 if paper.document["content_side"] == "left" else 0.065,
                            0,
                            0 if kind == paper.document["kind"] else -1,
                        ],
                        yaw_rad=0.0,
                    )
                )
            entity = api.replace(entity, parameters=params)
        elif entity.entity_id == "part0":
            entity = api.replace(
                entity,
                parameters={
                    **entity.parameters,
                    "support_contacts": list(self.papers),
                    "simplify_convex_collider": True,
                    "preserve_collider_names": list(self.stamp_info["print_colliders"]),
                },
            )
        entities.append(entity)
    return api.replace(spec, entities=tuple(entities))


def sample_clutter(api, self, seed):
    rng = self.rng
    self.clutter = []
    pool = list(self.config.get("clutter_assets", ()))
    if not pool:
        return
    categories = sorted({item.category for item in pool})
    selected_categories = rng.sample(categories, rng.randint(3, 4))
    candidates = [item for item in pool if item.category in selected_categories]
    chosen = [
        rng.choice([item for item in candidates if item.category == category])
        for category in selected_categories
    ]
    remaining = [item for item in candidates if item not in chosen]
    chosen += rng.sample(
        remaining, min(len(remaining), rng.randint(*self.config.clutter_count) - len(chosen))
    )
    occupied = []
    stamp = next(e for e in self.definitions if e.entity_id == "part0")
    grasp_clearance = api.np.array([0.035, 0.055])
    occupied.append((api.np.array(stamp.position[:2]), grasp_clearance))
    near_count = rng.randint(1, 2)
    self.sampled["stamp_pickup_region_xy_m"] = list(self.config.pickup_region_xy_m)
    self.sampled["stamp_grasp_clearance_xy_m"] = grasp_clearance.tolist()
    entities = []
    for i, item in enumerate(chosen):
        path = api.asset_root().parent / item.asset
        geometry = api.json.loads(path.with_name("metadata.json").read_text())["geometry"]
        orientation, extent, offset = api._distractor_pose(geometry, rng)
        for _ in range(2000):
            y_bounds = (-0.82 + extent[1], 0.82 - extent[1])
            if i < near_count:
                y_bounds = (
                    max(y_bounds[0], stamp.position[1] - 0.22),
                    min(y_bounds[1], stamp.position[1] + 0.22),
                )
            xy = api.np.array(
                [rng.uniform(-0.39 + extent[0], -0.105 - extent[0]), rng.uniform(*y_bounds)]
            )
            if i < near_count and api.np.linalg.norm(xy - stamp.position[:2]) > 0.23:
                continue
            if all(
                api.np.any(api.np.abs(xy - center) > extent[:2] + half + 0.012)
                for center, half in occupied
            ):
                break
        else:
            raise ValueError("No clear tabletop position for stamp-task clutter")
        position = api.np.array([*xy, 0.802 + extent[2]]) - offset
        data = api.OmegaConf.to_container(api.OmegaConf.load(path), resolve=True)
        params = data["parameters"]
        rigid_props = dict(params.get("rigid_properties", {}))
        rigid_props.setdefault("enable_ccd", False)
        params.update(
            usd_path=str((path.parent / params["usd_path"]).resolve()),
            initial_orientation_wxyz=orientation,
            passive_contacts=True,
            collider_contacts=False,
            simplify_convex_collider=True,
            allow_sleep=True,
            solver_position_iteration_count=2,
            solver_velocity_iteration_count=1,
            rigid_properties=rigid_props,
        )
        name = f"clutter{i}"
        entities.append(
            api.EntitySpec(
                name,
                "movable",
                data["asset_id"],
                tuple(map(float, position)),
                params,
                "/World/Assembly/" + name,
            )
        )
        self.clutter.append(
            dict(
                entity_id=name,
                kind=item.kind,
                category=item.category,
                asset=item.asset,
                center_xy_m=xy.tolist(),
                half_extent_m=extent.tolist(),
                position_m=position.tolist(),
                orientation_wxyz=list(orientation),
            )
        )
        occupied.append((xy, extent[:2]))
    self.definitions += tuple(entities)
    self.sampled["clutter"] = api.deepcopy(self.clutter)


def dual_sample_episode(api, self, seed):
    self.begin_episode(seed)
    declared = api.configured_entities(self.task_id, self.config.entities)
    paper = next(e for e in declared if e.entity_id == "carrier0")
    pickup = tuple(
        api.sample_document(
            self.rng, self.config.pickup_region_xy_m, self.config.target_xy_extent_m
        )["pickup"]
    )
    prestamped = set(self.rng.sample(range(self.config.paper_count), self.config.prestamped_count))
    papers = tuple(
        api.replace(
            paper,
            entity_id=f"carrier{i}",
            prim_path=f"/World/Assembly/carrier{i}",
            position=(
                0.13,
                self.config.first_paper_y_m - i * self.config.paper_spacing_m,
                0.845,
            ),
        )
        for i in range(self.config.paper_count)
    )
    self._set_entities(
        (*[e for e in declared if e.entity_id != "carrier0"], *papers),
        [
            dict(
                entity_id=e.entity_id,
                floor_part="body_floor",
                yaw_rad=0,
                moving=True,
                source=False,
            )
            for e in papers
        ],
        [(0, 0)],
        ["stamp"],
        seed,
    )
    self.ink_pattern = api.ink_pattern(str(self.paper_asset_bundle()))
    self.definitions = tuple(
        api.replace(e, position=pickup) if e.entity_id == "part0" and not self.dual_stamps else e
        for e in self.definitions
    )
    self.papers = {}
    for i in range(self.config.paper_count):
        sample = api.sample_document(
            self.rng, self.config.pickup_region_xy_m, self.config.target_xy_extent_m
        )
        self.papers[f"carrier{i}"] = api.PaperState(
            target=sample["target"],
            document=sample["document"],
            prestamped=i in prestamped,
            mark_count=int(i in prestamped),
        )
    self._static_paper_state = None
    self.preset_ink_sent = set()
    self.stamp_assignments = (
        dict(
            zip(
                (name for name, paper in self.papers.items() if not paper.prestamped),
                self.stamp_ids,
                strict=True,
            )
        )
        if self.dual_stamps
        else {}
    )
    self.sampled.update(
        stamp_variant=self.config.stamp_variant,
        stamp_initial_position_m=list(
            next(e.position for e in self.definitions if e.entity_id == "part0")
        ),
        paper_size_xy_m=[0.21, 0.148],
        paper_model="rigid paper mounted to moving carrier",
        papers=[
            dict(
                entity_id=e.entity_id,
                position_m=list(e.position),
                prestamped=self.papers[e.entity_id].prestamped,
                target=api.deepcopy(self.papers[e.entity_id].target),
                document=api.deepcopy(self.papers[e.entity_id].document),
            )
            for e in self.definitions
            if e.entity_id in self.papers
        ],
    )
    if self.dual_stamps:
        self.sampled["stamp_assignments"] = dict(self.stamp_assignments)
        self.sampled["stamp_initial_positions_m"] = {
            e.entity_id: list(e.position) for e in self.definitions if e.entity_id in self.stamp_ids
        }
    self._sample_clutter(seed)
    bundle = self.paper_asset_bundle()
    self.definitions += (
        api.EntitySpec(
            "stamp_exit_line",
            "static",
            "template/compound",
            (0.15, float(self.config.departure_y_m), 0.842),
            dict(
                usd_path=str(bundle / "parts/exit_line.usd"),
                half_size=[0.14, 0.003, 0.0001],
            ),
            "/World/Assembly/stamp_exit_line",
        ),
    )


def dual_scene_spec(api, self):
    spec = api.AssemblyTask.scene_spec(self)
    expected = {
        **{name: api.stamp_bundle(self.config.stamp_variant) for name in self.stamp_ids},
        "carrier0": self.paper_asset_bundle(),
    }
    from pathlib import Path

    for entity in spec.entities:
        if (
            entity.entity_id in expected
            and (expected[entity.entity_id] / "asset.usd").resolve()
            != Path(entity.parameters.get("usd_path", "")).resolve()
        ):
            raise ValueError(f"{api.public_task_id('W-U08')} geometry and selected frames disagree")
    entities = []
    for entity in spec.entities:
        if entity.entity_id in self.papers:
            paper = self.papers[entity.entity_id]
            params = api.deepcopy(entity.parameters)
            params["initial_subtree_poses"] = [
                dict(
                    paths=["moving/target_" + str(i) for i in range(7)],
                    translation_m=[*paper.target["xy_m"], 0],
                    yaw_rad=paper.target["yaw_rad"],
                )
            ]
            for kind in api.DOCUMENTS:
                params["initial_subtree_poses"].append(
                    dict(
                        paths=["moving/doc_" + kind],
                        translation_m=[
                            -0.065 if paper.document["content_side"] == "left" else 0.065,
                            0,
                            0 if kind == paper.document["kind"] else -1,
                        ],
                        yaw_rad=0.0,
                    )
                )
            if self.dual_stamps:
                base_excl = list(params.get("excluded_entity_collisions", ()))
                other_carriers = [p for p in self.papers if p != entity.entity_id]
                params["excluded_entity_collisions"] = list(
                    dict.fromkeys([*base_excl, *other_carriers])
                )
            entity = api.replace(entity, parameters=params)
        elif entity.entity_id in self.stamp_ids:
            entity = api.replace(
                entity,
                parameters={**entity.parameters, "support_contacts": list(self.papers)},
            )
        entities.append(entity)
    return api.replace(spec, entities=tuple(entities))


def dual_sample_clutter(api, self, seed):
    rng = self.rng
    self.clutter = []
    pool = list(self.config.get("clutter_assets", ()))
    if not pool:
        return
    categories = sorted({item.category for item in pool})
    selected_categories = rng.sample(categories, rng.randint(3, 4))
    candidates = [item for item in pool if item.category in selected_categories]
    chosen = [
        rng.choice([item for item in candidates if item.category == category])
        for category in selected_categories
    ]
    remaining = [item for item in candidates if item not in chosen]
    chosen += rng.sample(
        remaining, min(len(remaining), rng.randint(*self.config.clutter_count) - len(chosen))
    )
    occupied = []
    stamp = next(e for e in self.definitions if e.entity_id == "part0")
    grasp_clearance = api.np.array([0.035, 0.055])
    occupied.extend(
        (api.np.array(e.position[:2]), grasp_clearance)
        for e in self.definitions
        if e.entity_id in self.stamp_ids
    )
    if self.dual_stamps:
        # Reserve twin tabletop ARX5 pedestals/bases so clutter never clips either base.
        base_half = api.np.array([0.145, 0.145])
        occupied.extend(
            [
                (api.np.array([-0.30, -0.24]), base_half),
                (api.np.array([-0.30, 0.24]), base_half),
            ]
        )
    near_count = rng.randint(1, 2)
    near_y_span = 0.40 if self.dual_stamps else 0.22
    near_radius = 0.42 if self.dual_stamps else 0.23
    self.sampled["stamp_pickup_region_xy_m"] = list(self.config.pickup_region_xy_m)
    self.sampled["stamp_grasp_clearance_xy_m"] = grasp_clearance.tolist()
    entities = []
    for i, item in enumerate(chosen):
        path = api.asset_root().parent / item.asset
        geometry = api.json.loads(path.with_name("metadata.json").read_text())["geometry"]
        orientation, extent, offset = api._distractor_pose(geometry, rng)
        for attempt in range(2000):
            near = i < near_count and (not self.dual_stamps or attempt < 1500)
            y_bounds = (-0.82 + extent[1], 0.82 - extent[1])
            if near:
                y_bounds = (
                    max(y_bounds[0], stamp.position[1] - near_y_span),
                    min(y_bounds[1], stamp.position[1] + near_y_span),
                )
            xy = api.np.array(
                [rng.uniform(-0.39 + extent[0], -0.105 - extent[0]), rng.uniform(*y_bounds)]
            )
            if near and api.np.linalg.norm(xy - stamp.position[:2]) > near_radius:
                continue
            if all(
                api.np.any(api.np.abs(xy - center) > extent[:2] + half + 0.012)
                for center, half in occupied
            ):
                break
        else:
            raise ValueError("No clear tabletop position for stamp-task clutter")
        position = api.np.array([*xy, 0.802 + extent[2]]) - offset
        data = api.OmegaConf.to_container(api.OmegaConf.load(path), resolve=True)
        params = data["parameters"]
        if self.dual_stamps:
            params.update(
                usd_path=str((path.parent / params["usd_path"]).resolve()),
                initial_orientation_wxyz=orientation,
                allow_sleep=True,
                passive_contacts=True,
                robot_contact=False,
                collider_contacts=False,
                simplify_convex_collider=True,
                solver_position_iteration_count=1,
                solver_velocity_iteration_count=1,
                rigid_properties={"enable_ccd": False},
            )
        else:
            rigid_props = dict(params.get("rigid_properties", {}))
            rigid_props.setdefault("enable_ccd", False)
            params.update(
                usd_path=str((path.parent / params["usd_path"]).resolve()),
                initial_orientation_wxyz=orientation,
                passive_contacts=True,
                collider_contacts=False,
                simplify_convex_collider=True,
                allow_sleep=True,
                solver_position_iteration_count=2,
                solver_velocity_iteration_count=1,
                rigid_properties=rigid_props,
            )
        name = f"clutter{i}"
        entities.append(
            api.EntitySpec(
                name,
                "movable",
                data["asset_id"],
                tuple(map(float, position)),
                params,
                "/World/Assembly/" + name,
            )
        )
        self.clutter.append(
            dict(
                entity_id=name,
                kind=item.kind,
                category=item.category,
                asset=item.asset,
                center_xy_m=xy.tolist(),
                half_extent_m=extent.tolist(),
                position_m=position.tolist(),
                orientation_wxyz=list(orientation),
            )
        )
        occupied.append((xy, extent[:2]))
    self.definitions += tuple(entities)
    self.sampled["clutter"] = api.deepcopy(self.clutter)
