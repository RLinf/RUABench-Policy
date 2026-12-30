"""Select timing from the borrowed server before official RPent renders prompts."""

import hashlib
import json
from types import SimpleNamespace

import pytest
from robots.ruabench import robot_spec
from robots.ruabench.prompts.code_policy import code_system_prompt
from robots.ruabench.prompts.system import system_prompt
from robots.ruabench.prompts.user import user_prompt


def test_only_timing_section_differs_between_modes():
    paused = system_prompt({"timing_mode": "offline"})
    live = system_prompt({"timing_mode": "realtime"})
    assert paused.keys() == live.keys()
    assert [key for key in paused if paused[key] != live[key]] == ["TIMING"]
    assert user_prompt({"timing_mode": "offline"}) == user_prompt({"timing_mode": "realtime"})


@pytest.mark.parametrize("mode", ["offline", "realtime"])
def test_official_lifecycle_selects_mode_without_observing_or_starting_episode(
    monkeypatch, tmp_path, mode
):
    calls = []

    class MetadataServer:
        def call(self, method, **kwargs):
            calls.append(method)
            assert method == "env.get_env_meta"  # No observe/reset/execute during setup.
            return {"mode": mode}

    server = MetadataServer()
    monkeypatch.setattr(robot_spec, "make_rpc_client", lambda endpoint, env_id=0: server)
    monkeypatch.setattr(robot_spec, "wait_for_ready", lambda *args, **kwargs: None)
    args = SimpleNamespace(
        planner="codex", explore=False, output_dir=str(tmp_path), env_endpoint="http://test"
    )
    spec = robot_spec.get_robot_spec()
    config = spec.parse_config(args)
    spec.prepare_memory(args, config)
    rendered = spec.prompts.render("system", variables=config.prompt_vars)
    assert robot_spec.TIMING[mode] in rendered
    assert robot_spec.TIMING["realtime" if mode == "offline" else "offline"] not in rendered
    assert config.task_desc["timing_mode"] == mode
    daemons, runtime = spec.init_runtime(args, tmp_path, None, None)
    assert not daemons
    assert runtime["rpc"] is server and runtime["metadata"]["mode"] == mode
    assert calls == ["env.get_env_meta", "env.get_env_meta"]


def test_replaced_server_cannot_silently_change_prompt_timing(monkeypatch, tmp_path):
    monkeypatch.setattr(
        robot_spec, "_connect", lambda endpoint, env_id=0: (object(), {"mode": "realtime"})
    )
    args = SimpleNamespace(env_endpoint="http://test", _ruabench_prompt_mode="offline")
    with pytest.raises(ValueError, match="changed after prompt"):
        robot_spec._init_runtime(args, tmp_path, None, None)


@pytest.mark.parametrize("mode", [None, "invalid"])
def test_unknown_mode_is_not_silently_assumed(monkeypatch, tmp_path, mode):
    with pytest.raises(ValueError, match="timing_mode"):
        system_prompt({"timing_mode": mode})
    monkeypatch.setattr(
        robot_spec, "_connect", lambda endpoint, env_id=0: (object(), {"mode": mode})
    )
    args = SimpleNamespace(
        planner="codex", explore=False, output_dir=str(tmp_path), env_endpoint="http://test"
    )
    with pytest.raises(ValueError, match="must report mode"):
        robot_spec._prepare_memory(args, robot_spec._parse_config(args))


def test_code_mode_prepares_and_renders_without_task_memory(monkeypatch, tmp_path):
    pytest.importorskip("rpent.code_policy")
    from rpent.cli.policy import configure_policy

    metadata = {"mode": "offline", "tactile_feedback": True}
    monkeypatch.setattr(robot_spec, "_connect", lambda endpoint, env_id=0: (object(), metadata))
    args = SimpleNamespace(
        planner="codex",
        explore=False,
        output_dir=str(tmp_path),
        env_endpoint="http://test",
        policy_mode="code",
        no_am=True,
    )
    spec = robot_spec.get_robot_spec()
    config = configure_policy(spec.parse_config(args), args)
    assert spec.supports_no_am and not config.use_memory
    assert args._ruabench_prompt_mode == "offline"
    assert args._ruabench_tactile_feedback
    assert "memory_dir" not in config.prompt_vars
    prompt_vars = {**config.prompt_vars, "code_policy_api": ""}
    assert "robo.hand_quat" in spec.prompts.render("system", variables=prompt_vars)
    assert "robo.observe()" in spec.prompts.render("user", variables=config.prompt_vars)
    _, runtime = spec.init_runtime(args, tmp_path, None, None)
    assert runtime["metadata"] == metadata


def _prompt_digest(prompt):
    return hashlib.sha256(json.dumps(prompt, ensure_ascii=False).encode()).hexdigest()


@pytest.mark.parametrize(
    ("mode", "baseline_digest"),
    [
        ("offline", "7d0a2eb7e19b7db33bebe15a151d82e8cf83f72ffe7139ea7f59cfead0d02fca"),
        ("realtime", "045d4e725243e34dd3179f0ee5eb98cc2c0a455da289766a1b72be34e82291ee"),
    ],
)
def test_single_arm_prompt_matches_clean_code_verbatim(mode, baseline_digest):
    prompt = system_prompt({"timing_mode": mode})
    assert _prompt_digest(prompt) == baseline_digest  # 901faa7d0b
    assert system_prompt({"timing_mode": mode, "prompt_profile": "single"}) == prompt
    text = " ".join(prompt.values())
    assert all(word not in text for word in ("move_dual", "arm_id", "set_hand"))
    assert "TACTILE FEEDBACK" not in prompt


@pytest.mark.parametrize(
    ("mode", "profile", "baseline_digest"),
    [
        (
            "realtime",
            {"prompt_profile": "bimanual"},
            "95d300825bde6e8ef86bcdc8b1bb44c9d914cc8a8cb39113395cdaff7f6399b2",
        ),
        (
            "offline",
            {"tactile_feedback": True},
            "484d9005627d4b77e0f6981fe486956581ae4b42c18f69cf9fa5b6fa2c13cb28",
        ),
    ],
)
def test_opted_in_prompt_matches_bimanual_core_verbatim(mode, profile, baseline_digest):
    prompt = system_prompt({"timing_mode": mode, **profile})
    assert _prompt_digest(prompt) == baseline_digest  # 62fbc96a49
    text = " ".join(prompt.values())
    assert all(word in text for word in ("move_dual", "arm_id", "hand_quat"))
    assert ("TACTILE FEEDBACK" in prompt) == bool(profile.get("tactile_feedback"))


@pytest.mark.parametrize(
    ("task_id", "robot_metadata", "expected_profile"),
    [
        ("C-TR-01", {"robot_id": "panda"}, "single"),
        ("B-COFFEE-01", {"arms": {"left": {}, "right": {}}}, "bimanual"),
        (
            "DX-EGG-01",
            {"robot_profile": "arx5_sharpa", "supports_gripper_width": False},
            "bimanual",
        ),
    ],
)
@pytest.mark.parametrize("borrowed", [False, True])
def test_episode_selects_prompt_profile(
    tmp_path, monkeypatch, task_id, robot_metadata, expected_profile, borrowed
):
    args = SimpleNamespace(
        planner="codex",
        explore=False,
        output_dir=str(tmp_path),
        task=None if borrowed else task_id,
        env_endpoint="http://test" if borrowed else None,
    )

    def connect(endpoint, env_id):
        assert borrowed
        return object(), {"mode": "realtime", "task_id": task_id, **robot_metadata}

    monkeypatch.setattr(robot_spec, "_connect", connect)
    config = robot_spec._parse_config(args)
    robot_spec._configure_episode(args, config)
    assert config.task_desc["task_id"] == task_id
    assert config.prompt_vars["prompt_profile"] == expected_profile
    assert ("move_dual" in " ".join(system_prompt(config.prompt_vars).values())) == (
        expected_profile == "bimanual"
    )


def test_owned_config_uses_declared_robot_and_simulation(tmp_path):
    from robots.ruabench.environment.runtime import episode_args

    path = tmp_path / "task.yaml"
    path.write_text(
        "task_id: C-TR-01\n"
        "defaults:\n  robot: arx5_sharpa.yaml\n"
        "overrides:\n  simulation:\n    tactile_feedback: true\n"
    )
    args = SimpleNamespace(
        planner="codex", explore=False, output_dir=str(tmp_path), env_endpoint=None, config=path
    )
    config = robot_spec._parse_config(args)
    robot_spec._configure_episode(args, config)
    assert config.task_desc["task_id"] == "C-TR-01"
    assert config.prompt_vars["prompt_profile"] == "bimanual"
    assert config.prompt_vars["tactile_feedback"] is True
    assert episode_args(args, tmp_path)[:4] == ["--config", str(path), "--seed", "0"]
    assert "TACTILE FEEDBACK" in system_prompt(config.prompt_vars)


@pytest.mark.parametrize("mode", ["offline", "realtime"])
@pytest.mark.parametrize(
    ("profile", "dual"),
    [
        ({"prompt_profile": "single"}, False),
        ({"prompt_profile": "bimanual"}, True),
        ({"prompt_profile": "dexterous"}, True),
        ({"prompt_profile": "tactile", "tactile_feedback": True}, True),
        ({"tactile_feedback": True}, True),
    ],
)
def test_code_and_user_prompts_use_the_selected_profile(mode, profile, dual):
    variables = {"timing_mode": mode, "policy_mode": "code", **profile}
    code = code_system_prompt(variables)
    user = user_prompt(variables)
    text = " ".join(code.values())
    for token in ("move_dual", "arm_id", "set_hand", "grasp_hand", "Sharpa"):
        assert (token in text) is dual
        assert token not in user
    assert ("arms=" in user) is dual
    assert ("tactile=" in user) is dual
    assert "robo.observe()" in user and "obs['depth_available']" in user
    assert ("Tactile feedback and dexterous grasping" in code) == bool(
        profile.get("tactile_feedback")
    )
