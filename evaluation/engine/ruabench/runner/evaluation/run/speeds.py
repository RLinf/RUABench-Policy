"""Resolve evaluation speed names and aliases to runtime clock settings."""

from typing import Any

from ruabench.core.clock import normalize_difficulty_preset, resolve_difficulty_settings

# Canonical VLA evaluation matrix: offline + 3 online speed tiers (0.125x / 0.25x / 1.0x).
ONLINE_TIERS: tuple[str, ...] = ("relaxed", "easy", "realtime")
VLA_TIERS: tuple[str, ...] = ("offline", *ONLINE_TIERS)
SUPPORTED_TIERS: tuple[str, ...] = ("offline", "relaxed", "easy", "medium", "realtime")
SPEED_ALIASES: dict[str, str] = {
    "0.125x": "relaxed",
    "0.25x": "easy",
    "0.5x": "medium",
    "1x": "realtime",
    "1.0x": "realtime",
}
TIER_TAGS: dict[str, str] = {
    "offline": "offline",
    "relaxed": "relaxed-0.125x",
    "easy": "easy-0.25x",
    "medium": "medium-0.5x",
    "realtime": "realtime-1.0x",
}


def resolve_tier(value: str) -> dict[str, Any]:
    """Resolve an execution tier name/alias into canonical (difficulty, mode, time_scale, tag)."""
    normalized = SPEED_ALIASES.get(str(value).strip().lower(), value)
    canonical = normalize_difficulty_preset(normalized)
    if canonical not in SUPPORTED_TIERS:
        raise ValueError(
            f"unsupported evaluation tier {value!r}; choose from "
            "offline, relaxed (0.125x), easy (0.25x), realtime/hard (1.0x), or medium/middle (0.5x)"
        )
    mode, time_scale, preset = resolve_difficulty_settings(difficulty=canonical)
    return {
        "difficulty": preset,
        "mode": mode,
        "time_scale": time_scale,
        "tag": TIER_TAGS[preset],
    }
