"""Route system prompts to the selected RUABench robot profile."""

from robots.ruabench.prompts.single.system import COMMON, TIMING

__all__ = ["COMMON", "TIMING", "system_prompt", "uses_bimanual_prompt"]


def uses_bimanual_prompt(variables=None):
    values = variables or {}
    return bool(
        values.get("prompt_profile") in ("bimanual", "dexterous", "tactile")
        or values.get("bimanual")
        or values.get("dexterous")
        or values.get("tactile_feedback")
    )


def system_prompt(variables=None):
    if uses_bimanual_prompt(variables):
        from robots.ruabench.prompts.bimanual.system import bimanual_system_prompt

        return bimanual_system_prompt(variables)
    from robots.ruabench.prompts.single.system import system_prompt as single_system_prompt

    return single_system_prompt(variables)
