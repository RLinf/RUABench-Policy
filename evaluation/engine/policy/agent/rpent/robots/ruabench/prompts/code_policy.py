"""Route code policy prompts to the selected RUABench robot profile."""

from robots.ruabench.prompts.system import uses_bimanual_prompt


def code_system_prompt(variables=None) -> dict[str, str]:
    if uses_bimanual_prompt(variables):
        from robots.ruabench.prompts.bimanual.code_policy import code_system_prompt as profile_prompt
    else:
        from robots.ruabench.prompts.single.code_policy import code_system_prompt as profile_prompt

    return profile_prompt(variables)
