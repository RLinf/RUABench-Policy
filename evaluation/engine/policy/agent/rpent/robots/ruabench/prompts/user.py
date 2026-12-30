"""Route user prompts to the selected RUABench robot profile."""

from robots.ruabench.prompts.system import uses_bimanual_prompt


def user_prompt(variables=None):
    if uses_bimanual_prompt(variables):
        from robots.ruabench.prompts.bimanual.user import user_prompt as profile_prompt
    else:
        from robots.ruabench.prompts.single.user import user_prompt as profile_prompt

    return profile_prompt(variables)
