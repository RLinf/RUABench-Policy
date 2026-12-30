from dataclasses import replace
from policy.vla.gr00t_wave01 import SPEC as upstream

SPEC = replace(upstream, entries={**upstream.entries, "fr3_sharpa": upstream.entries["arx5_dexterous"]})
