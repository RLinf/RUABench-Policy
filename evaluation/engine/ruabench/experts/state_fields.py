"""Read values from measured state using dotted paths."""


def field(state, path):
    value = state
    for key in path.split("."):
        value = value[int(key)] if isinstance(value, (list, tuple)) else value[key]
    return value
