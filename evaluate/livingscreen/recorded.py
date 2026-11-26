"""Resolve result paths through the optional result-store index."""

from evaluate.common.paths import resolve_recorded


def recorded_path(path):
    return resolve_recorded(path)
