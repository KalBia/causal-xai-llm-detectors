"""Intervention factory."""

from .base import Intervention
from .deletion import Deletion
from .replacement import Replacement


def build_interventions(cfg: dict, names: list[str] | None = None, detector=None) -> dict[str, Intervention]:
    avail = {
        "deletion": Deletion,
        "replacement": lambda: Replacement(max_length=getattr(detector, "max_length", None)),
    }
    return {n: avail[n]() for n in names or cfg["interventions"]}
