"""Self-contained paper-faithful EHR foundation model recipes (7-model causal zoo)."""

from __future__ import annotations

from typing import Any

from apollo.core.errors import SpecError
from apollo.core.protocols import Recipe
from apollo.recipes.cehrgpt import CEHRGPT
from apollo.recipes.clmbr import CLMBRT
from apollo.recipes.delphi import Delphi2M
from apollo.recipes.ethos import ETHOS, MEICAR
from apollo.recipes.every_query import EveryQuery
from apollo.recipes.motor import MOTOR
from apollo.recipes.unified_v2 import UnifiedV2, UnifiedV3, UnifiedV4

RECIPE_REGISTRY: dict[str, type[Any]] = {
    "unified_v2": UnifiedV2,
    "unified_v3": UnifiedV3,
    "unified_v4": UnifiedV4,
    "clmbr_t": CLMBRT,
    "motor": MOTOR,
    "cehr_gpt": CEHRGPT,
    "every_query": EveryQuery,
    "delphi_2m": Delphi2M,
    "ethos": ETHOS,
    "meicar": MEICAR,
}


def get_recipe(name: str, **kwargs: Any) -> Recipe:  # noqa: ANN401
    """Instantiate a registered paper recipe by canonical name."""
    key = name.strip().lower()
    if key not in RECIPE_REGISTRY:
        raise SpecError(f"Unknown recipe {name!r}; expected one of {sorted(RECIPE_REGISTRY)}")
    cls = RECIPE_REGISTRY[key]
    recipe: Recipe = cls(**kwargs)
    return recipe


__all__ = [
    "CEHRGPT",
    "CLMBRT",
    "ETHOS",
    "MEICAR",
    "MOTOR",
    "RECIPE_REGISTRY",
    "Delphi2M",
    "EveryQuery",
    "UnifiedV2",
    "UnifiedV3",
    "UnifiedV4",
    "get_recipe",
]
