"""Unified foundation model registry dispatching all 7 Apollo v2 recipes."""

from __future__ import annotations

from apollo.core.errors import SpecError
from apollo.core.specs import ModelSpec
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.objectives.causal_lm import CausalLMFoundationModel
from apollo.modeling.objectives.delphi import DelphiFoundationModel
from apollo.modeling.objectives.every_query import EveryQueryFoundationModel
from apollo.modeling.objectives.motor import MotorFoundationModel

FoundationModel = (
    ApolloFoundationModel
    | CausalLMFoundationModel
    | MotorFoundationModel
    | EveryQueryFoundationModel
    | DelphiFoundationModel
)


def build_model(spec: ModelSpec) -> FoundationModel:
    """Instantiate the exact foundation model class for ``spec.recipe_name``."""
    name = spec.recipe_name
    if name in ("unified_v2", "unified_v3", "unified_v4"):
        return ApolloFoundationModel(spec)
    if name in ("clmbr_t", "cehr_gpt", "ethos"):
        return CausalLMFoundationModel(spec)
    if name == "motor":
        return MotorFoundationModel(spec)
    if name == "every_query":
        return EveryQueryFoundationModel(spec)
    if name == "delphi_2m":
        return DelphiFoundationModel(spec)
    raise SpecError(f"Unknown recipe_name in ModelSpec: {name!r}")
