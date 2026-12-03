"""Causal packed EHR sequence backbones (HybridGDN2 and CausalTransformer)."""

from __future__ import annotations

from apollo.core.errors import SpecError
from apollo.core.specs import ModelSpec
from apollo.modeling.backbones.causal_transformer import CausalTransformerBackbone
from apollo.modeling.backbones.hybrid_gdn2 import HybridGDN2Backbone


def build_backbone(spec: ModelSpec) -> CausalTransformerBackbone | HybridGDN2Backbone:
    """Instantiate the backbone requested by ``spec.backbone``."""
    if spec.backbone == "causal_transformer":
        return CausalTransformerBackbone(spec)
    if spec.backbone == "hybrid_gdn2":
        return HybridGDN2Backbone(spec)
    raise SpecError(f"Unsupported backbone {spec.backbone!r}")


__all__ = [
    "CausalTransformerBackbone",
    "HybridGDN2Backbone",
    "build_backbone",
]
