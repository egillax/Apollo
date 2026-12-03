"""PyTorch foundation models, packed batches, views, survival losses, and safetensors IO."""

from __future__ import annotations

from apollo.modeling.adapters import DownstreamClassifier, NullKeyEfficientProbing
from apollo.modeling.backbones import CausalTransformerBackbone, HybridGDN2Backbone, build_backbone
from apollo.modeling.embeddings import (
    AdaRMSNorm,
    ContinuousInputEmbedding,
    PeriodicNumericalEmbedding,
    RMSNorm,
    TimePLR,
)
from apollo.modeling.io import (
    load_adapter_state,
    load_checkpoint,
    save_adapter_state,
    save_checkpoint,
)
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.objectives import (
    HLGaussNumericHead,
    HurdleHLGaussDtHead,
    UnifiedPESurvivalHead,
)
from apollo.modeling.packing import PackedBatch, PackedBatchSampler, collate_packed
from apollo.modeling.survival import pe_competing_risk_loss_torch
from apollo.modeling.views import (
    ContinuousDownstreamDataset,
    ContinuousPretrainDataset,
    estimate_null_survival_stats,
)

__all__ = [
    "AdaRMSNorm",
    "ApolloFoundationModel",
    "CausalTransformerBackbone",
    "ContinuousDownstreamDataset",
    "ContinuousInputEmbedding",
    "ContinuousPretrainDataset",
    "DownstreamClassifier",
    "HLGaussNumericHead",
    "HurdleHLGaussDtHead",
    "HybridGDN2Backbone",
    "NullKeyEfficientProbing",
    "PackedBatch",
    "PackedBatchSampler",
    "PeriodicNumericalEmbedding",
    "RMSNorm",
    "TimePLR",
    "UnifiedPESurvivalHead",
    "build_backbone",
    "collate_packed",
    "estimate_null_survival_stats",
    "load_adapter_state",
    "load_checkpoint",
    "pe_competing_risk_loss_torch",
    "save_adapter_state",
    "save_checkpoint",
]
