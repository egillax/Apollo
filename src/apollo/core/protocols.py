"""Orthogonal protocol interfaces decoupling views, backbones, foundation models, and recipes."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class TimelineView(Protocol):
    """Dataset view rendering raw patient slices into packed model-ready dictionaries."""

    exact_lens: Any

    def __len__(self) -> int:
        """Return total number of patient chunks or cohort rows in this view."""
        ...

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Render a single patient chunk or causal cohort prefix into per-token arrays."""
        ...


@runtime_checkable
class Backbone(Protocol):
    """Pure causal sequence mixer mapping packed embeddings to hidden states."""

    @property
    def hidden_size(self) -> int:
        """Residual stream dimensionality."""
        ...

    def forward_packed(
        self,
        x0: Any,  # noqa: ANN401
        *,
        time_min: Any,  # noqa: ANN401
        ts_pos_id: Any,  # noqa: ANN401
        cu_seqlens: Any,  # noqa: ANN401
        doc_ids: Any,  # noqa: ANN401
        c_t: Any = None,  # noqa: ANN401
        dt_min: Any = None,  # noqa: ANN401
        is_prefix_1d: Any = None,  # noqa: ANN401
        age_days: Any = None,  # noqa: ANN401
        tie_key_age: Any = None,  # noqa: ANN401
        tie_tgt_age: Any = None,  # noqa: ANN401
        tie_has_earlier: Any = None,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Run packed variable-length forward pass without cross-patient leakage."""
        ...


@runtime_checkable
class PretrainObjective(Protocol):
    """Self-supervised foundation model exposing causal encoding and pretraining loss."""

    spec: Any
    backbone: Any

    def encode(self, batch: Any, *, return_x0: bool = False) -> Any:  # noqa: ANN401
        """Encode a packed batch into causal hidden states."""
        ...

    def pretrain_loss(
        self,
        batch: Any,  # noqa: ANN401
        *,
        surv_weight: float = 1.0,
    ) -> tuple[Any, dict[str, float]]:
        """Return scalar loss tensor and detached component metric dictionary."""
        ...


@runtime_checkable
class DownstreamAdapter(Protocol):
    """Downstream readout adapter producing binary or competing-risk logits."""

    def forward_logits(self, batch: Any, *, frozen_backbone: bool = False) -> Any:  # noqa: ANN401
        """Compute downstream task logits from a packed causal batch."""
        ...

    def probe_head_modules(self) -> list[Any]:
        """Return trainable probe head modules persisted as safetensors adapter state."""
        ...


@runtime_checkable
class Recipe(Protocol):
    """Self-contained paper-faithful recipe wiring view, backbone, and objective specs."""

    @property
    def name(self) -> str:
        """Short identifier of this recipe."""
        ...

    @property
    def citation(self) -> str:
        """Primary peer-reviewed citation for this recipe."""
        ...

    def build_model_spec(self, vocab_size: int) -> Any:  # noqa: ANN401
        """Return the concrete ``ModelSpec`` configured for ``vocab_size``."""
        ...
