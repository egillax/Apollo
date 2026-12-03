"""EveryQuery paper-faithful recipe (Chandak, McDermott et al., ICML 2026 / arXiv:2603.07900)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo.core.specs import BackboneName, ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class EveryQuery:
    """EveryQuery promptable task-conditioned EHR foundation model recipe."""

    name: str = "every_query"
    citation: str = "Chandak, McDermott et al., ICML 2026 (EveryQuery, arXiv:2603.07900)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "causal_transformer"
    horizons_days: tuple[float, ...] = (1.0, 7.0, 30.0, 180.0, 365.0, 1095.0)
    cens_weight: float = 0.25
    lm_weight: float = 0.0
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec for ``vocab_size``."""
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="every_query",
            backbone=self.backbone,
            use_time_bias=True,
            use_rope=True,
            use_ada_rmsnorm=False,
            use_resformer=False,
            use_gen_dt=False,
            use_survival_head=False,
            every_query_horizons_days=self.horizons_days,
            every_query_cens_weight=self.cens_weight,
            every_query_lm_weight=self.lm_weight,
            compile_flex=self.compile_flex,
        )
