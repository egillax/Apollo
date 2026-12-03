"""Delphi-2M paper-faithful recipe (Shmatko et al., Nature 2025 — competing-risk hazard GPT)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo.core.specs import BackboneName, ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class Delphi2M:
    """Delphi-2M continuous-age competing-risk exponential hazard EHR foundation model."""

    name: str = "delphi_2m"
    citation: str = "Shmatko et al., Nature 2025 (Learning the natural history of human disease)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "causal_transformer"
    t_min_days: float = 0.0
    no_event_gap_days: float = 1826.25
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec (+1 ``no-event`` gap-padding token)."""
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size + 1,
            base_vocab_size=vocab_size,
            recipe_name="delphi_2m",
            backbone=self.backbone,
            use_time_bias=False,
            use_rope=False,
            use_ada_rmsnorm=False,
            use_resformer=False,
            use_gen_dt=False,
            use_survival_head=False,
            untie_lm_head=False,
            delphi_t_min_days=self.t_min_days,
            delphi_no_event_gap_days=self.no_event_gap_days,
            compile_flex=self.compile_flex,
        )
