"""CLMBR-T paper-faithful recipe (Steinberg et al. / FEMR autoregressive clinical code LM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo.core.specs import BackboneName, ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class CLMBRT:
    """CLMBR-T autoregressive next-code EHR foundation model recipe."""

    name: str = "clmbr_t"
    citation: str = "Steinberg et al., JBI 2021 / FEMR CLMBR-T"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "causal_transformer"
    untie_lm_head: bool = False
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec for ``vocab_size``."""
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="clmbr_t",
            backbone=self.backbone,
            use_time_bias=False,
            use_rope=True,
            use_ada_rmsnorm=False,
            use_resformer=False,
            use_gen_dt=False,
            use_survival_head=False,
            untie_lm_head=self.untie_lm_head,
            compile_flex=self.compile_flex,
        )
