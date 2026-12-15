"""CLMBR-T paper-faithful recipe (Steinberg et al. / FEMR autoregressive clinical code LM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo.core.specs import BackboneName, ModelSpec

# Full multi-head attention parity with FEMR CLMBR-T-base (12L, H=768, 12/12 MHA -> 84.96M)
_CLMBR_MHA_HEADS: dict[str, int] = {"tiny": 4, "35m": 8, "100m": 12, "300m": 16}


@dataclass(frozen=True, slots=True, kw_only=True)
class CLMBRT:
    """FEMR-faithful CLMBR-T autoregressive next-(code, decile) EHR foundation model recipe."""

    name: str = "clmbr_t"
    citation: str = "Steinberg et al., JBI 2021 / Wornow et al., NeurIPS 2023 (FEMR CLMBR-T)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "causal_transformer"
    untie_lm_head: bool = True
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec for ``vocab_size``."""
        mha_heads = _CLMBR_MHA_HEADS[self.size]
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="clmbr_t",
            backbone=self.backbone,
            num_kv_heads=mha_heads,
            use_time_bias=False,
            use_rope=True,
            use_age_rope=True,
            use_ada_rmsnorm=False,
            use_resformer=False,
            use_gen_dt=False,
            use_survival_head=False,
            untie_lm_head=self.untie_lm_head,
            compile_flex=self.compile_flex,
        )
