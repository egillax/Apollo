"""MOTOR paper-faithful recipe (Steinberg et al., ICLR 2024; FEMR SurvivalCLMBRTask)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo.core.specs import MOTOR_DEFAULT_EDGES_DAYS, BackboneName, ModelSpec

_MOTOR_DEFAULT_RANK: dict[str, int] = {
    "tiny": 64,
    "35m": 256,
    "100m": 512,
    "300m": 512,
}

_MOTOR_MHA_HEADS: dict[str, int] = {
    "tiny": 4,
    "35m": 8,
    "100m": 12,
    "300m": 16,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class MOTOR:
    """MOTOR time-to-event survival foundation model with Age-RoPE, MHA & OMOP ontology rollup."""

    name: str = "motor"
    citation: str = "Steinberg et al., ICLR 2024 (MOTOR: A Time-To-Event Foundation Model)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "causal_transformer"
    hierarchical: bool = True
    edges_days: tuple[float, ...] = MOTOR_DEFAULT_EDGES_DAYS
    data_driven_bins: bool = True
    surv_rank: int | None = None
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec for ``vocab_size``."""
        rank = (
            int(self.surv_rank)
            if self.surv_rank is not None
            else _MOTOR_DEFAULT_RANK.get(self.size, 512)
        )
        mha_heads = _MOTOR_MHA_HEADS.get(self.size, 12)
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="motor",
            backbone=self.backbone,
            num_kv_heads=mha_heads,
            use_time_bias=False,
            use_rope=True,
            use_age_rope=True,
            use_ada_rmsnorm=False,
            use_resformer=False,
            use_gen_dt=False,
            use_survival_head=True,
            surv_n_bins=len(self.edges_days) - 1,
            surv_edges_days=self.edges_days,
            surv_rank=rank,
            surv_tempered=False,
            motor_hierarchical=self.hierarchical,
            motor_data_driven_bins=self.data_driven_bins,
            compile_flex=self.compile_flex,
        )
