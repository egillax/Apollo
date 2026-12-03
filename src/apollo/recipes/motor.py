"""MOTOR paper-faithful recipe (Steinberg et al., ICLR 2024; FEMR SurvivalCLMBRTask)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo.core.specs import MOTOR_DEFAULT_EDGES_DAYS, BackboneName, ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class MOTOR:
    """MOTOR time-to-event survival foundation model with OMOP ontology rollup."""

    name: str = "motor"
    citation: str = "Steinberg et al., ICLR 2024 (MOTOR: A Time-To-Event Foundation Model)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "causal_transformer"
    hierarchical: bool = True
    edges_days: tuple[float, ...] = MOTOR_DEFAULT_EDGES_DAYS
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec for ``vocab_size``."""
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="motor",
            backbone=self.backbone,
            use_time_bias=False,
            use_rope=True,
            use_ada_rmsnorm=False,
            use_resformer=False,
            use_gen_dt=False,
            use_survival_head=True,
            surv_n_bins=len(self.edges_days) - 1,
            surv_edges_days=self.edges_days,
            surv_tempered=False,
            motor_hierarchical=self.hierarchical,
            compile_flex=self.compile_flex,
        )
