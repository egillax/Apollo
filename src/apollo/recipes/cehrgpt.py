"""CEHR-GPT paper-faithful recipe (Pang et al., 2024 — visit-structured GPT + [ATT] tokens)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo._kernels.visits import CehrGptTokenLayout
from apollo.core.specs import BackboneName, ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class CEHRGPT:
    """CEHR-GPT autoregressive visit-structured EHR foundation model recipe."""

    name: str = "cehr_gpt"
    citation: str = "Pang et al., 2024 (CEHR-GPT: Generating Electronic Health Records)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "causal_transformer"
    att_granularity: Literal["compact", "fine"] = "compact"
    untie_lm_head: bool = False
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec expanding vocab with ``[VS]/[VE]/[ATT]`` tokens."""
        layout = CehrGptTokenLayout(base_vocab_size=vocab_size, granularity=self.att_granularity)
        return ModelSpec.from_size(
            self.size,
            vocab_size=layout.total_vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="cehr_gpt",
            backbone=self.backbone,
            use_time_bias=False,
            use_rope=True,
            use_ada_rmsnorm=False,
            use_resformer=False,
            use_gen_dt=False,
            use_survival_head=False,
            untie_lm_head=self.untie_lm_head,
            cehrgpt_att_granularity=self.att_granularity,
            compile_flex=self.compile_flex,
        )
