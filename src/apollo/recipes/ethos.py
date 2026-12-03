"""ETHOS / MEICAR paper-faithful recipe (decile numeric tokens + log time-delta rollouts)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo._kernels.binning import EthosTokenLayout
from apollo.core.specs import BackboneName, ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class ETHOS:
    """ETHOS / MEICAR tokenized decile + log-time-interval autoregressive EHR recipe."""

    name: str = "ethos"
    citation: str = "Renc et al., npj Digital Medicine 2024 (ETHOS) / MEICAR"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "causal_transformer"
    untie_lm_head: bool = False
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec expanding vocab with ``Q1..Q10`` & ``DT_*`` tokens."""
        layout = EthosTokenLayout(base_vocab_size=vocab_size)
        return ModelSpec.from_size(
            self.size,
            vocab_size=layout.total_vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="ethos",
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


@dataclass(frozen=True, slots=True, kw_only=True)
class MEICAR(ETHOS):
    """MEICAR tokenized EHR recipe (distinct registry name preventing benchmark collisions)."""

    name: str = "meicar"
    citation: str = "MEDS_EIC_AR / MEICAR tokenized EHR trajectory model"
