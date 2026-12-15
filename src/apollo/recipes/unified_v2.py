"""Unified Architecture v2 recipe (continuous-time generative + competing-risk PE survival)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from apollo.core.specs import BackboneName, ModelSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class UnifiedV2:
    """Unified Architecture v2 flagship recipe.

    Combines 3:1 GatedDeltaNet-2 + Time-ALiBi FlexAttention with Continuous-Time AdaRMSNorm,
    ResFormer Layer-0 value residuals, outlier-proof asinh + bounded FiLM continuous labs,
    zero-inflated Hurdle-HL-Gauss waiting-time density, and 9-horizon Tempered Composite
    GLM Poisson Deviance survival pretraining.
    """

    name: str = "unified_v2"
    citation: str = "OHDSI/Apollo Unified Architecture v2 (2026)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "hybrid_gdn2"
    untie_lm_head: bool = True
    use_gen_dt: bool = True
    use_survival_head: bool = True
    surv_tempered: bool = True
    surv_rollup_ontology: bool = False
    gdn_expand_v: float = 1.0
    use_ct_gdn2: bool = False
    use_deep_x0_bridge: bool = False
    use_prefix_exempt_alibi: bool = False
    use_obj_num_v3: bool = False
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec for ``vocab_size``."""
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="unified_v2",
            backbone=self.backbone,
            untie_lm_head=self.untie_lm_head,
            use_gen_dt=self.use_gen_dt,
            use_survival_head=self.use_survival_head,
            surv_tempered=self.surv_tempered,
            surv_rollup_ontology=self.surv_rollup_ontology,
            gdn_expand_v=self.gdn_expand_v,
            use_ct_gdn2=self.use_ct_gdn2,
            use_deep_x0_bridge=self.use_deep_x0_bridge,
            use_prefix_exempt_alibi=self.use_prefix_exempt_alibi,
            rope_theta=500_000.0 if self.use_prefix_exempt_alibi else 10_000.0,
            use_obj_num_v3=self.use_obj_num_v3,
            compile_flex=self.compile_flex,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class UnifiedV3:
    """Unified Architecture v3 flagship recipe (CT-GDN2 + Deep-x0/Bridge + Prefix-Exempt + Obj v3).

    Upgrades UnifiedV2 with:
      - Continuous-Time GatedDeltaNet-2 (``log1p(dt_min)`` decay, ``use_short_conv=False``)
      - All-layer ``x0``-mixin + zero-init Pre-LM SwiGLU decoupling bridge (tied ``lm_head``)
      - Prefix-Exempt Time-ALiBi + 2 zero-slope lifetime chronic heads + RoPE ``theta=500K``
      - Code-conditioned bilinear PLE+PLR numeric embedding + causal ``delta_z`` + Objective v3
      - Optional OMOP ``concept_ancestor`` survival target rollup (auto-active when ontology exists)
    """

    name: str = "unified_v3"
    citation: str = "OHDSI/Apollo Unified Architecture v3 (2026)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "hybrid_gdn2"
    untie_lm_head: bool = False
    use_gen_dt: bool = True
    use_survival_head: bool = True
    surv_tempered: bool = True
    surv_rollup_ontology: bool = True
    gdn_expand_v: float = 2.0
    use_ct_gdn2: bool = True
    use_deep_x0_bridge: bool = True
    use_prefix_exempt_alibi: bool = True
    use_obj_num_v3: bool = True
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec for ``vocab_size``."""
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="unified_v3",
            backbone=self.backbone,
            untie_lm_head=self.untie_lm_head,
            use_gen_dt=self.use_gen_dt,
            use_survival_head=self.use_survival_head,
            surv_tempered=self.surv_tempered,
            surv_rollup_ontology=self.surv_rollup_ontology,
            gdn_expand_v=self.gdn_expand_v,
            use_ct_gdn2=self.use_ct_gdn2,
            use_deep_x0_bridge=self.use_deep_x0_bridge,
            use_prefix_exempt_alibi=self.use_prefix_exempt_alibi,
            rope_theta=500_000.0 if self.use_prefix_exempt_alibi else 10_000.0,
            use_obj_num_v3=self.use_obj_num_v3,
            compile_flex=self.compile_flex,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class UnifiedV4:
    """Unified Architecture v4 flagship recipe (``UnifiedV3`` + ``ApolloQuerySurv``).

    Upgrades ``UnifiedV3`` with:
      - Pretrained causal ``StructuredNullKeyEP`` inside ``ApolloQuerySurvHead`` (zero cold-start
        gap: directly warm-starts downstream ``structured_ep`` with LP-FT differential LR)
      - Full-range 5-stratum clinical lab quintiles + causal landmark-gap sampling
      - Horvitz-Thompson open-vocabulary tail survival enabling 1-pass zero-shot risk on ANY
        clinical concept (even unseen rare codes) and ultra-lean (~0.8K param) ``prompt_probe``
    """

    name: str = "unified_v4"
    citation: str = "OHDSI/Apollo Unified Architecture v4 (2026)"
    size: Literal["tiny", "35m", "100m", "300m"] = "100m"
    backbone: BackboneName = "hybrid_gdn2"
    untie_lm_head: bool = False
    use_gen_dt: bool = True
    use_survival_head: bool = True
    surv_tempered: bool = True
    surv_rollup_ontology: bool = True
    gdn_expand_v: float = 2.0
    use_ct_gdn2: bool = True
    use_deep_x0_bridge: bool = True
    use_lm_bridge: bool | None = None
    use_prefix_exempt_alibi: bool = True
    use_obj_num_v3: bool = True
    val_head_target: Literal["asinh_z", "quantile"] = "asinh_z"
    num_hl_bins: int = 48
    val_loss_weight: float = 0.5
    val_dt0_weight: float = 1.0
    dt_loss_weight: float = 1.0
    num_kv_heads: int | None = None
    full_attn_every: int = 4
    swa_window: int = 0
    use_ada_rmsnorm: bool = True
    use_resformer: bool = True
    use_age_rope: bool = False
    use_time_rope_min: bool = False
    use_query_surv: bool = True
    surv_val_quintiles: bool = True
    surv_sample_gap: bool = True
    surv_open_vocab: bool = True
    query_surv_n_queries: int = 16
    query_surv_dq: int = 64
    query_surv_dv: int = 32
    query_surv_open_vocab_weight: float = 0.25
    query_surv_open_vocab_neg: int = 256
    query_surv_gated_interaction: bool = True
    compile_flex: bool = True

    def build_model_spec(self, vocab_size: int) -> ModelSpec:
        """Instantiate the concrete ModelSpec for ``vocab_size``."""
        extra_kw: dict[str, object] = {}
        if self.num_kv_heads is not None:
            extra_kw["num_kv_heads"] = int(self.num_kv_heads)
        return ModelSpec.from_size(
            self.size,
            vocab_size=vocab_size,
            base_vocab_size=vocab_size,
            recipe_name="unified_v4",
            backbone=self.backbone,
            untie_lm_head=self.untie_lm_head,
            use_gen_dt=self.use_gen_dt,
            use_survival_head=self.use_survival_head,
            surv_tempered=self.surv_tempered,
            surv_rollup_ontology=self.surv_rollup_ontology,
            gdn_expand_v=self.gdn_expand_v,
            use_ct_gdn2=self.use_ct_gdn2,
            use_deep_x0_bridge=self.use_deep_x0_bridge,
            use_lm_bridge=self.use_lm_bridge,
            use_prefix_exempt_alibi=self.use_prefix_exempt_alibi,
            rope_theta=500_000.0 if self.use_prefix_exempt_alibi else 10_000.0,
            use_obj_num_v3=self.use_obj_num_v3,
            val_head_target=self.val_head_target,
            num_hl_bins=self.num_hl_bins,
            val_loss_weight=self.val_loss_weight,
            val_dt0_weight=self.val_dt0_weight,
            dt_loss_weight=self.dt_loss_weight,
            full_attn_every=self.full_attn_every,
            swa_window=self.swa_window,
            use_ada_rmsnorm=self.use_ada_rmsnorm,
            use_resformer=self.use_resformer,
            use_age_rope=self.use_age_rope,
            use_time_rope_min=self.use_time_rope_min,
            use_query_surv=self.use_query_surv,
            surv_val_quintiles=self.surv_val_quintiles,
            surv_sample_gap=self.surv_sample_gap,
            surv_open_vocab=self.surv_open_vocab,
            query_surv_n_queries=self.query_surv_n_queries,
            query_surv_dq=self.query_surv_dq,
            query_surv_dv=self.query_surv_dv,
            query_surv_open_vocab_weight=self.query_surv_open_vocab_weight,
            query_surv_open_vocab_neg=self.query_surv_open_vocab_neg,
            query_surv_gated_interaction=self.query_surv_gated_interaction,
            compile_flex=self.compile_flex,
            **extra_kw,
        )
