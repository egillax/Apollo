"""Frozen dataclass specifications and shared domain constants."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, Self

from apollo.core.errors import SpecError

PAD_ID: int = 0
BOS_ID: int = 1  # Acts as the [PATIENT] prefix token in Unified Architecture v2
UNK_ID: int = 2

SEC_PER_MIN: float = 60.0
SEC_PER_DAY: float = 86400.0
SEC_PER_YEAR: float = 31556952.0
INF_SEC: int = (1 << 62) - 1

# 9 scale-invariant geometric horizons spanning acute ICU (6h..7d), 30d readmission, & 5y GP
SURV_DEFAULT_EDGES_DAYS: tuple[float, ...] = (
    0.0,
    0.25,
    1.0,
    3.0,
    7.0,
    30.0,
    180.0,
    365.0,
    1095.0,
    1825.0,
)
SURV_SENTINEL_DAYS: float = float("inf")
LOG_HAZ_MIN: float = -25.0
LOG_HAZ_MAX: float = 5.0
MOTOR_DEFAULT_EDGES_DAYS: tuple[float, ...] = (
    0.0,
    1.0,
    7.0,
    30.0,
    90.0,
    180.0,
    365.0,
    1095.0,
    float("inf"),
)

SplitName = Literal["train", "tuning", "held_out"]
TaskType = Literal["binary", "competing_risk"]
ReadoutType = Literal[
    "efficient_probing",
    "structured_ep",
    "prompt_probe",
    "numeric_ep_v3",
    "linear",
    "canonical_linear",
    "zeroshot",
]
BackboneName = Literal["hybrid_gdn2", "causal_transformer"]
RecipeName = Literal[
    "unified_v2",
    "unified_v3",
    "unified_v4",
    "clmbr_t",
    "motor",
    "cehr_gpt",
    "every_query",
    "delphi_2m",
    "ethos",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelSpec:
    """Architecture specification for an Apollo v2 foundation model.

    All fields are JSON-serializable primitives or tuples so checkpoints never
    rely on pickle.
    """

    vocab_size: int
    recipe_name: RecipeName = "unified_v2"
    base_vocab_size: int = 0
    backbone: BackboneName = "hybrid_gdn2"
    hidden_size: int = 512
    num_layers: int = 8
    num_heads: int = 8
    num_kv_heads: int = 4
    intermediate_size: int = 1408
    gdn_mlp_size: int = 1056
    gdn_expand_v: float = 1.0
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    dropout: float = 0.0
    full_attn_every: int = 4
    time_dim: int = 64
    use_time_bias: bool = True
    use_rope: bool = True
    use_age_rope: bool = False
    use_time_rope_min: bool = False
    swa_window: int = 0
    use_ada_rmsnorm: bool = True
    use_resformer: bool = True
    learnable_time_slopes: bool = False
    use_ct_gdn2: bool = False
    use_deep_x0_bridge: bool = False
    use_lm_bridge: bool | None = None
    use_prefix_exempt_alibi: bool = False
    use_obj_num_v3: bool = False
    val_head_target: Literal["asinh_z", "quantile"] = "asinh_z"
    val_loss_weight: float = 0.5
    val_dt0_weight: float = 1.0
    dt_loss_weight: float = 1.0
    film_alpha_beta: float = 0.05
    num_hl_bins: int = 48
    use_gen_dt: bool = True
    dt_hl_bins: int = 32
    untie_lm_head: bool = False
    use_survival_head: bool = True
    surv_n_targets: int = 0
    surv_n_bins: int = 9
    surv_rank: int = 128
    surv_edges_days: tuple[float, ...] = SURV_DEFAULT_EDGES_DAYS
    surv_tempered: bool = True
    surv_rollup_ontology: bool = False
    # Architecture v4: Unified ApolloQuerySurv (causal StructuredNullKeyEP + quintiles + gap + HT)
    use_query_surv: bool = False
    surv_val_quintiles: bool = False
    surv_sample_gap: bool = False
    surv_open_vocab: bool = False
    query_surv_n_queries: int = 16
    query_surv_dq: int = 64
    query_surv_dv: int = 32
    query_surv_open_vocab_weight: float = 0.25
    query_surv_open_vocab_neg: int = 256
    query_surv_gated_interaction: bool = False
    motor_hierarchical: bool = True
    motor_ont_vocab_size: int = 0
    motor_data_driven_bins: bool = False
    delphi_t_min_days: float = 0.0
    delphi_no_event_gap_days: float = 1826.25
    cehrgpt_att_granularity: Literal["compact", "fine"] = "compact"
    every_query_horizons_days: tuple[float, ...] = (1.0, 7.0, 30.0, 180.0, 365.0, 1095.0)
    every_query_n_queries_per_pack: int = 128
    every_query_cens_weight: float = 0.25
    every_query_lm_weight: float = 0.0
    compile_flex: bool = True

    def __post_init__(self) -> None:
        if self.backbone not in ("hybrid_gdn2", "causal_transformer"):
            raise SpecError(
                f"Unsupported backbone {self.backbone!r}; "
                "expected 'hybrid_gdn2' or 'causal_transformer'"
            )
        if self.vocab_size < 4:
            raise SpecError(f"vocab_size must be >= 4, got {self.vocab_size}")
        if self.motor_ont_vocab_size < 0:
            raise SpecError(f"motor_ont_vocab_size must be >= 0, got {self.motor_ont_vocab_size}")
        if self.num_layers <= 0:
            raise SpecError(f"num_layers must be > 0, got {self.num_layers}")
        if self.num_heads <= 0:
            raise SpecError(f"num_heads must be > 0, got {self.num_heads}")
        if self.num_kv_heads <= 0:
            raise SpecError(f"num_kv_heads must be > 0, got {self.num_kv_heads}")
        if self.intermediate_size <= 0:
            raise SpecError(f"intermediate_size must be > 0, got {self.intermediate_size}")
        if self.gdn_expand_v <= 0.0:
            raise SpecError(f"gdn_expand_v must be > 0, got {self.gdn_expand_v}")
        if self.val_loss_weight < 0.0:
            raise SpecError(f"val_loss_weight must be >= 0, got {self.val_loss_weight}")
        if self.val_dt0_weight < 0.0:
            raise SpecError(f"val_dt0_weight must be >= 0, got {self.val_dt0_weight}")
        if self.dt_loss_weight < 0.0:
            raise SpecError(f"dt_loss_weight must be >= 0, got {self.dt_loss_weight}")
        if self.swa_window < 0:
            raise SpecError(f"swa_window must be >= 0, got {self.swa_window}")
        if self.val_head_target not in ("asinh_z", "quantile"):
            raise SpecError(
                f"val_head_target must be 'asinh_z' or 'quantile', got {self.val_head_target!r}"
            )
        if self.time_dim <= 0:
            raise SpecError(f"time_dim must be > 0, got {self.time_dim}")
        if not (0.0 <= self.dropout < 1.0):
            raise SpecError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.full_attn_every <= 0:
            raise SpecError(f"full_attn_every must be > 0, got {self.full_attn_every}")
        if self.hidden_size <= 0 or self.hidden_size % self.num_heads != 0:
            raise SpecError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise SpecError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        if self.surv_n_bins <= 0:
            raise SpecError(f"surv_n_bins must be > 0, got {self.surv_n_bins}")
        if self.surv_rank <= 0:
            raise SpecError(f"surv_rank must be > 0, got {self.surv_rank}")
        if len(self.surv_edges_days) != self.surv_n_bins + 1:
            raise SpecError(
                f"surv_edges_days length ({len(self.surv_edges_days)}) must equal "
                f"surv_n_bins + 1 ({self.surv_n_bins + 1})"
            )
        if self.every_query_n_queries_per_pack <= 0:
            raise SpecError(
                f"every_query_n_queries_per_pack must be > 0, got "
                f"{self.every_query_n_queries_per_pack}"
            )

    @classmethod
    def from_size(
        cls,
        size: Literal["tiny", "35m", "100m", "300m"],
        *,
        vocab_size: int,
        backbone: BackboneName = "hybrid_gdn2",
        **overrides: Any,  # noqa: ANN401
    ) -> Self:
        """Build a standard size preset with optional field overrides."""
        presets: dict[str, dict[str, Any]] = {
            "tiny": {
                "hidden_size": 128,
                "num_layers": 4,
                "num_heads": 4,
                "num_kv_heads": 2,
                "intermediate_size": 320,
                "gdn_mlp_size": 256,
                "surv_rank": 64,
            },
            "35m": {
                "hidden_size": 512,
                "num_layers": 8,
                "num_heads": 8,
                "num_kv_heads": 4,
                "intermediate_size": 1408,
                "gdn_mlp_size": 1056,
                "surv_rank": 128,
            },
            "100m": {
                "hidden_size": 768,
                "num_layers": 12,
                "num_heads": 12,
                "num_kv_heads": 4,
                "intermediate_size": 2048,
                "gdn_mlp_size": 1536,
                "surv_rank": 128,
            },
            "300m": {
                "hidden_size": 1024,
                "num_layers": 20,
                "num_heads": 16,
                "num_kv_heads": 4,
                "intermediate_size": 2816,
                "gdn_mlp_size": 2048,
                "surv_rank": 192,
            },
        }
        if size not in presets:
            raise SpecError(
                f"Unknown model size preset {size!r}; expected one of {sorted(presets)}"
            )
        kwargs: dict[str, Any] = {
            **presets[size],
            "vocab_size": vocab_size,
            "backbone": backbone,
            **overrides,
        }
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        d = asdict(self)
        d["surv_edges_days"] = [
            "inf" if (math.isinf(float(x)) and float(x) > 0.0) else float(x)
            for x in self.surv_edges_days
        ]
        d["every_query_horizons_days"] = list(self.every_query_horizons_days)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Deserialize from a JSON-compatible dictionary."""
        valid = {f.name for f in fields(cls)}
        kw = {k: v for k, v in data.items() if k in valid}
        if "surv_edges_days" in kw and isinstance(kw["surv_edges_days"], list):
            kw["surv_edges_days"] = tuple(
                float("inf") if (x is None or str(x).lower() in ("inf", "+inf")) else float(x)
                for x in kw["surv_edges_days"]
            )
        if "every_query_horizons_days" in kw and isinstance(kw["every_query_horizons_days"], list):
            kw["every_query_horizons_days"] = tuple(
                float(x) for x in kw["every_query_horizons_days"]
            )
        return cls(**kw)


@dataclass(frozen=True, slots=True, kw_only=True)
class PretrainSpec:
    """Hyperparameter specification for self-supervised foundation model pretraining."""

    max_seq_len: int = 2048
    pack_tokens: int = 32768
    target_tokens: int = 1_200_000_000
    lr: float | None = None
    min_lr_ratio: float = 0.1
    weight_decay: float | None = None
    adam_beta2: float | None = None
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    eval_every: int = 2000
    val_batches: int = 80
    log_every: int = 100
    surv_code_targets: int | None = None
    surv_lab_targets: int = 128
    surv_weight: float = 1.0
    surv_max_anchors_pack: int | None = None
    surv_max_anchors_per_doc: int | None = None
    surv_tempered: bool | None = None
    snapshot_tokens: tuple[int, ...] = ()
    num_workers: int = 6
    seed: int = 1
    compile_flex: bool | None = None

    def __post_init__(self) -> None:
        if self.max_seq_len < 2:
            raise SpecError(f"max_seq_len must be >= 2, got {self.max_seq_len}")
        if self.pack_tokens < 2:
            raise SpecError(f"pack_tokens must be >= 2, got {self.pack_tokens}")
        if self.target_tokens <= 0:
            raise SpecError(f"target_tokens must be > 0, got {self.target_tokens}")
        if self.lr is not None and self.lr <= 0.0:
            raise SpecError(f"lr must be > 0, got {self.lr}")
        if self.weight_decay is not None and self.weight_decay < 0.0:
            raise SpecError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.adam_beta2 is not None and not (0.0 < self.adam_beta2 < 1.0):
            raise SpecError(f"adam_beta2 must be in (0, 1), got {self.adam_beta2}")
        if self.surv_code_targets is not None and self.surv_code_targets < 0:
            raise SpecError(f"surv_code_targets must be >= 0, got {self.surv_code_targets}")
        if self.surv_max_anchors_pack is not None and self.surv_max_anchors_pack < 0:
            raise SpecError(f"surv_max_anchors_pack must be >= 0, got {self.surv_max_anchors_pack}")
        if self.surv_max_anchors_per_doc is not None and self.surv_max_anchors_per_doc <= 0:
            raise SpecError(
                f"surv_max_anchors_per_doc must be > 0, got {self.surv_max_anchors_per_doc}"
            )
        if self.warmup_steps < 0:
            raise SpecError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.eval_every <= 0:
            raise SpecError(f"eval_every must be > 0, got {self.eval_every}")
        if self.log_every <= 0:
            raise SpecError(f"log_every must be > 0, got {self.log_every}")
        if self.val_batches <= 0:
            raise SpecError(f"val_batches must be > 0, got {self.val_batches}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        d = asdict(self)
        d["snapshot_tokens"] = list(self.snapshot_tokens)
        return d


@dataclass(frozen=True, slots=True, kw_only=True)
class AdaptSpec:
    """Hyperparameter specification for downstream probing, fine-tuning, and evaluation."""

    task_type: TaskType = "binary"
    mode: Literal["ep_probe", "linear_probe", "ft", "both", "zeroshot"] = "both"
    readout: Literal[
        "ep", "structured_ep", "prompt_probe", "numeric_ep_v3", "linear", "canonical_linear"
    ] = "ep"
    max_seq_len: int = 4096
    pack_tokens: int = 49152
    eval_pack_tokens: int = 0
    n_queries: int = 8
    attn_dq: int = 64
    attn_dv: int = 64
    attn_dropout: float = 0.1
    structured_head_hidden_dim: int = 64
    structured_hlast_skip: bool = False
    prompt_n_queries: int = 1
    ep_use_x0: bool = False
    warmstart_ep: bool = True
    warmstart_pool_lr_mult: float = 0.1
    warmstart_head_warmup_frac: float = 0.15
    probe_epochs: int = 5
    probe_max_steps: int = 5000
    probe_patience: int | None = None
    probe_evals_per_epoch: int = 2
    lr_probe: float = 1e-3
    ft_epochs: int = 2
    ft_max_epochs: int = 3
    ft_max_steps: int = 8000
    target_steps_per_epoch: int = 600
    min_steps: int = 400
    patience: int = 3
    lr_backbone: float = 1e-5
    lr_head: float = 1e-5
    lr_attn: float | None = None
    lr_plr: float = 0.0
    llrd: float = 0.90
    weight_decay: float = 0.05
    l2_sp: float = 0.0
    l2_sp_head: float | None = None
    ema_decay: float = 0.0
    post_warmup_ema: bool = False
    ft_backbone_dropout: float = 0.0
    min_batch_patients: int = 0
    evals_per_epoch: int = 0
    calibrated_early_stop: bool = False
    cause1_balance: bool = False
    tar_days: float = 1825.0
    n_surv_bins: int = 6
    surv_edge_spacing: Literal["linear", "geometric", "quantile"] = "linear"
    recalibrate_baseline_hazard: bool = False
    horizons_days: tuple[float, ...] = ()
    zeroshot_target_codes: tuple[int | str, ...] = ()
    zeroshot_method: Literal["auto", "survival", "rollout_rb", "rollout_mc"] = "auto"
    zeroshot_n_rollouts: int = 16
    zeroshot_max_new_tokens: int = 256
    reuse_cached_probe: bool = False
    save_ft_checkpoint: bool = True
    num_workers: int = 4
    seed: int = 1
    compile_flex: bool = True

    def __post_init__(self) -> None:
        valid_modes = ("ep_probe", "linear_probe", "ft", "both", "zeroshot")
        if self.mode not in valid_modes:
            raise SpecError(f"Invalid AdaptSpec.mode {self.mode!r}; expected one of {valid_modes}")
        valid_readouts = (
            "ep",
            "structured_ep",
            "prompt_probe",
            "numeric_ep_v3",
            "linear",
            "canonical_linear",
        )
        if self.readout not in valid_readouts:
            raise SpecError(
                f"Invalid AdaptSpec.readout {self.readout!r}; expected one of {valid_readouts}"
            )
        if self.warmstart_pool_lr_mult < 0.0:
            raise SpecError(
                f"warmstart_pool_lr_mult must be >= 0, got {self.warmstart_pool_lr_mult}"
            )
        if not (0.0 <= self.warmstart_head_warmup_frac < 1.0):
            raise SpecError(
                "warmstart_head_warmup_frac must be in [0, 1), "
                f"got {self.warmstart_head_warmup_frac}"
            )
        if self.max_seq_len < 2:
            raise SpecError(f"max_seq_len must be >= 2, got {self.max_seq_len}")
        if self.pack_tokens < 2:
            raise SpecError(f"pack_tokens must be >= 2, got {self.pack_tokens}")
        if self.n_queries <= 0 or self.attn_dq <= 0 or self.attn_dv <= 0:
            raise SpecError(
                f"EP dimensions must be > 0 (n_queries={self.n_queries}, "
                f"attn_dq={self.attn_dq}, attn_dv={self.attn_dv})"
            )
        if not (0.0 <= self.attn_dropout < 1.0):
            raise SpecError(f"attn_dropout must be in [0, 1), got {self.attn_dropout}")
        if self.lr_probe <= 0.0 or self.lr_backbone <= 0.0 or self.lr_head <= 0.0:
            raise SpecError("AdaptSpec learning rates must be > 0")
        if self.lr_attn is not None and self.lr_attn <= 0.0:
            raise SpecError(f"lr_attn must be > 0 when set, got {self.lr_attn}")
        if self.lr_plr < 0.0:
            raise SpecError(f"lr_plr must be >= 0, got {self.lr_plr}")
        if not (0.0 < self.llrd <= 1.0):
            raise SpecError(f"llrd must be in (0, 1], got {self.llrd}")
        if self.l2_sp < 0.0:
            raise SpecError(f"l2_sp must be >= 0, got {self.l2_sp}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise SpecError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
        if not (0.0 <= self.ft_backbone_dropout < 1.0):
            raise SpecError(
                f"ft_backbone_dropout must be in [0, 1), got {self.ft_backbone_dropout}"
            )
        if self.min_batch_patients < 0 or self.evals_per_epoch < 0:
            raise SpecError("min_batch_patients and evals_per_epoch must be >= 0")
        if self.probe_evals_per_epoch < 0 or self.target_steps_per_epoch < 0:
            raise SpecError("probe_evals_per_epoch and target_steps_per_epoch must be >= 0")
        if self.probe_epochs < 0 or self.ft_epochs < 0 or self.ft_max_epochs < 0:
            raise SpecError("probe_epochs / ft_epochs / ft_max_epochs must be >= 0")
        if self.zeroshot_n_rollouts <= 0 or self.zeroshot_max_new_tokens <= 0:
            raise SpecError("zeroshot_n_rollouts and zeroshot_max_new_tokens must be > 0")
        valid_zs_methods = ("auto", "survival", "rollout_rb", "rollout_mc")
        if self.zeroshot_method not in valid_zs_methods:
            raise SpecError(
                f"Invalid AdaptSpec.zeroshot_method {self.zeroshot_method!r}; "
                f"expected one of {valid_zs_methods}"
            )
        if not (0.0 < self.tar_days < float("inf")):
            raise SpecError(f"tar_days must be finite and > 0, got {self.tar_days}")
        for h_d in self.horizons_days:
            if not (0.0 < float(h_d) < float("inf")):
                raise SpecError(f"horizons_days entries must be finite and > 0, got {h_d}")
        if self.n_surv_bins <= 0:
            raise SpecError(f"n_surv_bins must be > 0, got {self.n_surv_bins}")
        valid_spacings = ("linear", "geometric", "quantile")
        if self.surv_edge_spacing not in valid_spacings:
            raise SpecError(
                f"Invalid AdaptSpec.surv_edge_spacing {self.surv_edge_spacing!r}; "
                f"expected one of {valid_spacings}"
            )
        if self.patience < 0:
            raise SpecError(f"patience must be >= 0, got {self.patience}")
        if self.probe_patience is not None and self.probe_patience < 0:
            raise SpecError(f"probe_patience must be >= 0 when set, got {self.probe_patience}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        d = asdict(self)
        d["horizons_days"] = list(self.horizons_days)
        d["zeroshot_target_codes"] = list(self.zeroshot_target_codes)
        return d


@dataclass(frozen=True, slots=True, kw_only=True)
class ExportSpec:
    """Specification for privacy-preserving aggregate study exports."""

    min_cell_count: int = 5
    include_calibration_bins: bool = True

    def __post_init__(self) -> None:
        if self.min_cell_count < 0:
            raise SpecError(f"min_cell_count must be >= 0, got {self.min_cell_count}")
