"""Pure-NumPy hot-path kernels defining the future Rust (maturin) acceleration seam."""

from __future__ import annotations

from apollo._kernels.binning import (
    ETHOS_DT_BUCKETS_MIN,
    N_DECILE_BINS,
    EthosTokenLayout,
    build_ethos_binned_sequence,
    dt_min_to_bucket_indices,
    quantile_to_decile_bin,
)
from apollo._kernels.ipcw import (
    CensoringKM,
    apply_baseline_hazard_recalibration,
    bce_logloss,
    binary_metrics,
    calc_ece,
    compute_exposures,
    fit_baseline_hazard_recalibration,
    fit_platt,
    hazards_to_cif,
    ipcw_metrics,
    ipcw_weights,
    make_interval_edges,
    marginal_log_hazards,
    paired_patient_bootstrap,
    pe_competing_risk_nll_numpy,
    weighted_auroc_auprc,
)
from apollo._kernels.packing import pack_indices
from apollo._kernels.suffix_min import compute_suffix_min_targets
from apollo._kernels.visits import (
    COMPACT_ATT_TOKENS,
    FINE_ATT_TOKENS,
    INPATIENT_SPAN_TOKENS,
    CehrGptTokenLayout,
    att_token_to_days,
    build_cehrgpt_visit_sequence,
    days_to_att_token,
)

__all__ = [
    "COMPACT_ATT_TOKENS",
    "ETHOS_DT_BUCKETS_MIN",
    "FINE_ATT_TOKENS",
    "INPATIENT_SPAN_TOKENS",
    "N_DECILE_BINS",
    "CehrGptTokenLayout",
    "CensoringKM",
    "EthosTokenLayout",
    "apply_baseline_hazard_recalibration",
    "att_token_to_days",
    "bce_logloss",
    "binary_metrics",
    "build_cehrgpt_visit_sequence",
    "build_ethos_binned_sequence",
    "calc_ece",
    "compute_exposures",
    "compute_suffix_min_targets",
    "days_to_att_token",
    "dt_min_to_bucket_indices",
    "fit_baseline_hazard_recalibration",
    "fit_platt",
    "hazards_to_cif",
    "ipcw_metrics",
    "ipcw_weights",
    "make_interval_edges",
    "marginal_log_hazards",
    "pack_indices",
    "paired_patient_bootstrap",
    "pe_competing_risk_nll_numpy",
    "quantile_to_decile_bin",
    "weighted_auroc_auprc",
]
