from __future__ import annotations

import numpy as np
import torch

from apollo._kernels.ipcw import (
    compute_exposures,
    hazards_to_cif,
    ipcw_metrics,
    make_interval_edges,
    marginal_log_hazards,
)
from apollo._kernels.suffix_min import compute_suffix_min_targets
from apollo.core.specs import ModelSpec
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.packing import collate_packed
from apollo.modeling.survival import pe_competing_risk_loss_torch


def test_suffix_min_death_censoring_and_nested_lab_tails() -> None:
    # Two anchors at t=0 and t=1 day; lab event at t=2 days with z=+3.2 & q=0.98; death at t=5 days
    day = 86400
    anc_t = np.array([0, day], dtype=np.int64)
    t_cens = 5 * day
    fut_codes = np.array([10, 5, 10], dtype=np.int64)  # 10=lab, 5=death, 10=post-death (ignored)
    fut_times = np.array([2 * day, 5 * day, 8 * day], dtype=np.int64)
    fut_q = np.array([0.98, -1.0, 0.01], dtype=np.float32)
    fut_z = np.array([3.2, 0.0, -4.0], dtype=np.float32)

    # Slot 0 = death (code 5); slots 1..4 = lab (code 10) tails [z<=-2.5, q<=0.10, q>=0.90, z>=+2.5]
    code_to_slot = np.full(20, -1, dtype=np.int32)
    code_to_slot[5] = 0
    lab_to_base = np.full(20, -1, dtype=np.int32)
    lab_to_base[10] = 1

    c_f16, ndt_f16 = compute_suffix_min_targets(
        anc_t_sec=anc_t,
        t_cens_sec=t_cens,
        fut_codes=fut_codes,
        fut_times_sec=fut_times,
        fut_num_q=fut_q,
        fut_num_z=fut_z,
        code_to_slot=code_to_slot,
        lab_to_base_slot=lab_to_base,
        n_targets=5,
        h_max_days=1825.0,
    )
    # Death at t_cens (5d for anchor 0, 4d for anchor 1) must stay uncensored in float16!
    assert float(ndt_f16[0, 0]) <= float(c_f16[0])
    assert abs(float(ndt_f16[0, 0]) - 5.0) < 0.05
    assert abs(float(ndt_f16[1, 0]) - 4.0) < 0.05

    # Nested high tails (slots 3 and 4) BOTH triggered at 2 days (anc 0) and 1 day (anc 1)
    assert abs(float(ndt_f16[0, 3]) - 2.0) < 0.05
    assert abs(float(ndt_f16[0, 4]) - 2.0) < 0.05
    assert abs(float(ndt_f16[1, 3]) - 1.0) < 0.05
    assert abs(float(ndt_f16[1, 4]) - 1.0) < 0.05

    # Post-death low lab at t=8 days must be strictly excluded (sentinel 2000.0)
    assert float(ndt_f16[0, 1]) > 1825.0
    assert float(ndt_f16[0, 2]) > 1825.0


def test_competing_risk_cif_monotonicity_and_ipcw_metrics() -> None:
    edges = make_interval_edges(365.0, n_bins=4)
    rng = np.random.default_rng(11)
    n = 400
    risk_z = rng.normal(0.0, 1.0, size=n)
    lam1 = 0.0008 * np.exp(0.9 * risk_z)
    lam2 = 0.0004 * np.exp(-0.2 * risk_z)
    t1 = rng.exponential(1.0 / lam1)
    t2 = rng.exponential(1.0 / lam2)
    tc = rng.uniform(60.0, 420.0, size=n)
    t_obs = np.minimum(np.minimum(t1, t2), tc)
    ev = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0)).astype(
        np.int8
    )

    exp, ev_bin, ev_cause = compute_exposures(t_obs, ev, edges)
    marg = marginal_log_hazards(exp, ev_bin, ev_cause)
    lh = np.broadcast_to(marg[None, :, :], (n, 2, edges.size - 1)).copy()
    lh[:, 0, :] += 0.8 * risk_z[:, None]

    cif_90 = hazards_to_cif(lh, edges, horizon=90.0, cause=1)
    cif_365 = hazards_to_cif(lh, edges, horizon=365.0, cause=1)
    assert np.all(cif_365 >= cif_90 - 1e-12)
    assert np.all((cif_365 >= 0.0) & (cif_365 <= 1.0))

    m = ipcw_metrics(cif_365, t_obs, ev, horizon=365.0)
    assert m["auroc"] > 0.65
    assert np.isfinite(m["ipcw_oe"])

    loss = pe_competing_risk_loss_torch(
        torch.from_numpy(lh.astype(np.float32)),
        torch.from_numpy(exp.astype(np.float32)),
        torch.from_numpy(ev_bin),
        torch.from_numpy(ev_cause),
    )
    assert torch.isfinite(loss)


def test_unified_v2_zeroshot_and_continuous_generate() -> None:
    spec = ModelSpec.from_size(
        "tiny",
        vocab_size=24,
        backbone="causal_transformer",
        use_survival_head=True,
        surv_n_targets=6,
        compile_flex=False,
    )
    model = ApolloFoundationModel(spec).eval()
    prefix = {
        "code": np.array([1, 4, 7, 9], dtype=np.int64),
        "num_q": np.array([0.0, 0.3, 0.0, 0.8], dtype=np.float32),
        "num_z": np.array([0.0, -0.4, 0.0, 1.2], dtype=np.float32),
        "has_num": np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        "age_yrs": np.array([60.0, 60.0, 60.01, 60.02], dtype=np.float32),
        "dt_min": np.array([0.0, 0.0, 60.0, 120.0], dtype=np.float32),
        "time_min": np.array([0.0, 0.0, 60.0, 180.0], dtype=np.float32),
        "ts_pos_id": np.array([0, 1, 2, 3], dtype=np.int64),
        "is_prefix": np.array([True, False, False, False], dtype=bool),
        "patient_feats": np.array([0.0, 1.0, 0.6, 0.0, 0.0], dtype=np.float32),
    }
    batch = collate_packed([prefix], fixed_total_len=128)
    risk_30d = model.predict_zeroshot_risk(batch, horizon_days=30.0)
    assert risk_30d.shape == (1, 6)
    assert bool(((risk_30d >= 0.0) & (risk_30d <= 1.0)).all())

    has_num_stats = np.zeros(24, dtype=bool)
    has_num_stats[4] = True
    out = model.generate(prefix, max_new_events=4, has_num_stats=has_num_stats, death_ids=[23])
    assert 1 <= len(out["generated_events"]) <= 4
    assert all(ev["dt_min"] >= 0.0 for ev in out["generated_events"])
