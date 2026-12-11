from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest
import torch
from scipy.special import expit
from torch.utils.data import DataLoader

from apollo.cli import main as cli_main
from apollo.core.errors import SpecError
from apollo.core.specs import (
    BOS_ID,
    MOTOR_DEFAULT_EDGES_DAYS,
    SEC_PER_DAY,
    AdaptSpec,
    PretrainSpec,
)
from apollo.data.cohorts import TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.data.store import (
    SurvivalTargetSpec,
    TimelineStore,
    VocabAligner,
    build_survival_target_spec,
)
from apollo.engine.adapt import (
    DownstreamClassifier,
    _solve_l2_logistic_lbfgs,
    _solve_l2_motor_surv_lbfgs,
    build_llrd_optimizer,
    run_adapt,
)
from apollo.engine.pretrain import run_pretrain
from apollo.modeling.io import load_checkpoint, save_checkpoint
from apollo.modeling.objectives.motor import (
    MotorFoundationModel,
    MotorSurvivalHead,
    _ChunkedMotorSurvFn,
)
from apollo.modeling.packing import PackedBatchSampler, collate_packed
from apollo.modeling.views.continuous import (
    estimate_motor_time_bins,
    estimate_null_survival_stats,
)
from apollo.modeling.views.motor import (
    MotorPretrainDataset,
    rollup_future_events_with_ontology,
)
from apollo.recipes.motor import MOTOR


def _make_synthetic_batch(
    *,
    codes: list[int],
    age_yrs: list[float],
    age_days: list[float] | None = None,
    has_num: list[float] | None = None,
    num_q: list[float] | None = None,
    patient_feats: list[float] | None = None,
    anc_pos: list[int] | None = None,
    c_days: list[float] | None = None,
    next_dt: list[list[float]] | None = None,
    fixed_len: int = 16,
):
    n = len(codes)
    item: dict[str, object] = {
        "code": np.array(codes, dtype=np.int64),
        "num_q": np.array(num_q if num_q is not None else [0.0] * n, dtype=np.float32),
        "num_z": np.zeros(n, dtype=np.float32),
        "has_num": np.array(has_num if has_num is not None else [0.0] * n, dtype=np.float32),
        "age_yrs": np.array(age_yrs, dtype=np.float32),
        "dt_min": np.full(n, 60.0, dtype=np.float32),
        "time_min": np.arange(n, dtype=np.float32) * 60.0,
        "ts_pos_id": np.arange(n, dtype=np.int64),
        "is_prefix": np.array([True] + [False] * (n - 1), dtype=bool),
        "patient_feats": np.array(
            patient_feats if patient_feats is not None else [1.0, 0.0, 0.5, 0.0, 0.0],
            dtype=np.float32,
        ),
    }
    if age_days is not None:
        item["age_days"] = np.array(age_days, dtype=np.float32)
    if anc_pos is not None and c_days is not None and next_dt is not None:
        item["surv_anc_pos"] = np.array(anc_pos, dtype=np.int64)
        item["surv_c_days"] = np.array(c_days, dtype=np.float32)
        item["surv_next_dt"] = np.array(next_dt, dtype=np.float32)
    return collate_packed([item], fixed_total_len=fixed_len)


def test_motor_loss_matches_literal_femr_unbounded_half_open_and_chunked_grads() -> None:
    """Exact parity with FEMR transformer.py [e0, e1) + unbounded +inf bin + chunked grads."""
    torch.manual_seed(7)
    edges = (0.0, 1.0, 7.0, 30.0, 365.0, float("inf"))
    head = MotorSurvivalHead(hidden_size=32, n_targets=4, edges_days=edges, dim=16)

    h = torch.randn(1, 24, 32, requires_grad=True)
    # Include exact boundary hits tau == 1.0, 7.0, 365.0, tail event tau == 5000.0 > 365.0,
    # and right-censored +inf entries across 20 anchors (exercises multi-chunk backward).
    anc_pos = list(range(1, 21))
    c_days = [6000.0 if i % 2 == 0 else 10.0 for i in range(20)]
    next_dt = []
    for i in range(20):
        if i == 0:
            next_dt.append([1.0, 7.0, 365.0, 5000.0])  # exact interior boundaries + unbounded tail!
        elif i == 1:
            next_dt.append([0.5, float("inf"), 10.0, float("inf")])  # exact censor boundary
        else:
            next_dt.append([float(i % 5) + 0.25, float("inf"), 15.0 * (i % 3 + 1), 4000.0])

    batch = _make_synthetic_batch(
        codes=[BOS_ID] + [4 + (i % 10) for i in range(23)],
        age_yrs=[50.0] * 24,
        anc_pos=anc_pos,
        c_days=c_days,
        next_dt=next_dt,
        fixed_len=32,
    )

    loss_apollo = head.forward_loss(h, batch)
    loss_apollo.backward()
    assert h.grad is not None
    assert head.final_layer.weight.grad is not None
    assert head.final_layer.bias.grad is not None
    assert head.code_weight.grad is not None
    assert head.code_weight_bias.grad is not None
    grads_apollo = {
        "h": h.grad.detach().clone(),
        "fw": head.final_layer.weight.grad.detach().clone(),
        "fb": head.final_layer.bias.grad.detach().clone(),
        "cw": head.code_weight.grad.detach().clone(),
        "cb": head.code_weight_bias.grad.detach().clone(),
    }

    # Literal FEMR reference (femr/src/femr/models/transformer.py:342,379-391)
    h_ref = h.detach().clone().requires_grad_(True)
    head.zero_grad(set_to_none=True)
    anc_idx = torch.tensor(anc_pos, dtype=torch.long)
    log2_haz = head.forward_log2_hazards(h_ref[0, anc_idx])  # [S, M, K]
    e_t = torch.tensor(edges, dtype=torch.float32)
    c_cap = torch.tensor(c_days, dtype=torch.float32).clamp(min=1e-4).unsqueeze(-1)
    ndt = torch.tensor(next_dt, dtype=torch.float32)
    is_event_obs = torch.isfinite(ndt) & (ndt <= c_cap)
    tau = torch.where(is_event_obs, ndt, c_cap).unsqueeze(-1)

    # Half-open [e0, e1) with e1[-1] == +inf: tau == 1.0 -> bin 1, tau == 5000.0 -> bin 4!
    time_in_bin = (torch.minimum(tau, e_t[1:]) - e_t[:-1]).clamp(min=0.0)
    within_bin = (e_t[:-1] <= tau) & (tau < e_t[1:])
    is_event = is_event_obs.unsqueeze(-1) & within_bin

    # Explicitly assert boundary and unbounded-tail bin assignments
    assert bool(is_event[0, 0, 1].item()) and not bool(is_event[0, 0, 0].item())  # tau=1.0 -> [1,7)
    assert bool(is_event[0, 1, 2].item()) and not bool(
        is_event[0, 1, 1].item()
    )  # tau=7.0 -> [7,30)
    assert bool(is_event[0, 2, 4].item()) and not bool(
        is_event[0, 2, 3].item()
    )  # tau=365 -> [365,inf)
    assert bool(is_event[0, 3, 4].item())  # tau=5000.0 -> [365, inf) uncensored!

    denom = float(log2_haz.shape[0] * log2_haz.shape[1])
    loss_ref = (
        -math.log(2.0) * (log2_haz * is_event.float()).sum()
        + (time_in_bin * torch.exp2(log2_haz)).sum()
    ) / denom
    loss_ref.backward()

    torch.testing.assert_close(loss_apollo, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(grads_apollo["h"], h_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        grads_apollo["fw"], head.final_layer.weight.grad, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(grads_apollo["fb"], head.final_layer.bias.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(grads_apollo["cw"], head.code_weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(grads_apollo["cb"], head.code_weight_bias.grad, atol=1e-5, rtol=1e-5)

    # Explicitly exercise multi-chunk accumulation (chunk_s=7 across 20 anchors -> 3 chunks)
    binned_ref = head.forward_binned_reps(h.detach()[0, anc_idx]).detach().requires_grad_(True)
    cw_mc = head.code_weight.detach().clone().requires_grad_(True)
    cb_mc = head.code_weight_bias.detach().clone().requires_grad_(True)
    loss_mc = _ChunkedMotorSurvFn.apply(
        binned_ref, cw_mc, cb_mc, c_cap, ndt, head.edges, -30.0, 12.0, 7
    )
    assert isinstance(loss_mc, torch.Tensor)
    loss_mc.backward()

    binned_unc = binned_ref.detach().clone().requires_grad_(True)
    cw_unc = head.code_weight.detach().clone().requires_grad_(True)
    cb_unc = head.code_weight_bias.detach().clone().requires_grad_(True)
    l2h_unc = (torch.einsum("skd,md->smk", binned_unc, cw_unc) + cb_unc.view(1, -1, 1)).clamp(
        -30.0, 12.0
    )
    loss_unc = (
        -math.log(2.0) * (l2h_unc * is_event.float()).sum()
        + (time_in_bin * torch.exp2(l2h_unc)).sum()
    ) / denom
    loss_unc.backward()

    torch.testing.assert_close(loss_mc, loss_unc, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(binned_ref.grad, binned_unc.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cw_mc.grad, cw_unc.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cb_mc.grad, cb_unc.grad, atol=1e-5, rtol=1e-5)


def test_motor_fp32_autocast_precision_and_stability() -> None:
    """MotorSurvivalHead MUST execute einsum + exp2 in strict FP32 even under bfloat16 autocast."""
    torch.manual_seed(11)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = MotorSurvivalHead(
        hidden_size=32, n_targets=4, edges_days=MOTOR_DEFAULT_EDGES_DAYS, dim=16
    ).to(dev)
    with torch.no_grad():
        head.code_weight_bias.copy_(torch.tensor([[-25.0], [-16.0], [-5.0], [8.0]], device=dev))
    h = torch.randn(1, 16, 32, device=dev, requires_grad=True)
    batch = _make_synthetic_batch(
        codes=[BOS_ID, 4, 5, 6, 7, 8],
        age_yrs=[60.0] * 6,
        anc_pos=[1, 3],
        c_days=[3650.0, 2.0],
        next_dt=[[100.0, float("inf"), 0.05, 0.001], [float("inf"), 1.0, float("inf"), 0.002]],
        fixed_len=16,
    ).to(dev)

    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=True):
        log2_haz = head.forward_log2_hazards(h[0, batch.surv_anc_idx])
        assert log2_haz.dtype == torch.float32, f"Expected fp32 hazards, got {log2_haz.dtype}"
        loss = head.forward_loss(h, batch)
        assert loss.dtype == torch.float32
        assert torch.isfinite(loss)
        loss.backward()

    assert h.grad is not None and bool(torch.isfinite(h.grad).all().item())
    assert head.code_weight.grad is not None and bool(
        torch.isfinite(head.code_weight.grad).all().item()
    )
    assert head.code_weight_bias.grad is not None and bool(
        torch.isfinite(head.code_weight_bias.grad).all().item()
    )


def test_motor_dead_bin_bias_init_matches_femr_pooled_mle(tmp_path: Path) -> None:
    """Acute dataset with dead outer bins MUST NOT poison code_weight_bias toward rate=1.0."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=30, seed=19)
    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]

    # Force very long outer bins (1000d, 5000d, +inf) that have zero exposure on short follow-up
    long_edges = (0.0, 1.0, 7.0, 30.0, 1000.0, 5000.0, 10000.0, 20000.0, float("inf"))
    surv_spec = build_survival_target_spec(
        tr,
        n_code_targets=6,
        n_lab_targets=0,
        edges_days=long_edges,
        rollup_ontology=True,
        selection="femr_entropy",
        include_abstract_ancestors=True,
        half_open_bins=True,
    )
    stats = estimate_null_survival_stats(
        tr,
        surv_spec,
        max_seq_len=256,
        tempered=False,
        rollup_ancestors=True,
        half_open_bins=True,
        log_haz_min=-25.0,
    )
    assert "pooled_null_log_haz" in stats
    nlh = np.asarray(stats["null_log_haz"], dtype=np.float64)
    pooled = np.asarray(stats["pooled_null_log_haz"], dtype=np.float64)
    # Dead outer bins MUST inherit pooled rate (< -1.0), never bogus 0.0 (rate = 1.0/day)
    assert float(np.max(nlh[:, -1])) < -1.0
    assert np.allclose(nlh[:, -1], pooled, atol=1e-5)

    head = MotorSurvivalHead(
        hidden_size=32, n_targets=surv_spec.n_targets, edges_days=long_edges, dim=16
    )
    head.set_spec_and_null_stats(surv_spec, stats)
    expected_bias = np.clip(pooled / math.log(2.0), -25.0, 5.0)[:, None]
    np.testing.assert_allclose(
        head.code_weight_bias.detach().numpy(), expected_bias, atol=1e-5, rtol=1e-5
    )


def test_motor_input_sensitivity_age_time_sex_and_10decile_labs(tmp_path: Path) -> None:
    """MOTOR MUST respond to continuous age, elapsed Age-RoPE time, sex, and 10-decile labs."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=30, seed=21)
    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]
    assert tr.has_ontology and tr.ontology_indptr is not None and tr.ontology_ancestors is not None
    assert tr.vocab_df is not None

    key_to_cid = dict(
        zip(tr.vocab_df["canonical_key"].to_list(), tr.vocab_df["code_id"].to_list(), strict=True)
    )
    t2dm_cid = int(key_to_cid["OMOP:201826"])
    dm_cid = int(key_to_cid["OMOP:201820"])

    torch.manual_seed(3)
    spec = MOTOR(size="tiny", compile_flex=False).build_model_spec(tr.vocab_size)
    assert spec.use_age_rope is True
    assert spec.num_kv_heads == spec.num_heads  # MHA parity
    spec = replace(spec, motor_ont_vocab_size=tr.ontology_vocab_size, surv_n_targets=4)
    model = MotorFoundationModel(spec)
    model.input_emb.set_ontology(tr.ontology_indptr, tr.ontology_ancestors)
    model.eval()

    base_codes = [BOS_ID, t2dm_cid, 5, 6, 7]
    b_ref = _make_synthetic_batch(
        codes=base_codes,
        age_yrs=[25.0, 25.0, 25.01, 25.02, 25.03],
        age_days=[25.0 * 365.25 + d for d in (0.0, 0.0, 0.01, 0.02, 0.03)],
        has_num=[0.0, 0.0, 1.0, 0.0, 0.0],
        num_q=[0.0, 0.0, 0.05, 0.0, 0.0],  # decile 0 (critically low)
        patient_feats=[1.0, 0.0, 0.25, 0.0, 0.0],  # Male
    )
    # 1. Age shift (25yo vs 82yo)
    b_old = _make_synthetic_batch(
        codes=base_codes,
        age_yrs=[82.0, 82.0, 82.01, 82.02, 82.03],
        age_days=[82.0 * 365.25 + d for d in (0.0, 0.0, 0.01, 0.02, 0.03)],
        has_num=[0.0, 0.0, 1.0, 0.0, 0.0],
        num_q=[0.0, 0.0, 0.05, 0.0, 0.0],
        patient_feats=[1.0, 0.0, 0.82, 0.0, 0.0],
    )
    # 2. Pure elapsed-time Age-RoPE shift (same start age 25, 0.03d spacing vs 5y spacing)
    b_long_gap = _make_synthetic_batch(
        codes=base_codes,
        age_yrs=[25.0, 25.0, 25.01, 25.02, 25.03],
        age_days=[25.0 * 365.25 + d for d in (0.0, 0.0, 365.0, 1000.0, 2000.0)],
        has_num=[0.0, 0.0, 1.0, 0.0, 0.0],
        num_q=[0.0, 0.0, 0.05, 0.0, 0.0],
        patient_feats=[1.0, 0.0, 0.25, 0.0, 0.0],
    )
    # 3. Sex shift (Male vs Female)
    b_fem = _make_synthetic_batch(
        codes=base_codes,
        age_yrs=[25.0, 25.0, 25.01, 25.02, 25.03],
        age_days=[25.0 * 365.25 + d for d in (0.0, 0.0, 0.01, 0.02, 0.03)],
        has_num=[0.0, 0.0, 1.0, 0.0, 0.0],
        num_q=[0.0, 0.0, 0.05, 0.0, 0.0],
        patient_feats=[0.0, 1.0, 0.25, 0.0, 0.0],  # Female
    )
    # 4. Numeric lab 10-decile shift (decile 0 vs decile 9)
    b_hi_lab = _make_synthetic_batch(
        codes=base_codes,
        age_yrs=[25.0, 25.0, 25.01, 25.02, 25.03],
        age_days=[25.0 * 365.25 + d for d in (0.0, 0.0, 0.01, 0.02, 0.03)],
        has_num=[0.0, 0.0, 1.0, 0.0, 0.0],
        num_q=[0.0, 0.0, 0.95, 0.0, 0.0],  # decile 9 (critically high)
        patient_feats=[1.0, 0.0, 0.25, 0.0, 0.0],
    )

    with torch.no_grad():
        h_ref = model.encode(b_ref)[0, 4]
        h_old = model.encode(b_old)[0, 4]
        h_gap = model.encode(b_long_gap)[0, 4]
        h_fem = model.encode(b_fem)[0, 4]
        h_hi = model.encode(b_hi_lab)[0, 4]

        assert float((h_old - h_ref).abs().max().item()) > 1e-2, "MOTOR must respond to age"
        assert float((h_gap - h_ref).abs().max().item()) > 1e-3, "MOTOR Age-RoPE must respond to dt"
        assert float((h_fem - h_ref).abs().max().item()) > 1e-3, "MOTOR must respond to sex"
        assert float((h_hi - h_ref).abs().max().item()) > 1e-2, "MOTOR must respond to lab decile"

        # 5. Categorical token DOES roll up ancestors; numeric token SKIPS ancestor rollup (FEMR)
        x_cat_before = model.input_emb(b_ref)[0, 1].clone()
        b_num_t2dm = _make_synthetic_batch(
            codes=base_codes,
            age_yrs=[25.0, 25.0, 25.01, 25.02, 25.03],
            has_num=[0.0, 1.0, 1.0, 0.0, 0.0],
            num_q=[0.0, 0.5, 0.05, 0.0, 0.0],
        )
        x_num_before = model.input_emb(b_num_t2dm)[0, 1].clone()
        model.input_emb.code_emb.weight[dm_cid] += 1.5
        x_cat_after = model.input_emb(b_ref)[0, 1].clone()
        x_num_after = model.input_emb(b_num_t2dm)[0, 1].clone()
        assert float((x_cat_after - x_cat_before).abs().max().item()) > 0.05
        assert float((x_num_after - x_num_before).abs().max().item()) == 0.0


def test_motor_abstract_ancestors_femr_entropy_quantile_bins_and_dedup(tmp_path: Path) -> None:
    """Abstract ontology ancestors, FEMR conditional entropy, quantile bins, dedup & workers."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=60, seed=29)
    # Inject a purely abstract SNOMED ancestor 999001 above T2DM (201826) & DM (201820), plus
    # a duplicate edge to verify deduplication, and an FDA SPL package-insert ancestor 999999
    # to verify non-ontological SPL packaging labels are excluded from ontology.npz.
    con = duckdb.connect(str(db_fp))
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS concept (
            concept_id BIGINT,
            concept_name VARCHAR,
            domain_id VARCHAR,
            vocabulary_id VARCHAR
        )
        """
    )
    con.execute(
        """
        INSERT INTO concept (concept_id, concept_name, domain_id, vocabulary_id)
        VALUES
            (999001, 'Metabolic Disorder SNOMED', 'Condition', 'SNOMED'),
            (999999, 'Acetaminophen Bottle of 100 SPL', 'Drug', 'SPL')
        """
    )
    con.execute(
        """
        INSERT INTO concept_ancestor (
            ancestor_concept_id,
            descendant_concept_id,
            min_levels_of_separation,
            max_levels_of_separation
        )
        VALUES
            (999001, 201826, 2, 2),
            (999001, 201826, 2, 2),
            (999001, 201820, 1, 1),
            (999999, 201826, 1, 1)
        """
    )
    con.close()

    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]
    assert tr.has_ontology and tr.ontology_indptr is not None and tr.ontology_ancestors is not None
    assert tr.ontology_vocab_size > tr.vocab_size
    assert tr.ontology_abs_omop_ids is not None
    assert 999001 in tr.ontology_abs_omop_ids.tolist()
    assert 999999 not in tr.ontology_abs_omop_ids.tolist()

    # Verify zero duplicate ancestor edges for T2DM
    assert tr.vocab_df is not None
    key_to_cid = dict(
        zip(tr.vocab_df["canonical_key"].to_list(), tr.vocab_df["code_id"].to_list(), strict=True)
    )
    t2dm_cid = int(key_to_cid["OMOP:201826"])
    dm_cid = int(key_to_cid["OMOP:201820"])
    a0, a1 = int(tr.ontology_indptr[t2dm_cid]), int(tr.ontology_indptr[t2dm_cid + 1])
    t2dm_ancs = tr.ontology_ancestors[a0:a1].tolist()
    assert len(t2dm_ancs) == len(set(t2dm_ancs)), "Duplicate ancestor edges found!"
    abs_vid = tr.vocab_size + tr.ontology_abs_omop_ids.tolist().index(999001)
    assert abs_vid in t2dm_ancs

    # 1. FEMR conditional hierarchical entropy target selection includes abstract ancestor 999001
    #    and excludes numeric lab concepts.
    surv_spec = build_survival_target_spec(
        tr,
        n_code_targets=32,
        n_lab_targets=0,
        edges_days=MOTOR_DEFAULT_EDGES_DAYS,
        include_numeric_in_codes=False,
        rollup_ontology=True,
        selection="femr_entropy",
        include_abstract_ancestors=True,
        min_anchor_gap_sec=86400,
        daily_anchors=True,
        exclude_numeric_targets=True,
        half_open_bins=True,
    )
    assert surv_spec.vocab_size == tr.ontology_vocab_size
    assert abs_vid in surv_spec.target_code_ids.tolist()
    for cid in surv_spec.target_code_ids.tolist():
        if cid < tr.vocab_size:
            assert not bool(tr.has_num_stats[cid]), f"Numeric concept {cid} polluted MOTOR targets"

    # 2. Production rollup_future_events_with_ontology rolls T2DM -> BOTH DM and abstract 999001
    rc, rt, _, _ = rollup_future_events_with_ontology(
        tr,
        np.array([t2dm_cid], dtype=np.int64),
        np.array([int(40 * SEC_PER_DAY)], dtype=np.int64),
        np.array([-1.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        surv_spec.code_to_slot,
        exclude_numeric=True,
    )
    assert dm_cid in rc.tolist() and abs_vid in rc.tolist()
    assert int(rt[rc == abs_vid][0]) == int(40 * SEC_PER_DAY)

    # 3. Data-driven empirical quantile bins end with +inf and are strictly increasing
    q_edges = estimate_motor_time_bins(tr, surv_spec, n_bins=8, max_seq_len=256, seed=7)
    assert len(q_edges) == 9
    assert q_edges[0] == 0.0 and math.isinf(q_edges[-1]) and q_edges[-1] > 0.0
    assert all(q_edges[i] < q_edges[i + 1] for i in range(len(q_edges) - 1))

    # 4. JSON roundtrip preserves "+inf" without violating RFC 8259 allow_nan=False
    surv_spec_q = replace(surv_spec, edges_days=q_edges)
    meta = surv_spec_q.to_meta_dict()
    assert meta["edges_days"][-1] == "inf"
    rebuilt = SurvivalTargetSpec.from_meta_dict(meta)
    assert (
        math.isinf(rebuilt.edges_days[-1])
        and rebuilt.abs_omop_concept_ids == surv_spec.abs_omop_concept_ids
    )

    # 5. MotorPretrainDataset emits age_days, exact dedup_lens, and runs with persistent_workers
    ds = MotorPretrainDataset(tr, max_seq_len=128, surv_spec=surv_spec_q, seed=5)
    assert len(ds) > 0
    for chk_i in range(min(8, len(ds))):
        assert len(ds[chk_i]["code"]) == int(ds.exact_lens[chk_i])
    item0 = ds[0]
    assert "age_days" in item0 and item0["age_days"].shape == item0["code"].shape
    sampler = PackedBatchSampler(ds.exact_lens, pack_tokens=256, shuffle=True, seed=5)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=2,
        persistent_workers=True,
        collate_fn=lambda xs: collate_packed(xs, fixed_total_len=256, strict_no_drop=True),
    )
    ds.set_epoch(1)
    b1 = next(iter(loader))
    assert b1.age_days is not None
    ds.set_epoch(2)
    b2 = next(iter(loader))
    assert b2.age_days is not None


def test_motor_e2e_pretrain_adapt_all_modes_cross_site_and_cli_benchmark(tmp_path: Path) -> None:
    """E2E MOTOR pretrain -> canonical_linear, structured_ep, Smooth FT, zeroshot & CLI."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=64, seed=41)
    con = duckdb.connect(str(db_fp))
    con.execute(
        """
        INSERT INTO concept_ancestor (
            ancestor_concept_id,
            descendant_concept_id,
            min_levels_of_separation,
            max_levels_of_separation
        )
        VALUES (999002, 201826, 1, 1)
        """
    )
    con.close()
    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]

    # 1. Pretrain MOTOR with data-driven bins, FEMR entropy targets, abstract ancestors & MHA
    recipe = MOTOR(size="tiny", compile_flex=False)
    pt_spec = PretrainSpec(
        max_seq_len=64,
        pack_tokens=256,
        target_tokens=2048,
        eval_every=4,
        val_batches=2,
        log_every=2,
        num_workers=0,
        seed=3,
    )
    ckpt = run_pretrain(
        stores,
        recipe.build_model_spec(tr.vocab_size),
        pt_spec,
        tmp_path / "motor_pt",
    )
    model, surv_spec, ckpt_vocab = load_checkpoint(ckpt, compile_flex=False, device="cpu")
    assert isinstance(model, MotorFoundationModel)
    assert model.spec.use_age_rope is True
    assert model.spec.num_kv_heads == model.spec.num_heads
    assert math.isinf(model.spec.surv_edges_days[-1])
    assert surv_spec is not None and surv_spec.abs_omop_concept_ids
    assert ckpt_vocab is not None

    # Save/load roundtrip matches risk identically
    ckpt2 = save_checkpoint(
        model, tmp_path / "motor_pt_rt", surv_spec=surv_spec, vocab_df=ckpt_vocab
    )
    model_rt, _, _ = load_checkpoint(ckpt2, compile_flex=False, device="cpu")
    assert isinstance(model_rt, MotorFoundationModel)
    item = tr.slice_continuous_v2(
        0, 0, min(8, int(tr.offsets[1] - tr.offsets[0])), max_len=16, emit_age_days=True
    )
    b_chk = collate_packed([item], fixed_total_len=32)
    model.eval()
    model_rt.eval()
    torch.testing.assert_close(
        model.predict_zeroshot_risk(b_chk, horizon_days=365.0),
        model_rt.predict_zeroshot_risk(b_chk, horizon_days=365.0),
        atol=1e-6,
        rtol=1e-6,
    )

    # 2. Build binary & competing-risk OMOP cohorts
    coh_bin = TaskCohort.from_omop_table(
        db_fp, stores, target_cohort_id=1, outcome_cohort_id=2, task_type="binary", max_seq_len=64
    )
    coh_cr = TaskCohort.from_omop_table(
        db_fp,
        stores,
        target_cohort_id=1,
        outcome_cohort_id=2,
        task_type="competing_risk",
        max_seq_len=64,
    )

    # 3. Binary: canonical_linear (1-pass frozen L2-swept logistic) + both (Smooth FT) + zeroshot
    res_bin_cl = run_adapt(
        ckpt,
        stores,
        coh_bin,
        AdaptSpec(
            task_type="binary",
            mode="both",
            readout="canonical_linear",
            max_seq_len=64,
            pack_tokens=256,
            ft_epochs=1,
            ft_max_epochs=1,
            min_steps=2,
            l2_sp=0.1,
            ema_decay=0.95,
            post_warmup_ema=True,
            calibrated_early_stop=True,
            num_workers=0,
            compile_flex=False,
        ),
        tmp_path / "ad_bin_cl",
    )
    assert "linear_probe" in res_bin_cl and "ft" in res_bin_cl
    assert (tmp_path / "ad_bin_cl" / "linear_probe" / "summary.json").exists()
    assert res_bin_cl["linear_probe"]["l2_grid_size"] >= 1
    assert math.isfinite(res_bin_cl["linear_probe"]["held_out"]["brier"])
    assert math.isfinite(res_bin_cl["ft"]["held_out"]["brier"])

    res_bin_ep = run_adapt(
        ckpt,
        stores,
        coh_bin,
        AdaptSpec(
            task_type="binary",
            mode="ep_probe",
            readout="structured_ep",
            max_seq_len=64,
            pack_tokens=256,
            probe_epochs=1,
            probe_max_steps=4,
            num_workers=0,
            compile_flex=False,
        ),
        tmp_path / "ad_bin_ep",
    )
    assert "ep_probe" in res_bin_ep

    # Zero-shot on abstract ontology ancestor target 999002!
    res_bin_zs = run_adapt(
        ckpt,
        stores,
        coh_bin,
        AdaptSpec(
            task_type="binary",
            mode="zeroshot",
            zeroshot_target_codes=("omop:999002",),
            tar_days=365.0,
            max_seq_len=64,
            pack_tokens=256,
            num_workers=0,
            compile_flex=False,
        ),
        tmp_path / "ad_bin_zs",
    )
    assert res_bin_zs["zeroshot"]["zeroshot_method_used"] == "survival"
    assert math.isfinite(res_bin_zs["zeroshot"]["held_out"]["brier"])

    # 4. Competing risk: MOTOR-native final_layer canonical_linear + Smooth FT + zeroshot
    res_cr_cl = run_adapt(
        ckpt,
        stores,
        coh_cr,
        AdaptSpec(
            task_type="competing_risk",
            mode="both",
            readout="canonical_linear",
            tar_days=365.0,
            max_seq_len=64,
            pack_tokens=256,
            ft_epochs=1,
            ft_max_epochs=1,
            min_steps=2,
            l2_sp=0.1,
            ema_decay=0.95,
            post_warmup_ema=True,
            recalibrate_baseline_hazard=True,
            num_workers=0,
            compile_flex=False,
        ),
        tmp_path / "ad_cr_cl",
    )
    assert "linear_probe" in res_cr_cl and "ft" in res_cr_cl
    assert res_cr_cl["linear_probe"]["motor_native_final_layer"] is True
    assert model.surv_head is not None
    expected_head_params = 2 * (model.surv_head.dim - 1) + 2
    expected_fl_params = sum(p.numel() for p in model.surv_head.final_layer.parameters())
    assert res_cr_cl["linear_probe"]["head_params"] == expected_head_params
    assert res_cr_cl["linear_probe"]["final_layer_params"] == expected_fl_params
    assert math.isfinite(res_cr_cl["linear_probe"]["held_out"]["pe_nll"])
    assert math.isfinite(res_cr_cl["ft"]["held_out"]["pe_nll"])

    # Verify LLRD routes pretrained final_layer to lr_backbone + bb_wd, cause weights to lr_head
    clf_chk = DownstreamClassifier(
        model, task_type="competing_risk", n_surv_bins=4, readout="canonical_linear"
    )
    assert clf_chk.motor_canon_surv is not None
    opt_chk = build_llrd_optimizer(
        clf_chk,
        lr_backbone=1e-4,
        lr_head=1e-2,
        llrd=0.9,
        weight_decay=0.01,
        backbone_weight_decay=0.0,
    )
    param_to_pg = {id(p): pg for pg in opt_chk.param_groups for p in pg["params"]}
    fl_pg = param_to_pg[id(clf_chk.motor_canon_surv.final_layer.weight)]
    cw_pg = param_to_pg[id(clf_chk.motor_canon_surv.cause_weight)]
    cb_pg = param_to_pg[id(clf_chk.motor_canon_surv.cause_bias)]
    assert math.isclose(fl_pg["lr"], 1e-4) and math.isclose(fl_pg["weight_decay"], 0.0)
    assert math.isclose(cw_pg["lr"], 1e-2) and math.isclose(cw_pg["weight_decay"], 0.01)
    assert math.isclose(cb_pg["lr"], 1e-2) and math.isclose(cb_pg["weight_decay"], 0.0)

    # Verify reuse_cached_probe=True hits linear_probe/ cache cleanly without refitting
    probe_st_fp = tmp_path / "ad_cr_cl" / "linear_probe" / "head_state.safetensors"
    assert probe_st_fp.exists()
    mtime_before = probe_st_fp.stat().st_mtime_ns
    res_cr_ft_cached = run_adapt(
        ckpt,
        stores,
        coh_cr,
        AdaptSpec(
            task_type="competing_risk",
            mode="ft",
            readout="canonical_linear",
            reuse_cached_probe=True,
            tar_days=365.0,
            max_seq_len=64,
            pack_tokens=256,
            ft_epochs=1,
            ft_max_epochs=1,
            min_steps=2,
            l2_sp=0.1,
            ema_decay=0.95,
            post_warmup_ema=True,
            recalibrate_baseline_hazard=True,
            num_workers=0,
            compile_flex=False,
        ),
        tmp_path / "ad_cr_cl",
    )
    assert "ft" in res_cr_ft_cached and math.isfinite(res_cr_ft_cached["ft"]["held_out"]["pe_nll"])
    assert probe_st_fp.stat().st_mtime_ns == mtime_before

    res_cr_zs = run_adapt(
        ckpt,
        stores,
        coh_cr,
        AdaptSpec(
            task_type="competing_risk",
            mode="zeroshot",
            zeroshot_target_codes=("omop:999002",),
            tar_days=365.0,
            recalibrate_baseline_hazard=True,
            max_seq_len=64,
            pack_tokens=256,
            num_workers=0,
            compile_flex=False,
        ),
        tmp_path / "ad_cr_zs",
    )
    assert res_cr_zs["zeroshot"]["competing_death"] is True
    assert (tmp_path / "ad_cr_zs" / "zeroshot" / "predictions_recalibrated.parquet").exists()

    # 5. Cross-site VocabAligner + ontology ancestor recovery (unseen child -> known parent)
    assert tr.vocab_df is not None
    reduced_ckpt_vocab = ckpt_vocab.filter(pl.col("canonical_key") != "OMOP:201826")
    aligner_raw = VocabAligner.align(tr.vocab_df, reduced_ckpt_vocab)
    key_to_cid = dict(
        zip(tr.vocab_df["canonical_key"].to_list(), tr.vocab_df["code_id"].to_list(), strict=True)
    )
    t2dm_site = int(key_to_cid["OMOP:201826"])
    dm_ckpt = int(
        reduced_ckpt_vocab.filter(pl.col("canonical_key") == "OMOP:201820")["code_id"].to_list()[0]
    )
    assert int(aligner_raw.site_to_ckpt[t2dm_site]) == 2  # UNK before recovery
    aligner_rec = aligner_raw.recover_with_ontology(tr, ckpt_vocab=reduced_ckpt_vocab)
    assert int(aligner_rec.site_to_ckpt[t2dm_site]) == dm_ckpt  # Recovered parent DM!

    # 6. CLI `apollo benchmark` smoke with MOTOR + canonical_linear (fixed AttributeError)
    rc = cli_main(
        [
            "benchmark",
            "--store-dir",
            str(tmp_path / "store"),
            "--omop-db",
            str(db_fp),
            "--target-cohort-id",
            "1",
            "--outcome-cohort-id",
            "2",
            "--out-dir",
            str(tmp_path / "bm_cli"),
            "--recipes",
            "motor",
            "--size",
            "tiny",
            "--task-type",
            "competing_risk",
            "--mode",
            "linear_probe",
            "--readout",
            "canonical_linear",
            "--target-tokens",
            "1024",
            "--max-seq-len",
            "64",
            "--pack-tokens",
            "256",
            "--num-workers",
            "0",
            "--no-compile",
        ]
    )
    assert rc == 0
    bm_tbl = pl.read_parquet(tmp_path / "bm_cli" / "benchmark_table.parquet")
    assert bm_tbl.height == 1
    assert "non_embedding_params" in bm_tbl.columns
    assert int(bm_tbl["non_embedding_params"][0]) > 0

    # 7. CLI fail-closed guard: --surv-rank is valid only for --recipe motor
    with pytest.raises(SpecError, match="--surv-rank"):
        cli_main(
            [
                "pretrain",
                "--store-dir",
                str(tmp_path / "store"),
                "--out-dir",
                str(tmp_path / "bad_rank"),
                "--recipe",
                "unified_v4",
                "--surv-rank",
                "256",
            ]
        )


def test_motor_daily_anchors_same_day_dedup_no_leakage_and_last_day_guard(
    tmp_path: Path,
) -> None:
    """Dropped same-day repeats MUST NOT leak as future targets; partial last day excluded."""
    root = tmp_path / "mini_store"
    sd = root / "train"
    sd.mkdir(parents=True)
    day = int(SEC_PER_DAY)
    (root / "manifest.json").write_text(json.dumps({"schema_version": 2, "vocab_size": 8}))

    # Subj 0 (sub-day): Day 10 08:00 code 3, Day 10 10:00 lab 5, Day 10 20:00 dup code 3 (dropped!),
    #   Day 11 08:00 code 4, obs_end = Day 11 23:59:59.
    # Subj 1 (date-only): Day 10 00:00 code 3, Day 11 00:00 code 4, obs_end = Day 12 00:00:00.
    base_d = 15000
    t_s0 = [
        base_d * day + 8 * 3600,
        base_d * day + 10 * 3600,
        base_d * day + 20 * 3600,
        (base_d + 1) * day + 8 * 3600,
    ]
    t_s1 = [base_d * day, (base_d + 1) * day]
    np.save(sd / "subject_ids.npy", np.array([101, 102], dtype=np.int64))
    np.save(sd / "offsets.npy", np.array([0, 4, 6], dtype=np.int64))
    np.save(sd / "birth_sec.npy", np.array([0, 0], dtype=np.int64))
    np.save(sd / "codes.npy", np.array([3, 5, 3, 4, 3, 4], dtype=np.int32))
    np.save(sd / "times_sec.npy", np.array(t_s0 + t_s1, dtype=np.int64))
    np.save(sd / "num_val.npy", np.array([np.nan, 1.0, np.nan, np.nan, np.nan, np.nan], np.float32))
    np.save(sd / "num_z.npy", np.array([np.nan, 0.0, np.nan, np.nan, np.nan, np.nan], np.float32))
    np.save(sd / "num_q.npy", np.array([-1.0, 0.5, -1.0, -1.0, -1.0, -1.0], np.float32))
    np.save(
        sd / "obs_end_sec.npy",
        np.array([(base_d + 2) * day - 1, (base_d + 2) * day], dtype=np.int64),
    )

    store = TimelineStore(root, "train")
    code_to_slot = np.full(8, -1, dtype=np.int32)
    code_to_slot[3] = 0
    code_to_slot[4] = 1
    surv_spec = SurvivalTargetSpec(
        vocab_size=8,
        base_vocab_size=8,
        target_code_ids=np.array([3, 4], dtype=np.int64),
        target_tail_ids=np.array([0, 0], dtype=np.int64),
        is_death_target=np.array([False, False], dtype=bool),
        code_to_slot=code_to_slot,
        lab_to_base_slot=np.full(8, -1, dtype=np.int32),
        death_ids=(),
        edges_days=MOTOR_DEFAULT_EDGES_DAYS,
        max_anchors_per_doc=0,
        daily_anchors=True,
        exclude_numeric_targets=True,
        half_open_bins=True,
    )

    it0 = store.slice_continuous_v2(
        0, 0, 4, max_len=16, surv_spec=surv_spec, dedup_same_day=True, emit_age_days=True
    )
    # Day 10 20:00 duplicate code 3 was dropped; Day 11 has obs_end on Day 11 -> only Day 10 anchor!
    assert it0["code"].tolist() == [BOS_ID, 3, 5, 4]
    assert it0["surv_anc_pos"].tolist() == [2]  # last kept Day 10 event (lab 5 at 10:00)
    # Dropped Day 10 20:00 repeat of code 3 MUST NOT leak as a future target
    assert math.isinf(float(it0["surv_next_dt"][0, 0]))
    # Next-day code 4 at Day 11 08:00 IS observed with exact dt = 22h from Day 10 10:00
    assert math.isclose(float(it0["surv_next_dt"][0, 1]), 22.0 / 24.0, rel_tol=1e-5, abs_tol=1e-5)

    # Date-only consecutive days retain exact dt = 1.0d (and Day 11 also valid with obs_end Day 12)
    it1 = store.slice_continuous_v2(
        1, 0, 2, max_len=16, surv_spec=surv_spec, dedup_same_day=True, emit_age_days=True
    )
    assert it1["surv_anc_pos"].tolist() == [1, 2]
    assert math.isclose(float(it1["surv_next_dt"][0, 1]), 1.0, rel_tol=1e-6, abs_tol=1e-6)


def test_vocab_aligner_ontology_recovery_order_independent(tmp_path: Path) -> None:
    """recover_with_ontology reads immutable orig_lut so lower unseen IDs cannot shadow known."""
    root = tmp_path / "ont_store"
    sd = root / "train"
    sd.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"schema_version": 2, "vocab_size": 7}))
    np.save(sd / "subject_ids.npy", np.array([1], dtype=np.int64))
    np.save(sd / "offsets.npy", np.array([0, 1], dtype=np.int64))
    np.save(sd / "birth_sec.npy", np.array([0], dtype=np.int64))
    np.save(sd / "codes.npy", np.array([3], dtype=np.int32))
    np.save(sd / "times_sec.npy", np.array([1000], dtype=np.int64))
    np.save(sd / "num_val.npy", np.array([np.nan], dtype=np.float32))
    np.save(sd / "num_z.npy", np.array([np.nan], dtype=np.float32))
    np.save(sd / "num_q.npy", np.array([-1.0], dtype=np.float32))
    # cid=3 (unseen) -> ancestor cid=6 (level 2, known -> ckpt 20)
    # cid=4 (unseen) -> ancestors [cid=3 (level 1, UNSEEN), cid=5 (level 2, known -> ckpt 10)]
    # Buggy in-place mutation recovers cid=3 -> 20 first, then falsely maps cid=4 -> 20 at lvl 1.
    np.savez(
        root / "ontology.npz",
        indptr=np.array([0, 0, 0, 0, 1, 3, 3, 3], dtype=np.int64),
        ancestors=np.array([6, 3, 5], dtype=np.int32),
        min_levels=np.array([2, 1, 2], dtype=np.int16),
        ont_vocab_size=np.array(7, dtype=np.int64),
    )

    store = TimelineStore(root, "train")
    site_vocab = pl.DataFrame(
        {
            "code_id": [0, 1, 2, 3, 4, 5, 6],
            "canonical_key": ["[PAD]", "[BOS]", "[UNK]", "C3", "C4", "C5", "C6"],
        }
    )
    ckpt_vocab = pl.DataFrame(
        {
            "code_id": [0, 1, 2, 10, 20],
            "canonical_key": ["[PAD]", "[BOS]", "[UNK]", "C5", "C6"],
        }
    )
    aligner = VocabAligner.align(site_vocab, ckpt_vocab)
    recovered = aligner.recover_with_ontology(store, ckpt_vocab=ckpt_vocab)
    assert int(recovered.site_to_ckpt[3]) == 20
    assert int(recovered.site_to_ckpt[4]) == 10


def test_canonical_lbfgs_float64_optimality_and_extreme_logits() -> None:
    """L-BFGS-B linear & MOTOR survival probes converge to exact float64 optimality."""
    rng = np.random.default_rng(17)

    # 1. Logistic probe with extreme separable features (|z| > 40) on float32 input matrix
    n, d = 128, 12
    x_f32 = rng.standard_normal((n, d)).astype(np.float32)
    x_f32[:, 0] *= 15.0  # drives extreme logits without clip/gradient mismatch
    y = (x_f32[:, 0] + 0.5 * x_f32[:, 1] > 0.0).astype(np.float64)
    l2 = 1e-2
    theta0 = np.zeros(d + 1, dtype=np.float64)
    theta_hat = _solve_l2_logistic_lbfgs(x_f32, y, l2, theta0)
    x_f64 = x_f32.astype(np.float64)
    z = x_f64 @ theta_hat[:-1] + theta_hat[-1]
    assert float(np.max(np.abs(z))) > 10.0
    diff = (expit(z) - y) / float(n)
    grad_w = x_f64.T @ diff + l2 * theta_hat[:-1]
    grad_b = float(np.sum(diff))
    assert max(float(np.max(np.abs(grad_w))), abs(grad_b)) < 1e-4

    # 2. MOTOR low-rank base-2 survival probe on float32 [N, K, D-1] features
    n_s, k_bins, d_m1 = 96, 4, 8
    b_f32 = rng.standard_normal((n_s, k_bins, d_m1)).astype(np.float32) * 0.5
    expo = rng.uniform(0.5, 10.0, size=(n_s, k_bins)).astype(np.float64)
    ev = (rng.random((n_s, k_bins)) < 0.15).astype(np.float64)
    t0_s = np.zeros(d_m1 + 1, dtype=np.float64)
    t0_s[-1] = -4.0
    th_s = _solve_l2_motor_surv_lbfgs(b_f32, expo, ev, l2, t0_s)
    b_f64 = b_f32.astype(np.float64).reshape(n_s * k_bins, d_m1)
    eta = np.clip((b_f64 @ th_s[:-1]).reshape(n_s, k_bins) + th_s[-1], -30.0, 10.0)
    d_eta = (math.log(2.0) / float(n_s)) * (expo * np.exp2(eta) - ev)
    gw_s = b_f64.T @ d_eta.reshape(-1) + l2 * th_s[:-1]
    gb_s = float(np.sum(d_eta))
    assert max(float(np.max(np.abs(gw_s))), abs(gb_s)) < 1e-4
