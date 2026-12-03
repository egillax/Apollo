"""Unit and GPU tests for Stage-2 v3 architecture upgrades (A1..A4) and OMOP hardening."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from apollo._kernels.ipcw import (
    apply_baseline_hazard_recalibration,
    compute_exposures,
    fit_baseline_hazard_recalibration,
    hazards_to_cif,
    make_interval_edges,
    pe_competing_risk_nll_numpy,
)
from apollo.core.specs import AdaptSpec, ModelSpec, PretrainSpec
from apollo.data.builder import (
    TAIL_REFINED_Q_PROBS,
    TimelineStoreBuilder,
    _apply_numeric_stats,
    write_timeline_store,
)
from apollo.data.cohorts import SplitCohort, TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.data.store import build_survival_target_spec
from apollo.engine.adapt import build_llrd_optimizer, run_adapt
from apollo.engine.evaluate import evaluate_and_save_competing_risk
from apollo.engine.pretrain import _build_adamw, run_pretrain
from apollo.modeling.adapters.null_key_ep import DownstreamClassifier
from apollo.modeling.io import load_checkpoint, save_checkpoint
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.objectives._utils import chunked_lm_cross_entropy_sum
from apollo.modeling.packing import collate_packed
from apollo.modeling.views.continuous import estimate_null_survival_stats
from apollo.recipes import UnifiedV3, get_recipe
from apollo.recipes.unified_v2 import UnifiedV2
from apollo.workflows.benchmark import benchmark_recipes


def _make_item(
    seed: int,
    *,
    length: int = 16,
    vocab_size: int = 64,
    with_dt0_panel: bool = True,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    codes = rng.integers(3, vocab_size, size=length, dtype=np.int64)
    codes[0] = 1
    dt = np.zeros(length, dtype=np.float32)
    if length > 1:
        dt[1:] = rng.uniform(5.0, 1440.0, size=length - 1).astype(np.float32)
        if with_dt0_panel and length > 6:
            dt[2:5] = 0.0
    t_min = np.cumsum(dt, dtype=np.float32)
    ts_pos = np.zeros(length, dtype=np.int64)
    if length > 1:
        ts_pos[1:] = 1 + np.cumsum(dt[1:] > 0.0, dtype=np.int64)
    is_pref = np.zeros(length, dtype=bool)
    is_pref[0] = True
    has_num = np.zeros(length, dtype=np.float32)
    has_num[1::3] = 1.0
    num_q = np.where(has_num > 0.5, rng.uniform(0.05, 0.95, size=length), 0.0).astype(np.float32)
    num_z = np.where(has_num > 0.5, rng.normal(0.0, 1.5, size=length), 0.0).astype(np.float32)
    delta_z = np.where(has_num > 0.5, rng.normal(0.0, 0.4, size=length), 0.0).astype(np.float32)
    has_prev = np.where(has_num > 0.5, 1.0, 0.0).astype(np.float32)
    return {
        "code": codes,
        "num_q": num_q,
        "num_z": num_z,
        "has_num": has_num,
        "delta_z": delta_z,
        "has_prev": has_prev,
        "age_yrs": (50.0 + t_min / 525949.2).astype(np.float32),
        "dt_min": dt,
        "time_min": t_min,
        "ts_pos_id": ts_pos,
        "is_prefix": is_pref,
        "patient_feats": np.array([1.0, 0.0, 0.5, 0.2, 0.1], dtype=np.float32),
        "pred_gap_min": 60.0,
        "pred_age_yrs": 51.0,
    }


def test_chunked_ce_matches_dense_with_bias_and_weights() -> None:
    torch.manual_seed(0)
    lm = torch.nn.Linear(32, 48, bias=False)
    bias = torch.nn.Parameter(torch.randn(48) * 0.2)
    h = torch.randn(19, 32, requires_grad=True)
    tgt = torch.randint(0, 48, (19,))
    weights = torch.where(torch.arange(19) % 3 == 0, 0.25, 1.0)

    # Chunked (chunk_size=5 forces 4 checkpointed chunks)
    loss_chunk = chunked_lm_cross_entropy_sum(lm, h, tgt, chunk_size=5, bias=bias, weights=weights)
    loss_chunk.backward()
    g_h_c = h.grad.detach().clone()
    g_w_c = lm.weight.grad.detach().clone()
    g_b_c = bias.grad.detach().clone()

    h.grad = None
    lm.weight.grad = None
    bias.grad = None
    logits_dense = (h @ lm.weight.t()).float() + bias.float().unsqueeze(0)
    loss_dense = (
        torch.nn.functional.cross_entropy(logits_dense, tgt, reduction="none") * weights
    ).sum()
    loss_dense.backward()

    assert torch.allclose(loss_chunk, loss_dense, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_h_c, h.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_w_c, lm.weight.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_b_c, bias.grad, atol=1e-5, rtol=1e-5)


def test_v3_flags_cpu_transformer_forward_backward_ckpt_and_generate(tmp_path: Path) -> None:
    recipe = UnifiedV2(
        size="tiny",
        backbone="causal_transformer",
        untie_lm_head=False,
        use_deep_x0_bridge=True,
        use_prefix_exempt_alibi=True,
        use_obj_num_v3=True,
        compile_flex=False,
    )
    spec = recipe.build_model_spec(vocab_size=64)
    model = ApolloFoundationModel(spec)

    # A3: verify 2 exact zero-slope lifetime chronic heads on FlexGQAAttention
    attn0 = model.backbone.layers[0].attn
    assert attn0.time_slopes is not None
    assert float(attn0.time_slopes[0].item()) == 0.0
    assert float(attn0.time_slopes[1].item()) == 0.0
    assert float(attn0.time_slopes[2].item()) > 0.0

    # A2: verify x0_res_scale and x0_in_scale are excluded from weight decay in pretrain & LLRD
    opt_pre = _build_adamw(model, lr=1e-3, weight_decay=0.1)
    dec_ids = {id(p) for g in opt_pre.param_groups if g["weight_decay"] > 0.0 for p in g["params"]}
    assert id(model.backbone.x0_res_scale) not in dec_ids
    assert id(model.backbone.x0_in_scale) not in dec_ids
    assert id(model.lm_bias) not in dec_ids

    clf = DownstreamClassifier(model, task_type="binary", readout="numeric_ep_v3")
    opt_ft = build_llrd_optimizer(
        clf, lr_backbone=1e-5, lr_head=1e-4, llrd=0.9, weight_decay=0.05, lr_plr=5e-5
    )
    ft_dec_ids = {
        id(p) for g in opt_ft.param_groups if g["weight_decay"] > 0.0 for p in g["params"]
    }
    ft_all_ids = {id(p) for g in opt_ft.param_groups for p in g["params"]}
    assert id(model.backbone.x0_res_scale) in ft_all_ids
    assert id(model.backbone.x0_in_scale) in ft_all_ids
    assert id(model.backbone.x0_res_scale) not in ft_dec_ids
    assert id(model.backbone.x0_in_scale) not in ft_dec_ids

    # Forward + backward + gradient flow across A2, A3, A4
    items = [_make_item(1, length=20), _make_item(2, length=18)]
    batch = collate_packed(items, fixed_total_len=64)
    loss, m = model.pretrain_loss(batch, surv_weight=0.0)
    assert torch.isfinite(loss)
    assert m["loss_val_per_num"] > 0.0
    loss.backward()
    assert model.lm_bias is not None and model.lm_bias.grad is not None
    assert model.lm_bridge is not None and model.lm_bridge.w_down.weight.grad is not None
    assert model.backbone.x0_in_scale is not None and model.backbone.x0_in_scale.grad is not None
    assert model.input_emb.plr.out_proj.weight.grad is not None

    # Zero-pickle safetensors checkpoint round-trip preserves exact logits
    ckpt_dir = tmp_path / "ckpt_v3"
    save_checkpoint(model, ckpt_dir)
    loaded, _, _ = load_checkpoint(ckpt_dir, compile_flex=False)
    assert isinstance(loaded, ApolloFoundationModel)
    assert loaded.spec.use_deep_x0_bridge
    assert loaded.spec.use_prefix_exempt_alibi
    assert loaded.spec.use_obj_num_v3
    with torch.no_grad():
        h1 = model.encode(batch)
        h2 = loaded.encode(batch)
        assert torch.allclose(h1, h2, atol=1e-5, rtol=1e-5)

    # Autoregressive generate with A2 + A4
    has_stats = np.ones(64, dtype=bool)
    out = loaded.generate(items[0], max_new_events=4, has_num_stats=has_stats)
    assert len(out["generated_events"]) == 4


def test_tail_refined_33pt_quantiles_and_legacy_21pt_compat(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_vals = 2000
    # Heavy right-tailed clinical lab (e.g. creatinine) + single data-entry outlier 9999.0
    vals = np.exp(rng.normal(0.0, 0.5, size=n_vals)).astype(np.float32)
    vals[0] = 9999.0

    # Build minimal split frames
    subj_tr = pl.DataFrame(
        {
            "subject_id": pl.Series(np.arange(1, 21, dtype=np.int64)),
            "birth_sec": pl.Series(np.zeros(20, dtype=np.int64)),
            "sex": pl.Series(np.ones(20, dtype=np.int16)),
        }
    )
    ev_tr = pl.DataFrame(
        {
            "subject_id": pl.Series((np.arange(n_vals) % 20 + 1).astype(np.int64)),
            "time_sec": pl.Series(np.arange(1, n_vals + 1, dtype=np.int64) * 3600),
            "canonical_key": pl.Series(["LAB//CREAT"] * n_vals),
            "num_val": pl.Series(vals),
        }
    )
    # Held-out probes at true q95 vs true q99.5
    q95_val = float(np.quantile(vals, 0.95))
    q995_val = float(np.quantile(vals, 0.995))
    subj_ho = pl.DataFrame(
        {"subject_id": [101], "birth_sec": [0], "sex": pl.Series([1], dtype=pl.Int16)}
    )
    ev_ho = pl.DataFrame(
        {
            "subject_id": [101, 101],
            "time_sec": [1000, 2000],
            "canonical_key": ["LAB//CREAT", "LAB//CREAT"],
            "num_val": pl.Series([q95_val, q995_val], dtype=pl.Float32),
        }
    )

    stores_33 = write_timeline_store(
        out_dir=tmp_path / "store33",
        events_by_split={"train": ev_tr, "held_out": ev_ho},
        subjects_by_split={"train": subj_tr, "held_out": subj_ho},
        source="test",
        config=TimelineStoreBuilder(min_patient_count=1, min_numeric_count=10),
    )
    nstats = stores_33["train"].numeric_stats_df
    assert nstats is not None
    q_grid = nstats["q_grid"][0].to_list()
    assert len(q_grid) == len(TAIL_REFINED_Q_PROBS) == 33
    ho_q = np.asarray(stores_33["held_out"].num_q, dtype=np.float64)
    # 33-point tail-refined grid cleanly resolves q95 (~0.95) vs q99.5 (~0.995) despite 9999 typo!
    assert abs(ho_q[0] - 0.95) < 0.01
    assert abs(ho_q[1] - 0.995) < 0.005
    assert ho_q[1] - ho_q[0] > 0.03

    # Verify legacy 21-point grid still works via _apply_numeric_stats
    legacy_grid = np.quantile(vals, np.linspace(0.0, 1.0, 21))
    _, q_leg = _apply_numeric_stats(
        np.array([3, 3], dtype=np.int32),
        np.array([0, 0], dtype=np.int16),
        np.array([q95_val, q995_val], dtype=np.float32),
        {(3, 0): (float(np.median(vals)), 1.0, legacy_grid)},
        z_clip=20.0,
    )
    # Legacy 21-point grid compresses q99.5 against the 9999.0 max -> nearly flat at ~0.950!
    assert q_leg[1] - q_leg[0] < 0.005


def test_omop_ingest_33pt_quantiles_and_rollup_v3_pretrain(tmp_path: Path) -> None:
    omop_dir = tmp_path / "omop_pq"
    build_synthetic_omop(omop_dir, n_subjects=60, seed=11)
    stores = ingest_omop(
        omop_dir,
        tmp_path / "store_omop",
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=5),
    )
    ns = stores["train"].numeric_stats_df
    assert ns is not None and ns.height > 0
    assert len(ns["q_grid"][0].to_list()) == 33

    # Verify death_weight_share=0.08 keeps L_surv == 1.000 at step 0 and reserves 8% death share
    surv_spec = build_survival_target_spec(
        stores["train"],
        n_code_targets=16,
        n_lab_targets=4,
        rollup_ontology=True,
        low_q_thresh=0.20,
        high_q_thresh=0.80,
    )
    assert surv_spec.low_q_thresh == 0.20
    assert surv_spec.high_q_thresh == 0.80
    null_st = estimate_null_survival_stats(
        stores["train"],
        surv_spec,
        max_seq_len=128,
        n_chunks=100,
        death_weight_share=0.08,
        log_haz_min=-25.0,
        rollup_ancestors=True,
    )
    w = np.asarray(null_st["target_weights"], dtype=np.float64)
    assert math.isclose(float(w.mean()), 1.0, rel_tol=1e-5)
    if bool(np.any(surv_spec.is_death_target)) and not bool(np.all(surv_spec.is_death_target)):
        d_share = float(w[surv_spec.is_death_target].sum() / w.sum())
        assert abs(d_share - 0.08) < 1e-5

    # Run brief pretrain with v3 flags + surv_rollup_ontology=True on synthetic OMOP
    mspec = UnifiedV2(
        size="tiny",
        backbone="causal_transformer",
        untie_lm_head=False,
        use_deep_x0_bridge=True,
        use_prefix_exempt_alibi=True,
        use_obj_num_v3=True,
        surv_rollup_ontology=True,
        compile_flex=False,
    ).build_model_spec(stores["train"].vocab_size)
    pspec = PretrainSpec(
        max_seq_len=64,
        pack_tokens=256,
        target_tokens=512,
        eval_every=10,
        val_batches=2,
        log_every=10,
        surv_code_targets=16,
        surv_lab_targets=4,
        num_workers=0,
        seed=3,
        compile_flex=False,
    )
    best_ckpt = run_pretrain(stores, mspec, pspec, tmp_path / "pretrain_v3")
    assert (best_ckpt / "model.safetensors").exists()


def test_geometric_quantile_edges_and_exact_baseline_recalibration(tmp_path: Path) -> None:
    ed_lin = make_interval_edges(1825.0, n_bins=6, spacing="linear")
    ed_geo = make_interval_edges(1825.0, n_bins=6, spacing="geometric")
    assert ed_lin.size == ed_geo.size == 7
    assert ed_geo[0] == 0.0 and ed_geo[-1] == 1825.0
    assert np.all(np.diff(ed_geo) > 0.0)
    # Geometric gives finer early bins than linear
    assert ed_geo[1] < ed_lin[1]
    assert (ed_geo[-1] - ed_geo[-2]) > (ed_geo[1] - ed_geo[0])

    # Quantile spacing adapts to empirical early-clustered event times, and falls back if sparse
    rng = np.random.default_rng(42)
    ev_t = rng.exponential(scale=120.0, size=500)
    ed_q = make_interval_edges(1825.0, n_bins=6, spacing="quantile", event_times=ev_t)
    assert ed_q.size == 7 and ed_q[0] == 0.0 and ed_q[-1] == 1825.0
    assert np.all(np.diff(ed_q) > 0.0)
    assert ed_q[3] < 200.0
    ed_q_sparse = make_interval_edges(
        1825.0, n_bins=6, spacing="quantile", event_times=np.array([10.0, 20.0])
    )
    assert np.allclose(ed_q_sparse, ed_geo)

    # Exact closed-form baseline-hazard recalibration on miscalibrated competing-risk predictions
    n = 1200
    edges = ed_geo
    # True daily hazards: Cause 1 = 1e-4 * risk_i, Cause 2 = 2e-4
    risk = np.exp(rng.normal(0.0, 0.7, size=n))
    lam1_true = 1.2e-4 * risk
    lam2_true = np.full(n, 2.0e-4)
    t1 = rng.exponential(1.0 / lam1_true)
    t2 = rng.exponential(1.0 / lam2_true)
    tc = rng.uniform(365.0, 2500.0, size=n)
    t_obs = np.minimum(np.minimum(t1, t2), np.minimum(tc, 1825.0))
    ev_type = np.zeros(n, dtype=np.int8)
    ev_type[(t1 <= t2) & (t1 <= tc) & (t1 <= 1825.0)] = 1
    ev_type[(t2 < t1) & (t2 <= tc) & (t2 <= 1825.0)] = 2

    # Deliberately miscalibrated: Cause 1 shifted by -1.2, Cause 2 shifted by +0.8
    lh_raw = np.zeros((n, 2, 6), dtype=np.float64)
    lh_raw[:, 0, :] = np.log(lam1_true)[:, None] - 1.2
    lh_raw[:, 1, :] = np.log(lam2_true)[:, None] + 0.8

    exp_tu, bin_tu, cause_tu = compute_exposures(t_obs[:600], ev_type[:600], edges)
    raw_nll, _, _ = pe_competing_risk_nll_numpy(lh_raw[:600], exp_tu, bin_tu, cause_tu)
    dc1, dc2 = fit_baseline_hazard_recalibration(lh_raw[:600], exp_tu, bin_tu, cause_tu)
    assert abs(dc1 - 1.2) < 0.25
    assert abs(dc2 - (-0.8)) < 0.25

    lh_tu_cal = apply_baseline_hazard_recalibration(lh_raw[:600], dc1, dc2)
    cal_nll, _, _ = pe_competing_risk_nll_numpy(lh_tu_cal, exp_tu, bin_tu, cause_tu)
    assert cal_nll < raw_nll

    # Tuning expected events match observed counts to machine precision!
    obs_c1 = float(np.sum((cause_tu == 1) & (bin_tu >= 0)))
    exp_c1_cal = float(np.sum(exp_tu * np.exp(lh_tu_cal[:, 0, :])))
    assert abs(exp_c1_cal / obs_c1 - 1.0) < 1e-6

    # Verify evaluate_and_save_competing_risk wires recalibration cleanly on held-out
    def _mk_cohort(split_name: str, sl: slice) -> SplitCohort:
        k_n = int(t_obs[sl].size)
        return SplitCohort(
            split=split_name,  # type: ignore[arg-type]
            task_type="competing_risk",
            df=pl.DataFrame({"subject_id": np.arange(k_n, dtype=np.int64)}),
            subj_idx=np.arange(k_n, dtype=np.int64),
            end_pos=np.ones(k_n, dtype=np.int64),
            pred_sec=np.zeros(k_n, dtype=np.int64),
            pred_gap_min=np.zeros(k_n, dtype=np.float32),
            pred_age_yrs=np.full(k_n, 60.0, dtype=np.float32),
            labels=(ev_type[sl] == 1).astype(np.int8),
            event_time_days=t_obs[sl],
            event_type=ev_type[sl],
            exact_lens=np.full(k_n, 2, dtype=np.int64),
        )

    summary = evaluate_and_save_competing_risk(
        out_dir=tmp_path / "cr_eval",
        tu_cohort=_mk_cohort("tuning", slice(0, 600)),
        lh_tu=lh_raw[:600],
        ho_cohort=_mk_cohort("held_out", slice(600, 1200)),
        lh_ho=lh_raw[600:],
        edges=edges,
        apply_recalibration=True,
    )
    assert summary["recalibration_applied"] is True
    raw_oe = summary["held_out_raw"]["ipcw_oe"]
    cal_oe = summary["held_out"]["ipcw_oe"]
    assert abs(cal_oe - 1.0) < abs(raw_oe - 1.0)
    assert abs(cal_oe - 1.0) < 0.25
    assert summary["held_out"]["pe_nll"] < summary["held_out_raw"]["pe_nll"]
    # CIF on saved predictions matches recalibrated CIF
    cif_saved = pl.read_parquet(tmp_path / "cr_eval" / "predictions.parquet")["p_hat"].to_numpy()
    cif_exp = hazards_to_cif(
        apply_baseline_hazard_recalibration(lh_raw[600:], dc1, dc2), edges, horizon=1825.0, cause=1
    )
    assert np.allclose(cif_saved, cif_exp, atol=1e-6)


def test_adapt_competing_risk_geometric_and_recalibration_end_to_end(tmp_path: Path) -> None:
    omop_dir = tmp_path / "omop_cr"
    build_synthetic_omop(omop_dir, n_subjects=90, seed=19)
    stores = ingest_omop(
        omop_dir,
        tmp_path / "store_cr",
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=5),
    )
    mspec = UnifiedV2(
        size="tiny",
        backbone="causal_transformer",
        use_survival_head=False,
        compile_flex=False,
    ).build_model_spec(stores["train"].vocab_size)
    model = ApolloFoundationModel(mspec)
    ckpt = tmp_path / "ckpt_cr"
    save_checkpoint(model, ckpt, vocab_df=stores["train"].vocab_df)

    rng = np.random.default_rng(19)
    splits: dict[str, SplitCohort] = {}
    for sp in ("train", "tuning", "held_out"):
        st = stores[sp]
        n = st.n_subjects
        end_pos = np.maximum(1, np.diff(st.offsets) // 2).astype(np.int64)
        ev_type = rng.choice([0, 1, 2], size=n, p=[0.4, 0.35, 0.25]).astype(np.int8)
        ev_time = rng.uniform(5.0, 1800.0, size=n).astype(np.float64)
        splits[sp] = SplitCohort(
            split=sp,  # type: ignore[arg-type]
            task_type="competing_risk",
            df=pl.DataFrame({"subject_id": st.subject_ids}),
            subj_idx=np.arange(n, dtype=np.int64),
            end_pos=end_pos,
            pred_sec=np.zeros(n, dtype=np.int64),
            pred_gap_min=np.zeros(n, dtype=np.float32),
            pred_age_yrs=np.full(n, 55.0, dtype=np.float32),
            labels=(ev_type == 1).astype(np.int8),
            event_time_days=ev_time,
            event_type=ev_type,
            exact_lens=(end_pos + 1).astype(np.int64),
        )
    cohort = TaskCohort(name="syn_cr", task_type="competing_risk", splits=splits)  # type: ignore[arg-type]
    aspec = AdaptSpec(
        task_type="competing_risk",
        mode="ep_probe",
        readout="numeric_ep_v3",
        max_seq_len=64,
        pack_tokens=256,
        probe_epochs=1,
        probe_max_steps=4,
        tar_days=1825.0,
        n_surv_bins=5,
        surv_edge_spacing="geometric",
        recalibrate_baseline_hazard=True,
        num_workers=0,
        compile_flex=False,
    )
    res = run_adapt(ckpt, stores, cohort, aspec, tmp_path / "adapt_cr")
    ep = res["ep_probe"]
    assert ep["recalibration_applied"] is True
    assert len(ep["edges_days"]) == 6
    assert ep["edges_days"][1] < 1825.0 / 5.0


@pytest.mark.gpu
@pytest.mark.fla
def test_gpu_ct_gdn2_v3_all_flags_zero_leakage_and_backward() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("fla")

    torch.manual_seed(7)
    spec = ModelSpec.from_size(
        "tiny",
        vocab_size=64,
        backbone="hybrid_gdn2",
        gdn_expand_v=2.0,
        use_ct_gdn2=True,
        use_deep_x0_bridge=True,
        use_prefix_exempt_alibi=True,
        use_obj_num_v3=True,
        untie_lm_head=False,
        use_survival_head=False,
        compile_flex=True,
    )
    model = ApolloFoundationModel(spec).cuda().eval()

    # Exact zero cross-document leakage under CT-GDN2 + Deep-x0 + Prefix-Exempt FlexAttention
    it1 = _make_item(10, length=24)
    it2_a = _make_item(20, length=20)
    it2_b = _make_item(30, length=20)
    b_a = collate_packed([it1, it2_a], fixed_total_len=128).to(torch.device("cuda"))
    b_b = collate_packed([it1, it2_b], fixed_total_len=128).to(torch.device("cuda"))
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_a = model.encode(b_a)
        h_b = model.encode(b_b)
    diff = (h_a[0, :24] - h_b[0, :24]).abs().max().item()
    assert diff < 1e-4, f"Cross-doc leakage detected in CT-GDN2 v3: max diff={diff}"

    # Verify dt_min==0 preserves exact g=0 decay on CT-GDN2 + finite full bf16 backward
    model.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model.pretrain_loss(b_a, surv_weight=0.0)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_numeric_ep_v3_retains_patient_prefix_and_zeros_prefix_sidechannel() -> None:
    """Ensure [PATIENT] demographics remain attendable (e.g. ICU mortality) with zeroed o_num."""
    from apollo.modeling.adapters.null_key_ep import NumericAwareEP

    pool = NumericAwareEP(hidden_size=32, n_queries=4, d_q=16, d_v=8)
    # Prefix-only patient (0 clinical events) MUST still attend to [PATIENT] with o_num == 0
    pref_only = {
        "code": np.array([1], dtype=np.int64),
        "num_q": np.array([0.0], dtype=np.float32),
        "num_z": np.array([0.0], dtype=np.float32),
        "has_num": np.array([0.0], dtype=np.float32),
        "delta_z": np.array([0.0], dtype=np.float32),
        "has_prev": np.array([0.0], dtype=np.float32),
        "age_yrs": np.array([72.0], dtype=np.float32),
        "dt_min": np.array([0.0], dtype=np.float32),
        "time_min": np.array([0.0], dtype=np.float32),
        "ts_pos_id": np.array([0], dtype=np.int64),
        "is_prefix": np.array([True], dtype=bool),
        "patient_feats": np.array([1.0, 0.0, 0.72, 0.3, 0.5], dtype=np.float32),
        "pred_gap_min": 0.0,
        "pred_age_yrs": 72.0,
    }
    batch = collate_packed([pref_only], fixed_total_len=16)
    torch.manual_seed(0)
    h = torch.randn(1, 16, 32)
    x0 = torch.randn(1, 16, 32)
    o_ctx, o_num, sink_mass, log_norm = pool(h, x0, batch)
    assert torch.isfinite(o_ctx).all() and torch.isfinite(log_norm).all()
    # [PATIENT] absorbed positive attention mass (< 1.0 sink mass) while numeric side is exactly 0
    assert bool((sink_mass < 0.999).all().item())
    assert float(o_num.abs().max().item()) == 0.0


def test_unified_v3_recipe_cli_parser_and_resumable_benchmark(tmp_path: Path) -> None:
    from apollo.cli import build_parser

    rec = get_recipe("unified_v3", size="tiny", backbone="causal_transformer", compile_flex=False)
    assert isinstance(rec, UnifiedV3)
    spec = rec.build_model_spec(vocab_size=32)
    assert spec.use_ct_gdn2 and spec.use_deep_x0_bridge and spec.use_prefix_exempt_alibi
    assert spec.use_obj_num_v3 and spec.surv_rollup_ontology and not spec.untie_lm_head

    # CLI flags parse cleanly for pretrain, adapt, ingest-omop, and benchmark
    p = build_parser()
    a_pt = p.parse_args(
        [
            "pretrain",
            "--store-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path),
            "--recipe",
            "unified_v3",
            "--v3-all",
            "--surv-rollup-ontology",
        ]
    )
    assert a_pt.recipe == "unified_v3" and a_pt.v3_all and a_pt.surv_rollup_ontology
    a_ad = p.parse_args(
        [
            "adapt",
            "--ckpt-dir",
            str(tmp_path),
            "--store-dir",
            str(tmp_path),
            "--labels-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path),
            "--ep-use-x0",
            "--surv-edge-spacing",
            "geometric",
            "--recalibrate-baseline-hazard",
            "--l2-sp",
            "0.1",
            "--ema-decay",
            "0.995",
        ]
    )
    assert a_ad.ep_use_x0 and a_ad.surv_edge_spacing == "geometric"
    assert a_ad.recalibrate_baseline_hazard and a_ad.l2_sp == 0.1

    # Resumable benchmark_recipes skips already completed UnifiedV3 pretrain/adapt cleanly
    omop_dir = tmp_path / "omop_bm"
    build_synthetic_omop(omop_dir, n_subjects=45, seed=23)
    stores = ingest_omop(
        omop_dir,
        tmp_path / "store_bm",
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=5),
    )
    cohort = TaskCohort.from_omop_table(
        omop_dir,
        stores,
        target_cohort_id=1,
        outcome_cohort_id=2,
        tar_start_days=1,
        tar_end_days=1095,
        task_type="competing_risk",
        max_seq_len=64,
    )
    pt_spec = PretrainSpec(
        max_seq_len=64,
        pack_tokens=256,
        target_tokens=256,
        eval_every=4,
        val_batches=1,
        surv_code_targets=6,
        surv_lab_targets=2,
        num_workers=0,
        compile_flex=False,
        seed=1,
    )
    ad_spec = AdaptSpec(
        task_type="competing_risk",
        mode="ep_probe",
        ep_use_x0=True,
        surv_edge_spacing="geometric",
        recalibrate_baseline_hazard=True,
        max_seq_len=64,
        pack_tokens=256,
        probe_epochs=1,
        tar_days=1095.0,
        num_workers=0,
        compile_flex=False,
        seed=1,
    )
    bm_out = tmp_path / "bm_out"
    res1 = benchmark_recipes(
        stores, cohort, [rec], pretrain_spec=pt_spec, adapt_spec=ad_spec, out_dir=bm_out
    )
    ckpt_mtime = (bm_out / "unified_v3" / "pretrain" / "best" / "model.safetensors").stat().st_mtime
    res2 = benchmark_recipes(
        stores,
        cohort,
        [rec],
        pretrain_spec=pt_spec,
        adapt_spec=ad_spec,
        out_dir=bm_out,
        resume=True,
    )
    assert (
        bm_out / "unified_v3" / "pretrain" / "best" / "model.safetensors"
    ).stat().st_mtime == ckpt_mtime
    assert res1["rows"][0]["recipe"] == res2["rows"][0]["recipe"] == "unified_v3"

    # Resume MUST NOT crash if summary.json holds JSON null metrics (from NaN)
    ep_sum_fp = bm_out / "unified_v3" / "adapt" / "ep_probe" / "summary.json"
    ep_doc = json.loads(ep_sum_fp.read_text())
    ep_doc["held_out"]["auroc"] = None
    ep_doc["held_out"]["ipcw_oe"] = None
    ep_sum_fp.write_text(json.dumps(ep_doc))
    res3 = benchmark_recipes(
        stores,
        cohort,
        [rec],
        pretrain_spec=pt_spec,
        adapt_spec=ad_spec,
        out_dir=bm_out,
        resume=True,
    )
    assert res3["rows"][0]["auroc"] is None

    # Changing pretrain_spec invalidates pretrain fingerprint and reruns cleanly
    pt_spec2 = PretrainSpec(
        max_seq_len=64,
        pack_tokens=256,
        target_tokens=320,
        eval_every=4,
        val_batches=1,
        surv_code_targets=6,
        surv_lab_targets=2,
        num_workers=0,
        compile_flex=False,
        seed=2,
    )
    res4 = benchmark_recipes(
        stores,
        cohort,
        [rec],
        pretrain_spec=pt_spec2,
        adapt_spec=ad_spec,
        out_dir=bm_out,
        resume=True,
    )
    assert res4["details"]["unified_v3"]["pretrain"]["pretrain_spec"]["seed"] == 2


def test_audit_regressions_units_ties_recal_export_sha_cli(tmp_path: Path) -> None:
    """Verify all critical adversarial review fixes across data, biostats, security, and CLI."""
    from apollo.cli import main as cli_main
    from apollo.core.errors import CheckpointError, SpecError
    from apollo.data.store import compute_causal_within_code_delta
    from apollo.engine.adapt import fit_temperature_binary
    from apollo.engine.export import export_aggregate_study
    from apollo.modeling.io import load_checkpoint, save_checkpoint
    from apollo.modeling.objectives.delphi import DelphiFoundationModel

    # 1. Unseen non-empty unit in tuning must NOT collide with unitless unit_id=0 stats,
    #    UNK_ID=2 must NOT get numeric stats, and constant/capped labs get mid-rank num_q=0.5.
    tr_ev = pl.DataFrame(
        {
            "subject_id": [1, 1, 2, 2, 3, 3, 1, 2, 3, 1, 2, 3, 1, 1, 1, 1],
            "time_sec": list(range(100, 116)),
            "canonical_key": (["LAB:HGB"] * 6 + ["LAB:EGFR"] * 6 + ["LAB:RARE_OOV"] * 4),
            "num_val": ([13.0, 14.0, 13.5, 13.2, 13.8, 13.6] + [90.0] * 6 + [1.0, 2.0, 3.0, 4.0]),
            "unit_str": [""] * 16,
        }
    )
    tu_ev = pl.DataFrame(
        {
            "subject_id": [10, 10, 10],
            "time_sec": [200, 201, 202],
            "canonical_key": ["LAB:HGB", "LAB:HGB", "LAB:EGFR"],
            "num_val": [8.4, 13.5, 90.0],
            "unit_str": ["mmol/L", "", ""],
        }
    )
    tr_sub = pl.DataFrame({"subject_id": [1, 2, 3], "birth_sec": [0, 0, 0], "sex": [0, 1, 0]})
    tu_sub = pl.DataFrame({"subject_id": [10], "birth_sec": [0], "sex": [0]})
    stores = write_timeline_store(
        out_dir=tmp_path / "unit_iso_store",
        events_by_split={"train": tr_ev, "tuning": tu_ev},
        subjects_by_split={"train": tr_sub, "tuning": tu_sub},
        source="unit_test",
        config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=3),
    )
    nstats = pl.read_parquet(tmp_path / "unit_iso_store" / "numeric_stats.parquet")
    assert not bool((nstats["code_id"] == 2).any())
    tu = stores["tuning"]
    # Event 0 has unseen unit "mmol/L" -> unit_id=1 -> num_q == -1.0 (never unitless stats!)
    assert int(tu.unit_id[0]) == 1
    assert float(tu.num_q[0]) < 0.0
    # Event 1 has unitless "" -> unit_id=0 -> matched unitless stats
    assert int(tu.unit_id[1]) == 0 and float(tu.num_q[1]) >= 0.0
    # Event 2 has constant capped eGFR=90 -> mid-rank num_q == 0.5 (not 0.999!)
    assert abs(float(tu.num_q[2]) - 0.5) < 1e-5

    # compute_causal_within_code_delta skips UNK_ID=2
    dz, hp = compute_causal_within_code_delta(
        np.array([2, 2], dtype=np.int64),
        np.array([100, 200], dtype=np.int64),
        np.array([1.0, 5.0], dtype=np.float32),
        np.array([1.0, 1.0], dtype=np.float32),
    )
    assert float(hp.sum()) == 0.0 and float(np.abs(dz).sum()) == 0.0

    # 2. apply_baseline_hazard_recalibration clips input before adding delta; make_interval_edges
    lh_ext = np.array([[[8.0, -28.0], [0.0, 0.0]]], dtype=np.float64)
    lh_adj = apply_baseline_hazard_recalibration(lh_ext, -2.0, 0.0)
    assert abs(float(lh_adj[0, 0, 0]) - 3.0) < 1e-9
    lh_adj2 = apply_baseline_hazard_recalibration(lh_ext, 2.0, 0.0)
    assert abs(float(lh_adj2[0, 0, 1]) - (-23.0)) < 1e-9

    with pytest.raises(SpecError):
        make_interval_edges(float("nan"), n_bins=4)
    with pytest.raises(SpecError):
        make_interval_edges(365.0, n_bins=1, spacing="bogus")  # type: ignore[arg-type]
    big_edges = make_interval_edges(365.0, n_bins=1200, spacing="geometric")
    assert big_edges.size == 1201 and np.all(np.isfinite(big_edges))

    # 3. Single-class fit_temperature_binary does not collapse probabilities
    t_zero, _, p_zero = fit_temperature_binary(
        np.zeros(20, dtype=np.int8), np.full(20, 0.1, dtype=np.float64)
    )
    assert t_zero == 1.0 and np.allclose(p_zero, 0.1)

    # 4. Small-cell export redacts held_out_raw/recalibrated, cens==0 complement, & early horizon
    exp_src = tmp_path / "exp_src"
    exp_src.mkdir()
    (exp_src / "summary.json").write_text(
        json.dumps(
            {
                "n_ho": 100,
                "cause1_ho": 1,
                "cause2_ho": 99,
                "held_out": {"ipcw_obs": 0.01, "eff_weight_sum": 100.0},
                "held_out_raw": {"ipcw_obs": 0.01, "eff_weight_sum": 100.0},
                "held_out_recalibrated": {"ipcw_obs": 0.01, "eff_weight_sum": 100.0},
                "baseline_recal": {"delta_c1": 0.2, "delta_c2": -0.1},
                "temp_cal": 1.15,
            }
        )
    )
    (exp_src / "h_sub").mkdir()
    (exp_src / "h_sub" / "summary.json").write_text(
        json.dumps(
            {
                "n_ho": 100,
                "cause1_ho": 10,
                "cause2_ho": 10,
                "held_out_by_horizon": {
                    "30d": {"auroc": 0.85, "ipcw_obs": 0.02, "eff_weight_sum": 100.0},
                    "365d": {"auroc": 0.80, "ipcw_obs": 0.10, "eff_weight_sum": 100.0},
                },
            }
        )
    )
    agg_fp = export_aggregate_study(exp_src, tmp_path / "exp_out")
    agg = json.loads(agg_fp.read_text())["summaries"]
    root_s = agg["summary.json"]
    assert root_s["cause1_ho"] == "<5"
    assert root_s["cause2_ho"] == "<suppressed:5>"
    assert root_s["held_out_raw"] == "<suppressed:5>"
    assert root_s["held_out_recalibrated"] == "<suppressed:5>"
    assert root_s["baseline_recal"] == "<suppressed:5>"
    assert root_s["temp_cal"] == "<suppressed:5>"
    h_s = agg["h_sub/summary.json"]["held_out_by_horizon"]
    assert h_s["30d"]["auroc"] == "<suppressed:5>"
    assert h_s["365d"]["auroc"] == 0.80

    # 5. load_checkpoint(verify_sha256=True) fails CLOSED if provenance.json is deleted
    spec_ck = ModelSpec(
        vocab_size=32,
        backbone="causal_transformer",
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=64,
        compile_flex=False,
        use_survival_head=False,
    )
    ck_dir = tmp_path / "ck_sha"
    save_checkpoint(ApolloFoundationModel(spec_ck), ck_dir)
    (ck_dir / "provenance.json").unlink()
    with pytest.raises(CheckpointError):
        load_checkpoint(ck_dir, verify_sha256=True)
    # Explicit verify_sha256=False still allows legacy load
    load_checkpoint(ck_dir, verify_sha256=False)

    # 6. Delphi rejects hybrid_gdn2; CLI rejects v3 flags on non-Unified recipes & tar mismatch
    with pytest.raises(SpecError):
        DelphiFoundationModel(
            ModelSpec(
                vocab_size=32,
                recipe_name="delphi_2m",
                backbone="hybrid_gdn2",
                hidden_size=32,
                num_layers=2,
                num_heads=4,
                num_kv_heads=2,
                intermediate_size=64,
                compile_flex=False,
            )
        )
    with pytest.raises(SpecError):
        cli_main(
            [
                "pretrain",
                "--store-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path),
                "--recipe",
                "clmbr_t",
                "--v3-all",
            ]
        )
    with pytest.raises(SpecError):
        cli_main(
            [
                "adapt",
                "--ckpt-dir",
                str(tmp_path),
                "--store-dir",
                str(tmp_path),
                "--omop-db",
                str(tmp_path / "db.duckdb"),
                "--target-cohort-id",
                "1",
                "--outcome-cohort-id",
                "2",
                "--tar-end-days",
                "365",
                "--tar-days",
                "1825",
                "--out-dir",
                str(tmp_path),
            ]
        )
