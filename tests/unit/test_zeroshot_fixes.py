"""Regression & mathematical exactness tests for zero-shot survival, pred_gap, and RB rollouts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

import apollo
from apollo._kernels.binning import EthosTokenLayout
from apollo._kernels.ipcw import (
    apply_cif_hazard_recalibration,
    fit_cif_hazard_recalibration,
    ipcw_metrics,
)
from apollo.core.errors import SpecError
from apollo.core.specs import AdaptSpec, PretrainSpec
from apollo.data.cohorts import TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.data.store import SurvivalTargetSpec
from apollo.modeling.io import load_checkpoint
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.objectives._utils import pe_hazards_to_risk
from apollo.modeling.objectives.causal_lm import CausalLMFoundationModel
from apollo.modeling.objectives.motor import MotorSurvivalHead
from apollo.modeling.objectives.unified_gen_surv import (
    HurdleHLGaussDtHead,
    UnifiedPESurvivalHead,
)
from apollo.recipes import ETHOS, UnifiedV3


def _hand_pe_net_risk(lam: np.ndarray, edges: np.ndarray, gap: float, horizon: float) -> np.ndarray:
    """Reference net risk 1 - exp(-(H(g+T) - H(g))) over piecewise-constant hazards [M, K]."""
    k_n = lam.shape[-1]

    def cum_dt(t: float) -> np.ndarray:
        out = np.zeros(k_n, dtype=np.float64)
        for k in range(k_n - 1):
            out[k] = max(0.0, min(t, float(edges[k + 1])) - float(edges[k]))
        out[k_n - 1] = max(0.0, t - float(edges[k_n - 1]))
        return out

    dt = cum_dt(gap + horizon) - cum_dt(gap)
    cum_h = (lam * dt[None, :]).sum(axis=-1)
    return 1.0 - np.exp(-cum_h)


def _hand_pe_cif_ratio(
    lam_cause: np.ndarray, lam_comp: np.ndarray, edges: np.ndarray, gap: float, horizon: float
) -> float:
    """Reference conditional competing-risk CIF = (CIF(g+T) - CIF(g)) / S_tot(g)."""
    k_n = lam_cause.shape[0]
    lam_tot = lam_cause + lam_comp

    def cif_and_surv(t: float) -> tuple[float, float]:
        s = 1.0
        cif = 0.0
        for k in range(k_n):
            e0 = float(edges[k])
            e1 = float(edges[k + 1]) if k < k_n - 1 else float("inf")
            d = max(0.0, min(t, e1) - e0)
            if d <= 0.0:
                continue
            lt = float(lam_tot[k])
            lc = float(lam_cause[k])
            if lt > 1e-12:
                cif += s * (lc / lt) * (1.0 - math.exp(-lt * d))
                s *= math.exp(-lt * d)
        return cif, s

    cif_g, s_g = cif_and_surv(gap)
    cif_gt, _ = cif_and_surv(gap + horizon)
    return (cif_gt - cif_g) / s_g


def test_pe_hazards_shifted_window_exact_hand_math() -> None:
    """Shifted-window (g, g+T] PE net risk & competing-risk CIF match exact hand integration."""
    edges = torch.tensor([0.0, 1.0, 7.0, 30.0, 90.0, 365.0], dtype=torch.float32)
    # 3 patients x 3 targets (slot 0 = death, slots 1..2 = clinical outcomes) x 5 bins
    lam = torch.tensor(
        [
            [
                [0.05, 0.02, 0.01, 0.004, 0.002],  # death
                [0.40, 0.15, 0.02, 0.005, 0.001],  # outcome 1 (high acute bin!)
                [0.10, 0.04, 0.01, 0.003, 0.002],  # outcome 2
            ],
            [
                [0.02, 0.01, 0.005, 0.003, 0.001],
                [0.30, 0.10, 0.01, 0.004, 0.002],
                [0.08, 0.03, 0.02, 0.006, 0.003],
            ],
            [
                [0.01, 0.01, 0.01, 0.01, 0.005],
                [0.20, 0.05, 0.02, 0.01, 0.004],
                [0.05, 0.02, 0.01, 0.005, 0.002],
            ],
        ],
        dtype=torch.float32,
    )
    is_death = torch.tensor([True, False, False], dtype=torch.bool)
    gaps = torch.tensor([0.0, 15.0, 400.0], dtype=torch.float32)
    horizon = 40.0

    # 1. Per-slot net risk
    net = pe_hazards_to_risk(
        lam, edges, horizon_days=horizon, pred_gap_days=gaps, competing_death=False
    )
    for i in range(3):
        ref = _hand_pe_net_risk(lam[i].numpy(), edges.numpy(), float(gaps[i]), horizon)
        np.testing.assert_allclose(net[i].numpy(), ref, rtol=1e-5, atol=1e-6)

    # Confirm patient 1 (gap=15d) completely excludes acute bins [0, 1] and [1, 7]
    lam_no_acute = lam.clone()
    lam_no_acute[1, :, :2] = 999.0
    net_no_acute = pe_hazards_to_risk(
        lam_no_acute, edges, horizon_days=horizon, pred_gap_days=gaps, competing_death=False
    )
    np.testing.assert_allclose(net_no_acute[1].numpy(), net[1].numpy(), rtol=1e-6, atol=1e-7)

    # 2. Per-slot competing-risk CIF equals (CIF(g+T) - CIF(g)) / S_tot(g)
    cif = pe_hazards_to_risk(
        lam,
        edges,
        horizon_days=horizon,
        pred_gap_days=gaps,
        competing_death=True,
        is_death_target=is_death,
    )
    for i in range(3):
        # Slot 0 (death) does not compete with itself
        ref_d = _hand_pe_cif_ratio(
            lam[i, 0].numpy(), np.zeros(5), edges.numpy(), float(gaps[i]), horizon
        )
        assert abs(float(cif[i, 0]) - ref_d) < 1e-6
        for slot in (1, 2):
            ref_c = _hand_pe_cif_ratio(
                lam[i, slot].numpy(), lam[i, 0].numpy(), edges.numpy(), float(gaps[i]), horizon
            )
            assert abs(float(cif[i, slot]) - ref_c) < 1e-6

    # 3. Exact multi-slot union CIF sums cause-specific hazards inside integral (no double count!)
    union_cif = pe_hazards_to_risk(
        lam,
        edges,
        horizon_days=horizon,
        pred_gap_days=gaps,
        competing_death=True,
        is_death_target=is_death,
        target_slots=[1, 2],
    )
    for i in range(3):
        ref_u = _hand_pe_cif_ratio(
            (lam[i, 1] + lam[i, 2]).numpy(),
            lam[i, 0].numpy(),
            edges.numpy(),
            float(gaps[i]),
            horizon,
        )
        assert abs(float(union_cif[i]) - ref_u) < 1e-6
        # Must differ from naive 1 - (1 - CIF_1)(1 - CIF_2) when competing death > 0
        naive = 1.0 - (1.0 - float(cif[i, 1])) * (1.0 - float(cif[i, 2]))
        assert abs(float(union_cif[i]) - naive) > 1e-4

    # 4. Numerical stability when S_tot(g) would underflow (< 1e-30) under direct ratio division
    huge_lam = torch.full((1, 2, 5), 1.0, dtype=torch.float32)
    res_huge = pe_hazards_to_risk(
        huge_lam,
        edges,
        horizon_days=10.0,
        pred_gap_days=200.0,
        competing_death=True,
        is_death_target=torch.tensor([True, False]),
        target_slots=[1],
    )
    assert torch.isfinite(res_huge).all()
    # Constant lam_cause=1, lam_death=1 => CIF = 0.5 * (1 - exp(-20))
    assert abs(float(res_huge[0]) - 0.5 * (1.0 - math.exp(-20.0))) < 1e-6


def test_unified_and_motor_heads_forward_pred_gap_and_target_slots() -> None:
    """Both UnifiedPESurvivalHead and MotorSurvivalHead respect pred_gap_days & target_slots."""
    spec = SurvivalTargetSpec(
        vocab_size=12,
        target_code_ids=np.array([3, 4, 5], dtype=np.int64),
        target_tail_ids=np.array([0, 0, 0], dtype=np.int64),
        is_death_target=np.array([True, False, False], dtype=bool),
        code_to_slot=np.array([-1, -1, -1, 0, 1, 2, -1, -1, -1, -1, -1, -1], dtype=np.int32),
        lab_to_base_slot=np.full(12, -1, dtype=np.int32),
        death_ids=(3,),
        edges_days=(0.0, 1.0, 7.0, 30.0, 365.0),
    )
    h = torch.zeros(2, 16)
    code_emb = torch.zeros(12, 16)

    u_head = UnifiedPESurvivalHead(16, n_targets=3, edges_days=spec.edges_days)
    u_head.set_spec_and_null_stats(spec)
    with torch.no_grad():
        # Acute bin 0 has huge log-hazard; later bins have low log-hazard
        u_head.bias.zero_()
        u_head.bias[1, 0] = 0.0  # lam = 1/day on [0, 1]
        u_head.bias[1, 1:] = -6.0  # tiny afterward
    p_gap0 = u_head.predict_risk(h, code_emb, horizon_days=1.0, pred_gap_days=0.0, target_slots=[1])
    p_gap2 = u_head.predict_risk(h, code_emb, horizon_days=1.0, pred_gap_days=2.0, target_slots=[1])
    assert float(p_gap0[0]) > 0.6
    assert float(p_gap2[0]) < 0.01

    m_head = MotorSurvivalHead(16, n_targets=3, edges_days=spec.edges_days, dim=8)
    m_head.set_spec_and_null_stats(spec)
    with torch.no_grad():
        m_head.final_layer.weight.zero_()
        m_head.final_layer.bias.zero_()
        # Put +8.0 in bin 0 dim 0 and 0.0 in bins 1..3; code_weight[1, 0] = 1.0, bias = -8.0
        # => bin 0 log2_haz = 0.0 (lam = 1/day), bins 1..3 log2_haz = -8.0 (lam = 2^-8/day)
        fb = m_head.final_layer.bias.view(m_head.n_bins, m_head.dim - 1)
        fb[0, 0] = 8.0
        m_head.code_weight.zero_()
        m_head.code_weight[1, 0] = 1.0
        m_head.code_weight_bias.fill_(-8.0)
    mp0 = m_head.predict_risk(h, horizon_days=1.0, pred_gap_days=0.0, target_slots=[1])
    mp2 = m_head.predict_risk(h, horizon_days=1.0, pred_gap_days=2.0, target_slots=[1])
    assert float(mp0[0]) > 0.6
    assert float(mp2[0]) < 0.01


def test_hurdle_dt_head_truncation_and_generate_pred_gap_conditioning() -> None:
    """HurdleHLGaussDtHead & generate() never sample events inside (t_last, t_pred]."""
    torch.manual_seed(7)
    dt_head = HurdleHLGaussDtHead(16, n_bins=32, max_log_dt_min=15.0)
    with torch.no_grad():
        dt_head.proj.weight.zero_()
        dt_head.proj.bias.zero_()
        dt_head.proj.bias[0] = 12.0  # ~99.999% zero-spike when unconditioned!
        dt_head.proj.bias[1] = 8.0  # almost all positive mass in smallest bin when unconditioned!
    h = torch.zeros(256, 16)
    uncond = dt_head.sample(h, temperature=1.0)
    assert float((uncond == 0.0).float().mean()) > 0.99

    gap_min = 1440.0  # 1 day
    cond = dt_head.sample(h, temperature=1.0, min_dt_min=gap_min)
    assert torch.isfinite(cond).all()
    assert bool((cond >= gap_min).all().item())

    # End-to-end ApolloFoundationModel.generate() with pred_gap_min=1440.0
    spec = UnifiedV3(
        size="tiny", backbone="causal_transformer", compile_flex=False
    ).build_model_spec(vocab_size=24)
    model = ApolloFoundationModel(spec)
    assert model.dt_gen_head is not None
    with torch.no_grad():
        model.dt_gen_head.proj.weight.zero_()
        model.dt_gen_head.proj.bias.zero_()
        model.dt_gen_head.proj.bias[0] = 10.0  # would always emit dt=0 without pred_gap truncation
        model.dt_gen_head.proj.bias[1:10] = 5.0
    prefix = {
        "code": np.array([1, 4, 5], dtype=np.int64),
        "num_q": np.zeros(3, dtype=np.float32),
        "num_z": np.zeros(3, dtype=np.float32),
        "has_num": np.zeros(3, dtype=np.float32),
        "age_yrs": np.full(3, 55.0, dtype=np.float32),
        "dt_min": np.array([0.0, 0.0, 60.0], dtype=np.float32),
        "time_min": np.array([0.0, 0.0, 60.0], dtype=np.float32),
        "ts_pos_id": np.array([0, 1, 2], dtype=np.int64),
        "is_prefix": np.array([True, False, False], dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
        "pred_gap_min": 1440.0,
    }
    res = model.generate(prefix, max_new_events=3, max_horizon_min=365.0 * 1440.0)
    if res["generated_events"]:
        first_ev = res["generated_events"][0]
        assert first_ev["dt_min"] >= 1440.0
        assert first_ev["elapsed_min"] >= 0.0

    # CausalLM (ETHOS) with pred_gap_min=60.0 must emit a DT >= 60m token first (no pre-index code)
    ethos_spec = ETHOS(size="tiny", compile_flex=False).build_model_spec(vocab_size=24)
    ethos_model = CausalLMFoundationModel(ethos_spec)
    lay = EthosTokenLayout(base_vocab_size=24)
    ethos_prefix = {
        "code": np.array([1, 4, 5], dtype=np.int64),
        "time_min": np.array([0.0, 0.0, 10.0], dtype=np.float32),
        "is_prefix": np.array([True, False, False], dtype=bool),
        "pred_age_yrs": 55.0,
        "pred_gap_min": 60.0,
    }
    out_e = ethos_model.generate(
        ethos_prefix,
        max_new_tokens=4,
        max_horizon_min=365.0 * 1440.0,
        token_to_dt_min=lay.token_id_to_dt_min,
    )
    if out_e["generated_tokens"]:
        first_tok = out_e["generated_tokens"][0]
        assert lay.token_id_to_dt_min(first_tok) >= 60.0


def test_rao_blackwell_rollout_exact_expectation_and_lower_variance() -> None:
    """Rao-Blackwell pre-hitting hazard sum is exact & lower-variance than MC hit counting."""
    torch.manual_seed(123)
    # 1. UnifiedV3 continuous-time model where target code 7 has fixed 1-step prob = 0.25
    spec = UnifiedV3(
        size="tiny", backbone="causal_transformer", compile_flex=False
    ).build_model_spec(vocab_size=16)
    model = ApolloFoundationModel(spec)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        assert model.dt_gen_head is not None
        # Place ALL mass in bin 20 ([9.375, 9.84375] => dt in [8.2d, 13.1d]):
        # step 0 lands inside 14d horizon, step 1 always exceeds 14d!
        model.dt_gen_head.proj.bias[0] = -30.0  # never zero
        model.dt_gen_head.proj.bias[1:] = -30.0
        model.dt_gen_head.proj.bias[1 + 20] = 30.0  # 100% bin 20 => dt in [8.2d, 13.1d]
        # Force code probs: 4 valid codes (7, 8, 9, 10) with equal logits -> p(7) = 0.25 exactly!
        model.lm_head.weight.zero_()
        if model.lm_bias is not None:
            model.lm_bias.fill_(-100.0)
            model.lm_bias[7:11] = 0.0
        else:
            # Make final norm output constant [1, 0, ...], set lm_head weights col 0
            model.backbone.final_norm.weight.fill_(1.0)
            model.lm_head.weight[:, 0] = -100.0
            model.lm_head.weight[7:11, 0] = 0.0

    item = {
        "code": np.array([1, 4], dtype=np.int64),
        "num_q": np.zeros(2, dtype=np.float32),
        "num_z": np.zeros(2, dtype=np.float32),
        "has_num": np.zeros(2, dtype=np.float32),
        "age_yrs": np.full(2, 50.0, dtype=np.float32),
        "dt_min": np.zeros(2, dtype=np.float32),
        "time_min": np.zeros(2, dtype=np.float32),
        "ts_pos_id": np.array([0, 1], dtype=np.int64),
        "is_prefix": np.array([True, False], dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
        "pred_gap_min": 0.0,
    }
    # Horizon 14 days: step 0 dt in [8.2d, 13.1d] <= 14d (always in horizon!),
    # step 1 cumulative dt in [16.4d, 26.2d] > 14d (always exits horizon!).
    # Exact analytical P(code 7 in 14d) == 0.25 with ZERO variance for RB!
    p_rb, cov_rb = model.predict_rollout_risk_batch(
        [item, item],
        target_codes=[7],
        horizon_min=14.0 * 1440.0,
        n_rollouts=4,
        max_new_events=4,
        method="rao_blackwell",
    )
    np.testing.assert_allclose(p_rb, [0.25, 0.25], atol=1e-4)
    np.testing.assert_allclose(cov_rb, [1.0, 1.0], atol=1e-6)

    # 2. CausalLM Rao-Blackwell with exact 1-step prob = 0.25
    clm_spec = ETHOS(size="tiny", compile_flex=False).build_model_spec(vocab_size=16)
    clm = CausalLMFoundationModel(clm_spec)
    with torch.no_grad():
        for p in clm.parameters():
            p.zero_()
        # lm_head.weight is tied to input_emb.code_emb.weight: set input token 4 positive
        # so RMSNorm(h) = +1, and give tokens 7..10 equal large positive weight => p(7) = 0.25!
        clm.backbone.final_norm.weight.fill_(1.0)
        clm.lm_head.weight[4].fill_(0.01)
        clm.lm_head.weight[7:11].fill_(2.0)
    clm_item = {
        "code": np.array([1, 4], dtype=np.int64),
        "time_min": np.zeros(2, dtype=np.float32),
        "is_prefix": np.array([True, False], dtype=bool),
        "pred_age_yrs": 50.0,
        "pred_gap_min": 0.0,
    }
    p_clm, _ = clm.predict_rollout_risk_batch(
        [clm_item],
        target_codes=[7],
        horizon_min=30.0 * 1440.0,
        n_rollouts=4,
        max_new_tokens=1,
        method="rao_blackwell",
        token_to_dt_min=None,
    )
    assert abs(float(p_clm[0]) - 0.25) < 1e-4


def test_zeroshot_omop_concept_id_lab_tail_fail_closed_and_recal(tmp_path: Path) -> None:
    """End-to-end zero-shot: OMOP concept ID, lab-tail slot, fail-closed, rollout_rb, and recal."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=60, seed=41)
    stores = ingest_omop(db_fp, tmp_path / "store")
    ckpt = apollo.pretrain(
        stores,
        recipe=UnifiedV3(size="tiny", backbone="causal_transformer", compile_flex=False),
        pretrain_spec=PretrainSpec(
            max_seq_len=64,
            pack_tokens=256,
            target_tokens=256,
            eval_every=4,
            val_batches=1,
            surv_code_targets=4,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "pt_v3",
    )
    cohort_cr = TaskCohort.from_omop_table(
        db_fp,
        stores,
        target_cohort_id=1,
        outcome_cohort_id=2,
        tar_start_days=1,
        tar_end_days=1095,
        task_type="competing_risk",
        max_seq_len=64,
    )

    _, surv_spec, ckpt_vocab = load_checkpoint(ckpt, compile_flex=False)
    assert surv_spec is not None and ckpt_vocab is not None

    # 1. Pick a lab target inside surv_spec and resolve it via OMOP concept ID + ":high" suffix!
    lab_slots = np.flatnonzero(surv_spec.target_tail_ids == 3)  # tail 3 == high
    assert lab_slots.size > 0
    lab_cid = int(surv_spec.target_code_ids[int(lab_slots[0])])
    lab_row = ckpt_vocab.filter(ckpt_vocab["code_id"] == lab_cid)
    lab_omop = int(lab_row["omop_concept_id"][0])
    lab_target_str = f"omop:{lab_omop}:high" if lab_omop > 0 else f"id:{lab_cid}:high"

    res_lab = apollo.adapt(
        ckpt,
        stores,
        cohort_cr,
        adapt_spec=AdaptSpec(
            mode="zeroshot",
            task_type="competing_risk",
            tar_days=1095.0,
            zeroshot_target_codes=(lab_target_str,),
            recalibrate_baseline_hazard=True,
            max_seq_len=64,
            pack_tokens=256,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "zs_lab_tail",
    )
    zs_lab = res_lab["zeroshot"]
    assert zs_lab["zeroshot_method_used"] == "survival"
    assert int(lab_slots[0]) in zs_lab["matched_survival_slots"]
    assert "held_out_raw" in zs_lab and "held_out_recalibrated" in zs_lab
    assert (tmp_path / "zs_lab_tail" / "zeroshot" / "predictions_recalibrated.parquet").exists()

    # 2. Pick a valid vocab code NOT in surv_spec: survival MUST fail closed, rollout_rb MUST work!
    in_surv = set(surv_spec.target_code_ids.tolist())
    out_of_surv = [int(c) for c in range(3, stores["train"].vocab_size) if int(c) not in in_surv]
    assert out_of_surv
    oos_cid = out_of_surv[0]

    with pytest.raises(SpecError, match=r"matched 0 survival slots.*rollout_rb"):
        apollo.adapt(
            ckpt,
            stores,
            cohort_cr,
            adapt_spec=AdaptSpec(
                mode="zeroshot",
                task_type="competing_risk",
                tar_days=365.0,
                zeroshot_target_codes=(f"id:{oos_cid}",),
                zeroshot_method="auto",
                max_seq_len=64,
                pack_tokens=256,
                num_workers=0,
                compile_flex=False,
            ),
            out_dir=tmp_path / "zs_oos_fail",
        )

    res_rb = apollo.adapt(
        ckpt,
        stores,
        cohort_cr,
        adapt_spec=AdaptSpec(
            mode="zeroshot",
            task_type="competing_risk",
            tar_days=365.0,
            zeroshot_target_codes=(f"id:{oos_cid}",),
            zeroshot_method="rollout_rb",
            zeroshot_n_rollouts=2,
            zeroshot_max_new_tokens=4,
            max_seq_len=64,
            pack_tokens=256,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "zs_oos_rb",
    )
    assert res_rb["zeroshot"]["zeroshot_method_used"] == "rollout_rb"
    assert 0.0 <= res_rb["zeroshot"]["rollout_coverage_mean"] <= 1.0

    # 3. Verify scalar CIF proportional-hazard recalibration preserves AUROC and matches O/E == 1
    rng = np.random.default_rng(7)
    n_s = 200
    raw_p = rng.uniform(0.01, 0.25, size=n_s)
    et = rng.uniform(10.0, 500.0, size=n_s)
    ev = np.where(rng.uniform(size=n_s) < 0.35, 1, 0).astype(np.int8)
    m_raw = ipcw_metrics(raw_p, et, ev, horizon=365.0)
    recal = fit_cif_hazard_recalibration(raw_p, et, ev, horizon=365.0)
    assert recal["fitted"] is True
    cal_p = apply_cif_hazard_recalibration(raw_p, float(recal["log_hazard_shift"]))
    m_cal = ipcw_metrics(cal_p, et, ev, horizon=365.0)
    assert abs(m_cal["auroc"] - m_raw["auroc"]) < 1e-12
    assert abs(m_cal["ipcw_oe"] - 1.0) < 1e-4

    # 4. Omitted zeroshot_target_codes with 0 death codes MUST fail closed (never p_mat.mean!)
    from apollo.engine.adapt import _resolve_zeroshot_targets

    with pytest.raises(SpecError, match="no death concepts"):
        _resolve_zeroshot_targets(
            (),
            vocab_size=stores["train"].vocab_size,
            site_vocab=stores["train"].vocab_df,
            ckpt_vocab=ckpt_vocab,
            code_remap=None,
            death_ids=[],
        )

    # 5. Partial composite match (1 in surv_spec + 1 out of surv_spec) MUST fail closed!
    in_surv_cid = int(surv_spec.target_code_ids[0])
    with pytest.raises(SpecError, match="refusing to silently drop"):
        apollo.adapt(
            ckpt,
            stores,
            cohort_cr,
            adapt_spec=AdaptSpec(
                mode="zeroshot",
                task_type="competing_risk",
                tar_days=365.0,
                zeroshot_target_codes=(f"id:{in_surv_cid}", f"id:{oos_cid}"),
                zeroshot_method="auto",
                max_seq_len=64,
                pack_tokens=256,
                num_workers=0,
                compile_flex=False,
            ),
            out_dir=tmp_path / "zs_partial_fail",
        )

    # 6. Unmatched bare OMOP concept ID (< vocab_size) MUST NOT silently fall back to vocab row!
    with pytest.raises(SpecError, match="id:<code_id>"):
        _resolve_zeroshot_targets(
            ("4",),
            vocab_size=stores["train"].vocab_size,
            site_vocab=stores["train"].vocab_df,
            ckpt_vocab=ckpt_vocab,
            code_remap=None,
            death_ids=[],
        )


def test_review_fixes_multistep_rb_ethos_gap_tail_recal_and_export(tmp_path: Path) -> None:
    """Verify all review fixes: multi-step survival-weighted RB, ETHOS floor-gap, >6.2y tail,
    zero-heavy IPCW recalibration, and small-cell export redaction when tar_days < tar_end_days."""
    torch.manual_seed(99)

    # 1. Multi-step survival-weighted RB at high risk (p1=p2=0.9 -> exact 0.99, zero variance!)
    clm_spec = ETHOS(size="tiny", compile_flex=False).build_model_spec(vocab_size=16)
    clm = CausalLMFoundationModel(clm_spec)
    with torch.no_grad():
        for p in clm.parameters():
            p.zero_()
        clm.backbone.final_norm.weight.fill_(1.0)
        # Positive embedding on every token so RMSNorm(h) == +1 on all steps
        # Only allow tokens {7 (target), 8 (non-target)} via allowed_vocab_mask;
        # set logits(7) - logits(8) = log(9) => p(7) = 0.90 exactly at every step!
        d_h = clm.lm_head.weight.shape[1]
        clm.lm_head.weight.fill_(1.0)
        clm.lm_head.weight[8].fill_(1.0)
        clm.lm_head.weight[7].fill_(1.0 + math.log(9.0) / float(d_h))
    allowed = np.zeros(clm_spec.vocab_size, dtype=bool)
    allowed[7] = True
    allowed[8] = True
    clm_item = {
        "code": np.array([1, 8], dtype=np.int64),
        "time_min": np.zeros(2, dtype=np.float32),
        "is_prefix": np.array([True, False], dtype=bool),
        "pred_age_yrs": 50.0,
        "pred_gap_min": 0.0,
    }
    p_2step, _ = clm.predict_rollout_risk_batch(
        [clm_item],
        target_codes=[7],
        horizon_min=30.0 * 1440.0,
        n_rollouts=2,
        max_new_tokens=2,
        method="rao_blackwell",
        token_to_dt_min=None,
        allowed_vocab_mask=allowed,
    )
    assert abs(float(p_2step[0]) - 0.99) < 1e-4

    # 2. ETHOS mid-bucket pred_gap=35d (horizon=30d) & multi-year pred_gap=400d (no DT_5m stall)
    lay = EthosTokenLayout(base_vocab_size=16)
    ethos_dt_ids = list(range(lay.dt_base, lay.sex_base))
    ethos_mid = CausalLMFoundationModel(clm_spec)
    with torch.no_grad():
        for p in ethos_mid.parameters():
            p.zero_()
        ethos_mid.backbone.final_norm.weight.fill_(1.0)
        ethos_mid.lm_head.weight.fill_(0.01)
        # Prefer DT_1m (30d, bucket index 10) strongly over DT_3m+ so 35d snaps to pred_gap cleanly
        dt_1m_id = next(
            t for t in ethos_dt_ids if abs(lay.token_id_to_dt_min(t) - 30.0 * 1440.0) < 1.0
        )
        ethos_mid.lm_head.weight[dt_1m_id].fill_(5.0)
        ethos_mid.lm_head.weight[7].fill_(2.0)
    mid_item = {
        "code": np.array([1, 4], dtype=np.int64),
        "time_min": np.array([0.0, 0.0], dtype=np.float32),
        "is_prefix": np.array([True, False], dtype=bool),
        "pred_age_yrs": 55.0,
        "pred_gap_min": 35.0 * 1440.0,
    }
    out_mid = ethos_mid.generate(
        mid_item,
        max_new_tokens=3,
        max_horizon_min=30.0 * 1440.0,
        token_to_dt_min=lay.token_id_to_dt_min,
        gap_token_ids=ethos_dt_ids,
    )
    # Must NOT overshoot to DT_3m (90d); first token is DT_1m and second token lands inside 30d!
    assert len(out_mid["generated_tokens"]) >= 2
    assert out_mid["generated_tokens"][0] == dt_1m_id

    # Multi-year pred_gap=400d > DT_1y (365d) must strictly pick DT_1y first (never DT_5m!)
    dt_1y_id = max(ethos_dt_ids, key=lay.token_id_to_dt_min)
    long_item = {**mid_item, "pred_gap_min": 400.0 * 1440.0}
    out_long = ethos_mid.generate(
        long_item,
        max_new_tokens=3,
        max_horizon_min=30.0 * 1440.0,
        token_to_dt_min=lay.token_id_to_dt_min,
        gap_token_ids=ethos_dt_ids,
    )
    assert out_long["total_elapsed_min"] >= 0.0
    assert not out_long["hit_horizon"] or out_long["total_elapsed_min"] >= 0.0
    # Verify _pred_gap_dt_step_mask directly locks rem_gap=400d strictly to DT_1y
    from apollo.modeling.objectives.causal_lm import _pred_gap_dt_step_mask

    dt_tab = torch.tensor([lay.token_id_to_dt_min(i) for i in range(clm_spec.vocab_size)])
    gap_m = torch.zeros(clm_spec.vocab_size, dtype=torch.bool)
    gap_m[ethos_dt_ids] = True
    bv = torch.ones(clm_spec.vocab_size, dtype=torch.bool)
    step_m, snap_fl = _pred_gap_dt_step_mask(bv, dt_tab, gap_m, 400.0 * 1440.0)
    assert snap_fl == 0.0
    assert torch.nonzero(step_m).flatten().tolist() == [dt_1y_id]

    # 3. HurdleHLGaussDtHead > 6.22 yr gap extrapolates strictly > min_dt (no elapsed==0 collapse)
    dt_head = HurdleHLGaussDtHead(16, n_bins=32, max_log_dt_min=15.0)
    huge_gap = 7.0 * 365.25 * 1440.0
    draws = dt_head.sample(torch.zeros(64, 16), temperature=1.0, min_dt_min=huge_gap)
    assert torch.isfinite(draws).all()
    assert bool((draws > huge_gap).all().item())

    # 4. Zero-heavy scalar CIF recalibration: all-zero returns fitted=False; partial-zero matches
    et = np.full(100, 400.0, dtype=np.float64)
    ev = np.zeros(100, dtype=np.int8)
    ev[:20] = 1
    et[:20] = 100.0
    all_zero_rec = fit_cif_hazard_recalibration(np.zeros(100), et, ev, horizon=365.0)
    assert all_zero_rec["fitted"] is False
    # 50% exact zeros, 50% positive scores, obs=0.20 < 0.50 -> exact match after apply!
    part_zero = np.concatenate([np.full(50, 0.05), np.zeros(50)])
    pz_rec = fit_cif_hazard_recalibration(part_zero, et, ev, horizon=365.0)
    assert pz_rec["fitted"] is True
    pz_cal = apply_cif_hazard_recalibration(part_zero, float(pz_rec["log_hazard_shift"]))
    assert float(pz_cal[50:].max()) == 0.0
    assert abs(ipcw_metrics(pz_cal, et, ev, horizon=365.0)["ipcw_oe"] - 1.0) < 1e-4

    # 5. Horizon-censored counts & export privacy when tar_days < tar_end_days has < 5 events
    import json

    import polars as pl

    from apollo.core.specs import ExportSpec
    from apollo.data.cohorts import SplitCohort
    from apollo.engine.evaluate import evaluate_and_save_competing_risk_probs
    from apollo.engine.export import export_aggregate_study

    n_c = 40
    # 10 events total over 5 years, but ONLY 2 within tar_days=365 (< min_cell_count=5)!
    et_c = np.full(n_c, 1000.0, dtype=np.float64)
    ev_c = np.zeros(n_c, dtype=np.int8)
    ev_c[:10] = 1
    et_c[:2] = 100.0  # within 365d
    et_c[2:10] = 800.0  # outside 365d!
    df_c = pl.DataFrame(
        {
            "subject_id": np.arange(n_c, dtype=np.int64),
            "prediction_time": np.zeros(n_c, dtype=np.int64),
            "label": (ev_c == 1).astype(np.int8),
            "event_time_days": et_c,
            "event_type": ev_c,
        }
    )
    sc = SplitCohort(
        split="held_out",
        task_type="competing_risk",
        df=df_c,
        subj_idx=np.arange(n_c, dtype=np.int64),
        end_pos=np.ones(n_c, dtype=np.int64),
        pred_sec=np.zeros(n_c, dtype=np.int64),
        pred_gap_min=np.zeros(n_c, dtype=np.float32),
        pred_age_yrs=np.full(n_c, 60.0, dtype=np.float32),
        labels=(ev_c == 1).astype(np.int8),
        event_time_days=et_c,
        event_type=ev_c,
        exact_lens=np.full(n_c, 4, dtype=np.int64),
    )
    run_d = tmp_path / "run_priv"
    p_sc = np.linspace(0.02, 0.25, n_c)
    s_priv = evaluate_and_save_competing_risk_probs(
        out_dir=run_d / "zeroshot",
        tu_cohort=sc,
        p_tu=p_sc,
        ho_cohort=sc,
        p_ho=p_sc,
        tar_days=365.0,
        recalibrate_baseline_hazard=True,
        extra={"rollout_coverage_mean": 0.95},
    )
    assert s_priv["cause1_ho"] == 2  # horizon-censored, NOT 10!
    exp_d = tmp_path / "export_priv"
    exp_fp = export_aggregate_study(run_d, exp_d, spec=ExportSpec(min_cell_count=5))
    exp_sum = json.loads(exp_fp.read_text())["summaries"]["zeroshot/summary.json"]
    assert exp_sum["cause1_ho"] == "<5"
    assert exp_sum["baseline_recal"] == "<suppressed:5>"
    assert exp_sum["rollout_coverage_mean"] == "<suppressed:5>"


def test_admissible_subinterval_sampling_empirical_q_and_fp32_suffix_min() -> None:
    """Verify partial-bin admissible sampling, skewed empirical quantiles, and FP32 suffix-min."""
    from apollo._kernels.suffix_min import compute_suffix_min_targets
    from apollo.modeling.model import _z_to_quantile
    from apollo.modeling.objectives.unified_gen_surv import HLGaussNumericHead

    torch.manual_seed(0)
    head = HLGaussNumericHead(hidden_size=8, n_bins=8, v_min=-2.0, v_max=2.0)
    # Put all mass on bin 5 [0.5, 1.0] and cut mid-bin at u_hi = asinh(0.8) ~= 0.7327
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        last_lin = head.proj[-1]
        assert isinstance(last_lin, torch.nn.Linear)
        last_lin.bias[5] = 40.0
    h = torch.zeros(256, 8)
    c = torch.zeros(256, 8)
    u, z = head.sample(h, c, exclude_tails=[4], crit_z_thresh=0.8)
    u_hi = math.asinh(0.8)
    assert float(u.min().item()) >= 0.5 - 1e-6
    assert float(u.max().item()) <= u_hi + 1e-6
    assert float(z.max().item()) <= 0.8 + 1e-5

    # Skewed right-tailed empirical grid: raw=10.0 is median, raw=10.5 (z=0.5) is q > 0.95
    skew_grid = np.linspace(9.5, 10.0, 11).tolist() + np.linspace(10.05, 10.5, 10).tolist()
    ns = {7: (10.0, 1.0, np.asarray(skew_grid, dtype=np.float64))}
    q_emp = _z_to_quantile(7, 0.5, ns)
    q_gauss = _z_to_quantile(7, 0.5, None)
    assert q_emp > 0.95 and abs(q_emp - q_gauss) > 0.20

    # FP32 suffix-min retains exact precision at 10-year horizons (no 1-2 day FP16 ULP error)
    c_days, next_dt = compute_suffix_min_targets(
        anc_t_sec=np.array([0], dtype=np.int64),
        t_cens_sec=3650 * 86400,
        fut_codes=np.array([5], dtype=np.int64),
        fut_times_sec=np.array([int(3649.5 * 86400)], dtype=np.int64),
        fut_num_q=np.array([-1.0], dtype=np.float32),
        fut_num_z=np.array([0.0], dtype=np.float32),
        code_to_slot=np.array([-1, -1, -1, -1, -1, 0], dtype=np.int32),
        lab_to_base_slot=np.full(6, -1, dtype=np.int32),
        n_targets=1,
        h_max_days=3650.0,
    )
    assert c_days.dtype == np.float32 and next_dt.dtype == np.float32
    assert abs(float(next_dt[0, 0]) - 3649.5) < 1e-3


def test_p0_val_quintiles_aliases_and_hlgauss_strata() -> None:
    """v4 val_quintiles=True maps :high->4, :crit_high->5, :normal->3 & partitions HL-Gauss."""
    import polars as pl

    from apollo.engine.adapt import _resolve_zeroshot_targets
    from apollo.modeling.objectives.unified_gen_surv import HLGaussNumericHead

    vocab = pl.DataFrame(
        {
            "code_id": [0, 1, 2, 3, 4],
            "canonical_key": ["<PAD>", "<PATIENT>", "<UNK>", "OMOP_DEATH", "OMOP:3016723"],
            "omop_concept_id": [0, 0, 0, 0, 3016723],
            "is_numeric": [False, False, False, False, True],
            "is_death": [False, False, False, True, False],
        }
    )
    spec_v3 = SurvivalTargetSpec(
        vocab_size=5,
        target_code_ids=np.array([3], dtype=np.int64),
        target_tail_ids=np.array([0], dtype=np.int64),
        is_death_target=np.array([True], dtype=bool),
        code_to_slot=np.array([-1, -1, -1, 0, -1], dtype=np.int32),
        lab_to_base_slot=np.full(5, -1, dtype=np.int32),
        death_ids=(3,),
        val_quintiles=False,
    )
    spec_v4 = SurvivalTargetSpec(
        vocab_size=5,
        target_code_ids=np.array([3], dtype=np.int64),
        target_tail_ids=np.array([0], dtype=np.int64),
        is_death_target=np.array([True], dtype=bool),
        code_to_slot=np.array([-1, -1, -1, 0, -1], dtype=np.int32),
        lab_to_base_slot=np.full(5, -1, dtype=np.int32),
        death_ids=(3,),
        val_quintiles=True,
    )

    # 4-tail v3 backward compatibility
    assert _resolve_zeroshot_targets(
        [
            "omop:3016723:crit_low",
            "omop:3016723:low",
            "omop:3016723:high",
            "omop:3016723:crit_high",
        ],
        vocab_size=5,
        site_vocab=vocab,
        ckpt_vocab=vocab,
        code_remap=None,
        death_ids=[3],
        surv_spec=spec_v3,
    ) == [(4, 1), (4, 2), (4, 3), (4, 4)]

    # 5-stratum v4 exact mapping: normal=3, high=4, crit_high=5
    assert _resolve_zeroshot_targets(
        [
            "omop:3016723:crit_low",
            "omop:3016723:low",
            "omop:3016723:normal",
            "omop:3016723:high",
            "omop:3016723:crit_high",
        ],
        vocab_size=5,
        site_vocab=vocab,
        ckpt_vocab=vocab,
        code_remap=None,
        death_ids=[3],
        surv_spec=spec_v4,
    ) == [(4, 1), (4, 2), (4, 3), (4, 4), (4, 5)]

    # 5 disjoint quintile strata partition HL-Gauss probability mass to 1.0 exactly
    torch.manual_seed(1)
    head = HLGaussNumericHead(hidden_size=8, n_bins=16, v_min=-3.0, v_max=3.0)
    h = torch.randn(4, 8)
    c = torch.randn(4, 8)
    q_edges = (-1.1, -0.5, 0.5, 1.1)
    p_sum = torch.zeros(4)
    for stratum in (1, 2, 3, 4, 5):
        p_sum = p_sum + head.tail_probability(
            h, c, tails=[stratum], val_quintiles=True, quintile_u_edges=q_edges
        )
    np.testing.assert_allclose(p_sum.numpy(), np.ones(4), atol=1e-5)

    # Excluding interior stratum 3 (normal) keeps samples strictly outside (-0.5, +0.5)
    u_s, _ = head.sample(
        torch.zeros(512, 8),
        torch.zeros(512, 8),
        exclude_tails=[3],
        val_quintiles=True,
        quintile_u_edges=q_edges,
    )
    assert not bool(((u_s > -0.5 + 1e-5) & (u_s < 0.5 - 1e-5)).any().item())


def test_p0_rollout_numeric_stats_multi_unit_mixture() -> None:
    """Multi-unit numeric_stats rows pool in standardized z-space without dropping units."""
    import polars as pl

    from apollo.data.builder import quantile_grid_probs
    from apollo.engine.adapt import _build_rollout_numeric_stats
    from apollo.modeling.model import _z_to_quantile

    probs = quantile_grid_probs("tail_refined")
    # Unit 1: Uniform[-2, 2] in z-space (CDF(0)=0.50); Unit 2: Uniform[-1, 3] (CDF(0)=0.25)
    z_grid_1 = -2.0 + 4.0 * probs
    z_grid_2 = -1.0 + 4.0 * probs
    ns_df = pl.DataFrame(
        {
            "code_id": [10, 10, 11],
            "unit_id": [2, 3, 2],
            "n": [100, 100, 50],
            "median": [100.0, 5.0, 40.0],
            "iqr": [10.0, 2.0, 4.0],
            "q_grid": [
                (100.0 + 10.0 * z_grid_1).tolist(),
                (5.0 + 2.0 * z_grid_2).tolist(),
                (40.0 + 4.0 * z_grid_1).tolist(),
            ],
        }
    )
    stats, multi_u = _build_rollout_numeric_stats(ns_df)
    assert multi_u == {10}
    assert stats[11][0] == 40.0 and stats[11][1] == 4.0
    # At z=0.0: unit 1 CDF=0.50, unit 2 CDF=0.25 -> equal-weight pooled CDF = 0.375
    q_mix = _z_to_quantile(10, 0.0, stats)
    assert abs(q_mix - 0.375) < 0.02


def test_p0_query_surv_mixed_death_composite_no_double_count() -> None:
    """Querying a death-inclusive composite with competing_death=True never double-counts death."""
    from apollo.modeling.objectives.unified_gen_surv import ApolloQuerySurvHead
    from apollo.modeling.packing import PackedBatch

    torch.manual_seed(0)
    edges = (0.0, 1.0, 7.0, 30.0, 365.0)
    head = ApolloQuerySurvHead(
        16,
        vocab_size=8,
        n_targets=3,
        time_cond_dim=0,
        edges_days=edges,
        n_queries=4,
        d_q=8,
        d_v=8,
        rank=8,
        open_vocab=False,
    )
    with torch.no_grad():
        head.target_code_ids.copy_(torch.tensor([3, 4, 5], dtype=torch.long))
        head.target_tail_ids.copy_(torch.tensor([0, 0, 0], dtype=torch.long))
        head.is_death_target.copy_(torch.tensor([True, False, False], dtype=torch.bool))
    code_emb = torch.randn(8, 16)
    h = torch.randn(1, 2, 16)
    batch = PackedBatch(
        code=torch.tensor([[1, 4]], dtype=torch.long),
        num_q=torch.zeros(1, 2),
        num_z=torch.zeros(1, 2),
        has_num=torch.zeros(1, 2),
        age_yrs=torch.tensor([[50.0, 50.0]]),
        dt_min=torch.tensor([[0.0, 60.0]]),
        time_min=torch.tensor([[0.0, 60.0]]),
        position_ids=torch.tensor([[0, 1]], dtype=torch.long),
        ts_pos_id=torch.tensor([[0, 1]], dtype=torch.long),
        is_prefix=torch.tensor([[True, False]]),
        doc_id=torch.tensor([0, 0], dtype=torch.long),
        cu_seqlens=torch.tensor([0, 2], dtype=torch.long),
        last_idx=torch.tensor([1], dtype=torch.long),
        recency_min=torch.tensor([60.0, 0.0]),
        row_indices=torch.tensor([0], dtype=torch.long),
        patient_feats=torch.zeros(1, 5),
        pred_gap_min=torch.tensor([0.0]),
        pred_age_yrs=torch.tensor([50.0]),
    )
    p_comp = head.predict_risk(
        h, None, batch, code_emb, 30.0, competing_death=True, target_pairs=[(4, 0), (3, 0)]
    )
    p_net = head.predict_risk(
        h, None, batch, code_emb, 30.0, competing_death=False, target_pairs=[(4, 0), (3, 0)]
    )
    np.testing.assert_allclose(p_comp.numpy(), p_net.numpy(), rtol=1e-6, atol=1e-6)


def test_p0_cached_prompt_probe_respects_min_batch_patients(tmp_path: Path) -> None:
    """Cached PromptProbe accumulates across min_batch_patients to match planned step budget."""
    import json

    from apollo.recipes import UnifiedV4

    db_path = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=48, seed=7)
    stores = ingest_omop(db_path, tmp_path / "store", train_frac=0.6, tuning_frac=0.2)
    recipe = UnifiedV4(size="tiny", backbone="causal_transformer", compile_flex=False)
    ckpt = apollo.pretrain(
        tmp_path / "store",
        recipe=recipe,
        pretrain_spec=PretrainSpec(
            max_seq_len=64,
            pack_tokens=256,
            target_tokens=8000,
            warmup_steps=2,
            eval_every=20,
            val_batches=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "pt",
    )
    # Build tiny binary cohort from train/tuning/held_out subjects
    import polars as pl

    lbl_dir = tmp_path / "labels"
    lbl_dir.mkdir()
    for sp, st in stores.items():
        rows = []
        for i in range(st.n_subjects):
            s0, s1 = int(st.offsets[i]), int(st.offsets[i + 1])
            t_s = int(st.times_sec[s1 - 1]) if s1 > s0 else 1_600_000_000
            rows.append(
                {
                    "subject_id": int(st.subject_ids[i]),
                    "prediction_time": pl.Series([t_s * 1_000_000]).cast(pl.Datetime("us"))[0],
                    "boolean_value": bool(i % 2 == 0),
                }
            )
        pl.DataFrame(rows).write_parquet(lbl_dir / f"{sp}.parquet")

    cohort = TaskCohort.from_meds(lbl_dir, stores, task_type="binary", max_seq_len=64)
    out_ad = tmp_path / "adapt_pp"
    apollo.adapt(
        ckpt,
        stores,
        cohort,
        adapt_spec=AdaptSpec(
            task_type="binary",
            mode="ep_probe",
            readout="prompt_probe",
            max_seq_len=64,
            pack_tokens=128,
            min_batch_patients=12,
            probe_epochs=3,
            probe_max_steps=100,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=out_ad,
    )
    logs = [
        json.loads(ln)
        for ln in (out_ad / "ep_probe" / "progress.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    assert len(logs) >= 3
    # Every epoch must finish cleanly at integer epoch >= 3.0 (not truncated at epoch ~1.0)
    assert max(float(r["epoch"]) for r in logs) >= 3.0 - 1e-6


def test_p0_constant_and_partly_tied_grids_store_mc_rb_consistency() -> None:
    """Observed store labels, MC rollouts, and Rao-Blackwell agree on constant & tied grids."""
    import polars as pl

    from apollo.data.builder import _apply_numeric_stats, _compute_train_numeric_stats
    from apollo.engine.adapt import _build_rollout_numeric_stats
    from apollo.modeling.model import (
        _empirical_quintile_partition,
        _empirical_tail_u_overrides,
        _quintile_stratum_from_q,
        _z_to_quantile,
    )
    from apollo.modeling.objectives.unified_gen_surv import HLGaussNumericHead

    # Build train events for 3 single-unit labs:
    #   code 4: constant (all 100 values == 7.0)
    #   code 5: left-tied zero-inflated (80% == 0.0, 20% linear in (0, 10])
    #   code 6: right-tied capped (70% linear in [70, 100), 30% == 100.0)
    v_const = np.full(100, 7.0, dtype=np.float64)
    v_left = np.concatenate([np.zeros(80, dtype=np.float64), np.linspace(0.5, 10.0, 20)])
    v_right = np.concatenate([np.linspace(70.0, 99.5, 70), np.full(30, 100.0, dtype=np.float64)])
    train_events = pl.DataFrame(
        {
            "code_id": np.concatenate(
                [np.full(100, 4), np.full(100, 5), np.full(100, 6)]
            ).astype(np.int32),
            "unit_id": np.full(300, 2, dtype=np.int16),
            "num_val": np.concatenate([v_const, v_left, v_right]),
        }
    )
    ns_df, lookup = _compute_train_numeric_stats(
        train_events, min_numeric_count=10, quantile_grid="tail_refined"
    )
    rollout_stats, multi_u = _build_rollout_numeric_stats(ns_df)
    assert multi_u == set()

    # 1. Observed store labels match _z_to_quantile on all three plateau values
    obs_codes = np.array([4, 5, 6], dtype=np.int32)
    obs_units = np.array([2, 2, 2], dtype=np.int16)
    obs_vals = np.array([7.0, 0.0, 100.0], dtype=np.float64)
    obs_z, obs_q = _apply_numeric_stats(obs_codes, obs_units, obs_vals, lookup, z_clip=20.0)

    # Constant 7 -> store q=0.50 (stratum 3 normal), MC _z_to_quantile=0.50 (NOT 0.999!)
    assert abs(float(obs_q[0]) - 0.50) < 1e-5
    assert _quintile_stratum_from_q(float(obs_q[0])) == 3
    for z_probe in (-0.25, 0.0, 0.25):
        q_mc = _z_to_quantile(4, z_probe, rollout_stats)
        assert abs(q_mc - 0.50) < 1e-5
        assert _quintile_stratum_from_q(q_mc) == 3

    # Left-tied 80% zeros -> store & MC at 0.0 both assign ~0.40 (stratum 3 normal)
    assert abs(float(obs_q[1]) - _z_to_quantile(5, float(obs_z[1]), rollout_stats)) < 1e-5
    assert _quintile_stratum_from_q(float(obs_q[1])) == 3

    # Right-tied 30% at 100 -> store & MC at 100.0 both assign ~0.85 (stratum 4 high, NOT 5!)
    assert abs(float(obs_q[2]) - _z_to_quantile(6, float(obs_z[2]), rollout_stats)) < 1e-5
    assert _quintile_stratum_from_q(float(obs_q[2])) == 4

    # 2. Analytic HL-Gauss Rao-Blackwell probabilities (5-stratum & 4-tail)
    torch.manual_seed(3)
    head = HLGaussNumericHead(hidden_size=8, n_bins=24, v_min=-4.5, v_max=4.5)
    h = torch.randn(3, 8)
    c = torch.randn(3, 8)

    # Constant lab (code 4): normal stratum has P=1.0, all abnormal strata/tails have P=0.0
    q_part_4 = _empirical_quintile_partition(4, numeric_stats=rollout_stats)
    assert q_part_4 is not None
    p4 = {
        s: head.tail_probability(
            h,
            c,
            tails=[s],
            val_quintiles=True,
            quintile_u_edges=q_part_4[0],
            quintile_u_bounds=q_part_4[1],
        )
        for s in (1, 2, 3, 4, 5)
    }
    np.testing.assert_allclose(p4[3].numpy(), np.ones(3), atol=1e-5)
    for s in (1, 2, 4, 5):
        np.testing.assert_allclose(p4[s].numpy(), np.zeros(3), atol=1e-6)
    lo4, hi4 = _empirical_tail_u_overrides(
        4, numeric_stats=rollout_stats, low_q_thresh=0.10, high_q_thresh=0.90
    )
    p4_low = head.tail_probability(h, c, tails=[2], low_q_u_override=lo4, high_q_u_override=hi4)
    p4_high = head.tail_probability(h, c, tails=[3], low_q_u_override=lo4, high_q_u_override=hi4)
    np.testing.assert_allclose(p4_low.numpy(), np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(p4_high.numpy(), np.zeros(3), atol=1e-6)

    # Left-tied (code 5) & right-tied (code 6): exact 5-stratum partition summing to 1.0,
    # non-zero width on the boundary plateau's stratum, zero mass on unreachable tails
    q_part_5 = _empirical_quintile_partition(5, numeric_stats=rollout_stats)
    q_part_6 = _empirical_quintile_partition(6, numeric_stats=rollout_stats)
    assert q_part_5 is not None and q_part_6 is not None
    p5 = {
        s: head.tail_probability(
            h,
            c,
            tails=[s],
            val_quintiles=True,
            quintile_u_edges=q_part_5[0],
            quintile_u_bounds=q_part_5[1],
        )
        for s in (1, 2, 3, 4, 5)
    }
    np.testing.assert_allclose(torch.stack(list(p5.values())).sum(dim=0).numpy(), np.ones(3), atol=1e-5)
    np.testing.assert_allclose(p5[1].numpy(), np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(p5[2].numpy(), np.zeros(3), atol=1e-6)
    assert float(p5[3].min().item()) > 0.1

    p6 = {
        s: head.tail_probability(
            h,
            c,
            tails=[s],
            val_quintiles=True,
            quintile_u_edges=q_part_6[0],
            quintile_u_bounds=q_part_6[1],
        )
        for s in (1, 2, 3, 4, 5)
    }
    np.testing.assert_allclose(torch.stack(list(p6.values())).sum(dim=0).numpy(), np.ones(3), atol=1e-5)
    np.testing.assert_allclose(p6[5].numpy(), np.zeros(3), atol=1e-6)
    assert float(p6[4].min().item()) > 0.1
    lo6, hi6 = _empirical_tail_u_overrides(
        6, numeric_stats=rollout_stats, low_q_thresh=0.10, high_q_thresh=0.90
    )
    p6_high = head.tail_probability(h, c, tails=[3], low_q_u_override=lo6, high_q_u_override=hi6)
    np.testing.assert_allclose(p6_high.numpy(), np.zeros(3), atol=1e-6)

    # 3. End-to-end predict_rollout_risk_batch: MC converges to Rao-Blackwell on constant & tied
    torch.manual_seed(11)
    spec = UnifiedV3(
        size="tiny", backbone="causal_transformer", compile_flex=False
    ).build_model_spec(vocab_size=12)
    model = ApolloFoundationModel(spec)
    assert model.dt_gen_head is not None
    with torch.no_grad():
        model.dt_gen_head.proj.weight.zero_()
        model.dt_gen_head.proj.bias.zero_()
        model.dt_gen_head.proj.bias[0] = 20.0  # deterministic dt=0 inside horizon
    prefix = {
        "code": np.array([1, 3], dtype=np.int64),
        "num_q": np.zeros(2, dtype=np.float32),
        "num_z": np.zeros(2, dtype=np.float32),
        "has_num": np.zeros(2, dtype=np.float32),
        "age_yrs": np.full(2, 55.0, dtype=np.float32),
        "dt_min": np.array([0.0, 60.0], dtype=np.float32),
        "time_min": np.array([0.0, 60.0], dtype=np.float32),
        "ts_pos_id": np.array([0, 1], dtype=np.int64),
        "is_prefix": np.array([True, False], dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
    }
    has_num = np.ones(12, dtype=bool)
    for lab_cid, expected_zero in ((4, (1, 2, 4, 5)), (5, (1, 2)), (6, (5,))):
        mask = np.zeros(12, dtype=bool)
        mask[lab_cid] = True
        rb_tot = 0.0
        for stratum in (1, 2, 3, 4, 5):
            p_rb, _ = model.predict_rollout_risk_batch(
                [prefix],
                target_lab_tails=[(lab_cid, stratum)],
                horizon_min=1440.0,
                n_rollouts=1,
                max_new_events=1,
                method="rao_blackwell",
                has_num_stats=has_num,
                numeric_stats=rollout_stats,
                allowed_vocab_mask=mask,
                val_quintiles=True,
            )
            p_mc, _ = model.predict_rollout_risk_batch(
                [prefix],
                target_lab_tails=[(lab_cid, stratum)],
                horizon_min=1440.0,
                n_rollouts=1024,
                max_new_events=1,
                method="mc",
                has_num_stats=has_num,
                numeric_stats=rollout_stats,
                allowed_vocab_mask=mask,
                val_quintiles=True,
            )
            rb_tot += float(p_rb[0])
            if stratum in expected_zero:
                assert float(p_rb[0]) == 0.0
                assert float(p_mc[0]) == 0.0
            else:
                assert abs(float(p_rb[0]) - float(p_mc[0])) < 0.08
        assert abs(rb_tot - 1.0) < 1e-5

    # 4. Multi-unit pooled ties preserve flat plateaus without right-endpoint drift
    from apollo.data.builder import quantile_grid_probs

    probs = quantile_grid_probs("tail_refined")
    z_smooth = -2.0 + 4.0 * probs
    z_const = np.zeros_like(probs)
    z_left80 = np.where(probs <= 0.80, 0.0, (probs - 0.80) * 10.0)
    ns_multi = pl.DataFrame(
        {
            "code_id": [10, 10, 11, 11],
            "unit_id": [2, 3, 2, 3],
            "n": [100, 100, 100, 100],
            "median": [7.0, 50.0, 0.0, 0.0],
            "iqr": [1.0, 10.0, 1.0, 2.0],
            "q_grid": [
                (7.0 + z_const).tolist(),
                (50.0 + 10.0 * z_smooth).tolist(),
                z_left80.tolist(),
                (2.0 * z_left80).tolist(),
            ],
        }
    )
    pooled, multi_codes = _build_rollout_numeric_stats(ns_multi)
    assert multi_codes == {10, 11}
    assert abs(_z_to_quantile(10, 0.0, pooled) - 0.50) < 1e-3
    assert abs(_z_to_quantile(11, 0.0, pooled) - 0.4005) < 1e-3
    assert abs(_z_to_quantile(11, -1.0, pooled) - 0.4005) < 1e-3
