from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from apollo.core.specs import BOS_ID, PAD_ID, SEC_PER_DAY
from apollo.modeling.objectives.delphi import (
    DelphiAgeEncoding,
    DelphiFoundationModel,
    delphi_competing_risk_loss,
)
from apollo.modeling.objectives.every_query import EveryQueryFoundationModel
from apollo.modeling.packing import collate_packed
from apollo.modeling.views.delphi import build_delphi_sequence
from apollo.recipes.delphi import Delphi2M
from apollo.recipes.every_query import EveryQuery


def test_every_query_censored_masking_strict_causality_and_zeroshot() -> None:
    """Verify exact arXiv:2603.07900 masked BCE, strict query causality, and 1-pass inference."""
    torch.manual_seed(3)
    spec = EveryQuery(size="tiny", compile_flex=False).build_model_spec(vocab_size=32)
    model = EveryQueryFoundationModel(spec)

    item_a = {
        "code": np.array([BOS_ID, 4, 7, 11, 15, 19, 22], dtype=np.int64),
        "num_q": np.zeros(7, dtype=np.float32),
        "num_z": np.zeros(7, dtype=np.float32),
        "has_num": np.zeros(7, dtype=np.float32),
        "age_yrs": np.linspace(50.0, 51.0, 7, dtype=np.float32),
        "dt_min": np.full(7, 1440.0, dtype=np.float32),
        "time_min": np.arange(7, dtype=np.float32) * 1440.0,
        "ts_pos_id": np.arange(7, dtype=np.int64),
        "is_prefix": np.array([True] + [False] * 6, dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
        "eq_anc_pos": np.array([3, 3], dtype=np.int64),
        "eq_target_code": np.array([15, 22], dtype=np.int64),
        "eq_horizon_days": np.array([30.0, 365.0], dtype=np.float32),
        "eq_y_occurs": np.array([1.0, 0.0], dtype=np.float32),
        "eq_y_cens": np.array([0.0, 1.0], dtype=np.float32),  # Query 1 is right-censored!
    }
    item_b = {**item_a, "eq_y_occurs": np.array([1.0, 1.0], dtype=np.float32)}  # Flip censored y!

    b_a = collate_packed([item_a], fixed_total_len=32)
    b_b = collate_packed([item_b], fixed_total_len=32)

    # 1. Flipping y_occurs on a censored sample (y_cens == 1) changes occurrence loss by EXACTLY 0.0
    model.eval()
    with torch.no_grad():
        h_a = model.encode(b_a)
        _, occ_a, cens_a = model.query_head.forward_loss(
            h_a, b_a, model.input_emb.code_emb.weight, cens_weight=0.25
        )
        _, occ_b, cens_b = model.query_head.forward_loss(
            h_a, b_b, model.input_emb.code_emb.weight, cens_weight=0.25
        )
    assert occ_a == occ_b
    assert cens_a == cens_b

    # 2. Strict causality: mutating future tokens j > anc_pos (indices 4, 5, 6) changes query 0 by 0
    item_fut = {**item_a, "code": np.array([BOS_ID, 4, 7, 11, 29, 28, 27], dtype=np.int64)}
    b_fut = collate_packed([item_fut], fixed_total_len=32)
    with torch.no_grad():
        lo_a, lc_a = model.query_head.forward_queries(
            model.encode(b_a),
            b_a,
            model.input_emb.code_emb.weight,
            anc_idx=b_a.eq_anc_idx,
            q_doc_id=b_a.eq_doc_id,
            target_code=b_a.eq_target_code,
            horizon_days=b_a.eq_horizon_days,
        )
        lo_f, lc_f = model.query_head.forward_queries(
            model.encode(b_fut),
            b_fut,
            model.input_emb.code_emb.weight,
            anc_idx=b_fut.eq_anc_idx,
            q_doc_id=b_fut.eq_doc_id,
            target_code=b_fut.eq_target_code,
            horizon_days=b_fut.eq_horizon_days,
        )
    torch.testing.assert_close(lo_a, lo_f, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lc_a, lc_f, atol=1e-5, rtol=1e-5)

    # 3. 1-pass zero-shot clinical querying across multiple target codes
    p_occ, p_cens = model.predict_query_risk(b_a, target_codes=[15, 22, 25], horizon_days=180.0)
    assert p_occ.shape == (1, 3)
    assert p_cens.shape == (1, 3)
    assert bool(((p_occ >= 0.0) & (p_occ <= 1.0)).all().item())
    assert bool(((p_cens >= 0.0) & (p_cens <= 1.0)).all().item())


def test_delphi_2m_exact_upstream_parity_no_event_padding_and_rollout() -> None:
    """Line-for-line numerical parity against upstream Delphi/model.py (Nature 2025)."""
    torch.manual_seed(11)

    # 1. Exact AgeEncoding parity (Delphi/model.py lines 119-139)
    enc = DelphiAgeEncoding(hidden_size=32)
    age_days = torch.tensor([[365.25 * 40.0, 365.25 * 55.5, 365.25 * 70.0]], dtype=torch.float32)
    out_apollo = enc(age_days)
    div_term = torch.exp(torch.arange(0, 32, 2, dtype=torch.float32) * (-math.log(10000.0) / 32.0))
    ref_y = torch.zeros(1, 3, 32, dtype=torch.float32)
    ref_y[..., 0::2] = torch.sin(age_days.unsqueeze(-1) / 365.25 * div_term)
    ref_y[..., 1::2] = torch.cos(age_days.unsqueeze(-1) / 365.25 * div_term)
    out_ref = enc.linear(ref_y)
    torch.testing.assert_close(out_apollo, out_ref, atol=1e-6, rtol=1e-6)

    # 2. Exact competing-risk loss parity (Delphi/model.py lines 258-274)
    logits = torch.randn(6, 16) * 0.5 - 3.0
    targets = torch.tensor([3, 5, 7, 9, 11, 13], dtype=torch.long)
    dt_days = torch.tensor([0.5, 10.0, 120.0, 365.0, 5.0, 900.0], dtype=torch.float32)
    t_min = 1.0

    tot_a, ce_a, dt_a = delphi_competing_risk_loss(logits, targets, dt_days, t_min=t_min)
    masked = logits.clone()
    masked[:, PAD_ID] = -1e9
    masked[:, BOS_ID] = -1e9
    ref_ce = F.cross_entropy(masked, targets)
    lse_ref = torch.logsumexp(masked, dim=-1)
    lse_ref = -torch.log(torch.exp(-lse_ref) + t_min)
    ldt_ref = -torch.log(torch.clamp(dt_days, min=1.0) + t_min)
    ref_dt = -(lse_ref - torch.exp(lse_ref - ldt_ref)).mean()

    torch.testing.assert_close(ce_a, ref_ce, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dt_a, ref_dt, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(tot_a, ref_ce + ref_dt, atol=1e-5, rtol=1e-5)

    # 3. Delphi "no-event" gap padding on multi-year quiet stretches
    t0 = 1_500_000_000
    toks, ages, _ = build_delphi_sequence(
        codes=np.array([4, 8], dtype=np.int64),
        times_sec=np.array([t0, t0 + int(12 * 365.25 * SEC_PER_DAY)], dtype=np.int64),
        birth_sec=t0 - int(40 * 365.25 * SEC_PER_DAY),
        no_event_token_id=16,
        no_event_gap_days=5.0 * 365.25,
        max_len=32,
    )
    assert toks.tolist().count(16) == 2  # Inserted at +5y and +10y
    assert bool(np.all(np.diff(ages) >= 0.0))

    # 4. 1-pass competing-risk CIF monotonicity & Gillespie exponential rollout
    spec = Delphi2M(size="tiny", compile_flex=False).build_model_spec(vocab_size=16)
    model = DelphiFoundationModel(spec)
    model.eval()
    item = {
        "code": toks,
        "num_q": np.zeros(toks.size, dtype=np.float32),
        "num_z": np.zeros(toks.size, dtype=np.float32),
        "has_num": np.zeros(toks.size, dtype=np.float32),
        "age_yrs": (ages / 365.25).astype(np.float32),
        "age_days": ages,
        "dt_min": np.zeros(toks.size, dtype=np.float32),
        "time_min": np.maximum(0.0, (ages - ages[0]) * 1440.0).astype(np.float32),
        "ts_pos_id": np.arange(toks.size, dtype=np.int64),
        "is_prefix": np.array([True] + [False] * (toks.size - 1), dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
    }
    batch = collate_packed([item], fixed_total_len=32)
    cif30 = model.predict_zeroshot_risk(batch, horizon_days=30.0, competing=True)
    cif365 = model.predict_zeroshot_risk(batch, horizon_days=365.0, competing=True)
    assert cif30.shape == (1, 17)
    assert float(cif365.sum().item()) <= 1.0 + 1e-5
    assert bool((cif365 >= cif30 - 1e-6).all().item())

    roll = model.generate(item, max_new_events=5, max_age_days=100.0 * 365.25, death_ids=[15])
    ev_ages = [e["age_days"] for e in roll["generated_events"]]
    assert ev_ages == sorted(ev_ages)
