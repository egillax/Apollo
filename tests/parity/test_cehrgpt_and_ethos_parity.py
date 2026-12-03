from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from apollo._kernels.binning import (
    EthosTokenLayout,
    build_ethos_binned_sequence,
    dt_min_to_bucket_indices,
    quantile_to_decile_bin,
)
from apollo._kernels.visits import (
    CehrGptTokenLayout,
    att_token_to_days,
    build_cehrgpt_visit_sequence,
    days_to_att_token,
)
from apollo.core.specs import SEC_PER_DAY
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.modeling.objectives.causal_lm import CausalLMFoundationModel
from apollo.modeling.views.binned import EthosPretrainDataset
from apollo.modeling.views.visit_att import CehrGptPretrainDataset
from apollo.recipes.cehrgpt import CEHRGPT
from apollo.recipes.ethos import ETHOS


def test_cehrgpt_att_token_grammar_and_rollout(tmp_path: Path) -> None:
    """Verify exact CEHR-GPT [ATT] mapping, structured visit grammar, and trajectory rollouts."""
    assert days_to_att_token(0, granularity="compact") == "D0"
    assert days_to_att_token(5, granularity="compact") == "D5"
    assert days_to_att_token(14, granularity="compact") == "W2"
    assert days_to_att_token(90, granularity="compact") == "M3"
    assert days_to_att_token(730, granularity="compact") == "Y2"
    assert days_to_att_token(3000, granularity="compact") == "LT"
    assert days_to_att_token(180, granularity="fine") == "D180"
    assert days_to_att_token(2000, granularity="fine") == "LT"

    assert att_token_to_days("D5") == 5
    assert att_token_to_days("W2") == 14
    assert att_token_to_days("M3") == 90
    assert att_token_to_days("Y2") == 730
    assert att_token_to_days("LT") == 2190
    assert att_token_to_days("i-D4") == 4

    layout = CehrGptTokenLayout(base_vocab_size=32, granularity="compact")
    t0 = 1_600_000_000
    # 2 visits: visit 0 is a 3-day inpatient stay, visit 1 is 14 days later
    codes = np.array([5, 6, 9], dtype=np.int64)
    times = np.array([t0, t0 + 3600, t0 + int(17 * SEC_PER_DAY)], dtype=np.int64)
    vids = np.array([0, 0, 1], dtype=np.int32)
    vtypes = np.array([1, 2], dtype=np.int16)
    vspans = np.array([int(3 * SEC_PER_DAY), 0], dtype=np.int64)

    toks, _, is_pref = build_cehrgpt_visit_sequence(
        codes=codes,
        times_sec=times,
        birth_sec=t0 - int(55 * 365.25 * SEC_PER_DAY),
        sex=1,
        layout=layout,
        visit_ids=vids,
        visit_types=vtypes,
        visit_spans_sec=vspans,
        max_len=64,
    )
    tok_list = toks.tolist()
    assert bool(is_pref[0]) and bool(is_pref[1]) and not bool(is_pref[2])
    assert tok_list.count(layout.vs_id) == 2
    assert tok_list.count(layout.ve_id) == 2
    assert layout.inpatient_span_id(3.0) in tok_list
    # Visit 0 ends at t0 + 3d, Visit 1 starts at t0 + 17d -> inter-visit gap is 14 days (W2)
    assert layout.att_id(14.0) in tok_list

    # Live model + rollout on synthetic OMOP store
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=30, seed=4)
    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]
    spec = CEHRGPT(size="tiny", compile_flex=False).build_model_spec(tr.vocab_size)
    model = CausalLMFoundationModel(spec)
    ds = CehrGptPretrainDataset(tr, max_seq_len=128, base_vocab_size=tr.vocab_size)
    assert len(ds) > 0
    prefix = ds[0]
    c_layout = CehrGptTokenLayout(base_vocab_size=tr.vocab_size, granularity="compact")
    out = model.generate(
        prefix,
        max_new_tokens=8,
        max_horizon_min=365.0 * 1440.0,
        token_to_dt_min=lambda tid: c_layout.token_id_to_days(tid) * 1440.0,
    )
    assert len(out["generated_tokens"]) <= 8
    risk = model.predict_rollout_risk(
        prefix,
        target_codes=[4, 5],
        horizon_min=365.0 * 1440.0,
        n_rollouts=3,
        max_new_tokens=6,
        token_to_dt_min=lambda tid: c_layout.token_id_to_days(tid) * 1440.0,
    )
    assert 0.0 <= risk <= 1.0


def test_ethos_decile_and_log_dt_tokenization_and_rollout(tmp_path: Path) -> None:
    """Verify ETHOS/MEICAR Q1..Q10 decile bins, DT_* decomposition, and Monte Carlo rollouts."""
    assert quantile_to_decile_bin(0.0) == 0
    assert quantile_to_decile_bin(0.55) == 5
    assert quantile_to_decile_bin(1.0) == 9
    assert dt_min_to_bucket_indices(2.0) == []
    assert dt_min_to_bucket_indices(60.0) == [2]  # DT_1h
    assert dt_min_to_bucket_indices(1440.0) == [6]  # DT_1d

    layout = EthosTokenLayout(base_vocab_size=20)
    t0 = 1_700_000_000
    codes = np.array([5, 7], dtype=np.int64)
    times = np.array([t0, t0 + 86400], dtype=np.int64)
    num_q = np.array([0.82, -1.0], dtype=np.float32)
    toks, t_min, is_pref = build_ethos_binned_sequence(
        codes=codes, times_sec=times, num_q=num_q, layout=layout, max_len=32
    )
    # Expected sequence: [BOS, 5, Q9 (decile 8), DT_1d, 7]
    assert toks.tolist() == [1, 5, layout.decile_id(0.82), layout.dt_id(6), 7]
    assert bool(is_pref[0]) and not bool(is_pref[1])
    assert float(t_min[-1]) == 1440.0

    # End-to-end ETHOS pretrain dataset + Monte Carlo rollout
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=30, seed=6)
    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]
    spec = ETHOS(size="tiny", compile_flex=False).build_model_spec(tr.vocab_size)
    model = CausalLMFoundationModel(spec)
    ds = EthosPretrainDataset(tr, max_seq_len=128, base_vocab_size=tr.vocab_size)
    assert len(ds) > 0
    e_layout = EthosTokenLayout(base_vocab_size=tr.vocab_size)
    torch.manual_seed(1)
    risk = model.predict_rollout_risk(
        ds[0],
        target_codes=[4, 5],
        horizon_min=30.0 * 1440.0,
        n_rollouts=4,
        max_new_tokens=6,
        token_to_dt_min=e_layout.token_id_to_dt_min,
    )
    assert 0.0 <= risk <= 1.0
