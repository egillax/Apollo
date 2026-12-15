"""FEMR paper-parity & regression tests for CLMBR-T (10-decile, Age-RoPE, dedup, masking)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import apollo
from apollo.core.specs import BOS_ID, PAD_ID, UNK_ID, AdaptSpec, PretrainSpec
from apollo.data.cohorts import TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.modeling.io import load_checkpoint, save_checkpoint
from apollo.modeling.objectives.causal_lm import CausalLMFoundationModel, ClmbrInputEmbedding
from apollo.modeling.packing import PackedBatch, collate_packed
from apollo.modeling.views.next_code import ClmbrDownstreamDataset, ClmbrPretrainDataset
from apollo.recipes import CLMBRT, MOTOR


def _make_batch(
    *,
    codes: list[int],
    num_q: list[float],
    has_num: list[float],
    age_yrs: list[float],
    age_days: list[float],
    patient_feats: list[float],
    ts_pos_id: list[int] | None = None,
) -> PackedBatch:
    ln = len(codes)
    t_arr = np.array([(a - age_days[0]) * 1440.0 for a in age_days], dtype=np.float32)
    dt_arr = np.zeros(ln, dtype=np.float32)
    if ln > 1:
        dt_arr[1:] = np.maximum(0.0, t_arr[1:] - t_arr[:-1])
    item = {
        "code": np.array(codes, dtype=np.int64),
        "num_q": np.array(num_q, dtype=np.float32),
        "num_z": np.zeros(ln, dtype=np.float32),
        "has_num": np.array(has_num, dtype=np.float32),
        "age_yrs": np.array(age_yrs, dtype=np.float32),
        "age_days": np.array(age_days, dtype=np.float32),
        "dt_min": dt_arr,
        "time_min": t_arr,
        "ts_pos_id": np.array(
            ts_pos_id if ts_pos_id is not None else list(range(ln)), dtype=np.int64
        ),
        "is_prefix": np.array([i == 0 for i in range(ln)], dtype=bool),
        "patient_feats": np.array(patient_feats, dtype=np.float32),
    }
    return collate_packed([item], fixed_total_len=max(16, ln))


def test_clmbr_100m_mha_backbone_parity_with_motor() -> None:
    """CLMBRT 100m matches MOTOR/FEMR MHA 12/12 backbone (~84.96M), Age-RoPE, untied head."""
    c_spec = CLMBRT(size="100m", compile_flex=False).build_model_spec(vocab_size=1024)
    m_spec = MOTOR(size="100m", compile_flex=False).build_model_spec(vocab_size=1024)
    assert c_spec.num_heads == 12 and c_spec.num_kv_heads == 12
    assert c_spec.use_age_rope is True
    assert c_spec.untie_lm_head is True
    assert c_spec.num_kv_heads == m_spec.num_kv_heads

    c_tiny = CausalLMFoundationModel(
        CLMBRT(size="tiny", compile_flex=False).build_model_spec(vocab_size=64)
    )
    assert isinstance(c_tiny.input_emb, ClmbrInputEmbedding)
    assert c_tiny.lm_bias is not None
    assert c_tiny.decile_head is not None and c_tiny.decile_code_proj is not None
    assert c_tiny.lm_head.weight is not c_tiny.input_emb.code_emb.weight


def test_clmbr_numeric_decile_demographics_and_age_rope_sensitivity() -> None:
    """CLMBR-T distinguishes lab deciles, sex/age on 0-event prefixes, and calendar time gaps."""
    torch.manual_seed(7)
    spec = CLMBRT(size="tiny", compile_flex=False).build_model_spec(vocab_size=32)
    model = CausalLMFoundationModel(spec).eval()

    # 1. Same lab code with decile 0 (num_q=0.05) vs decile 9 (num_q=0.95) -> distinct states
    b_low = _make_batch(
        codes=[BOS_ID, 5, 6],
        num_q=[0.0, 0.05, 0.0],
        has_num=[0.0, 1.0, 0.0],
        age_yrs=[60.0, 60.0, 60.1],
        age_days=[21915.0, 21915.0, 21950.0],
        patient_feats=[1.0, 0.0, 0.6, 0.0, 0.0],
    )
    b_high = _make_batch(
        codes=[BOS_ID, 5, 6],
        num_q=[0.0, 0.95, 0.0],
        has_num=[0.0, 1.0, 0.0],
        age_yrs=[60.0, 60.0, 60.1],
        age_days=[21915.0, 21915.0, 21950.0],
        patient_feats=[1.0, 0.0, 0.6, 0.0, 0.0],
    )
    with torch.no_grad():
        h_low = model.encode(b_low)[0, b_low.last_idx]
        h_high = model.encode(b_high)[0, b_high.last_idx]
    assert float((h_low - h_high).abs().max().item()) > 1e-2

    # 2. Zero-event patients with different sex/age produce distinct [PATIENT] representations
    b_m = _make_batch(
        codes=[BOS_ID],
        num_q=[0.0],
        has_num=[0.0],
        age_yrs=[30.0],
        age_days=[10957.5],
        patient_feats=[1.0, 0.0, 0.3, 0.0, 0.0],
    )
    b_f = _make_batch(
        codes=[BOS_ID],
        num_q=[0.0],
        has_num=[0.0],
        age_yrs=[80.0],
        age_days=[29220.0],
        patient_feats=[0.0, 1.0, 0.8, 0.0, 0.0],
    )
    with torch.no_grad():
        h_m = model.encode(b_m)[0, b_m.last_idx]
        h_f = model.encode(b_f)[0, b_f.last_idx]
    assert float((h_m - h_f).abs().max().item()) > 1e-2

    # 3. Age-RoPE distinguishes 1-day gap vs 5-year gap (same code sequence)
    b_1d = _make_batch(
        codes=[BOS_ID, 4, 6],
        num_q=[0.0, 0.0, 0.0],
        has_num=[0.0, 0.0, 0.0],
        age_yrs=[60.0, 60.0, 60.003],
        age_days=[21915.0, 21915.0, 21916.0],
        patient_feats=[1.0, 0.0, 0.6, 0.0, 0.0],
    )
    b_5y = _make_batch(
        codes=[BOS_ID, 4, 6],
        num_q=[0.0, 0.0, 0.0],
        has_num=[0.0, 0.0, 0.0],
        age_yrs=[60.0, 60.0, 65.0],
        age_days=[21915.0, 21915.0, 23741.25],
        patient_feats=[1.0, 0.0, 0.6, 0.0, 0.0],
    )
    with torch.no_grad():
        h_1d = model.encode(b_1d)[0, b_1d.last_idx]
        h_5y = model.encode(b_5y)[0, b_5y.last_idx]
    assert float((h_1d - h_5y).abs().max().item()) > 1e-2


def test_clmbr_special_token_masking_decile_loss_and_ddp_zero_touch() -> None:
    """UNK/BOS/PAD masked out of targets & softmax; decile loss active; 0-num batch DDP-safe."""
    torch.manual_seed(13)
    spec = CLMBRT(size="tiny", compile_flex=False).build_model_spec(vocab_size=24)
    model = CausalLMFoundationModel(spec)

    # Batch containing UNK_ID=2 (must be excluded from n_tok) and numeric lab (code 5)
    b_mix = _make_batch(
        codes=[BOS_ID, UNK_ID, 5, 6, UNK_ID],
        num_q=[0.0, 0.0, 0.85, 0.0, 0.0],
        has_num=[0.0, 0.0, 1.0, 0.0, 0.0],
        age_yrs=[55.0] * 5,
        age_days=[20000.0 + i for i in range(5)],
        patient_feats=[1.0, 0.0, 0.55, 0.0, 0.0],
    )
    loss, m = model(b_mix, return_metrics=True)
    # Only codes 5 and 6 are valid targets (UNK_ID=2 at pos 1 & 4 excluded)
    assert m["n_tok"] == 2.0
    assert m["loss_val"] > 0.0
    assert m["loss_total"] > m["loss_code"]
    loss.backward()
    # PAD_ID row in code_emb and lm_head/lm_bias[0:3] must receive exact zero gradient
    assert model.input_emb.code_emb.weight.grad is not None
    assert float(model.input_emb.code_emb.weight.grad[PAD_ID].abs().max().item()) == 0.0
    assert model.lm_head.weight.grad is not None
    assert float(model.lm_head.weight.grad[:3].abs().max().item()) == 0.0
    assert model.lm_bias is not None and model.lm_bias.grad is not None
    assert float(model.lm_bias.grad[:3].abs().max().item()) == 0.0

    # Zero-numeric batch must still produce finite gradients on EVERY parameter (DDP safety)
    model.zero_grad(set_to_none=True)
    b_no_num = _make_batch(
        codes=[BOS_ID, 4, 6],
        num_q=[0.0, 0.0, 0.0],
        has_num=[0.0, 0.0, 0.0],
        age_yrs=[55.0] * 3,
        age_days=[20000.0, 20001.0, 20002.0],
        patient_feats=[0.0, 1.0, 0.55, 0.0, 0.0],
    )
    loss2, m2 = model(b_no_num, return_metrics=True)
    assert m2["n_tok"] == 2.0 and m2["loss_val"] == 0.0
    loss2.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad on {name} for zero-numeric batch"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    # return_metrics=False path returns minimal dict with exact n_tok
    _, m_fast = model(b_no_num, return_metrics=False)
    assert m_fast == {"n_tok": 2.0}


def test_clmbr_same_day_dedup_checkpoint_roundtrip_and_adapt(tmp_path: Path) -> None:
    """End-to-end CLMBR-T dedup, pretrain, save/load roundtrip, and canonical_linear adapt."""
    import polars as pl

    db_path = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=40, seed=5)
    stores = ingest_omop(db_path, tmp_path / "store", train_frac=0.6, tuning_frac=0.2)

    # Verify ClmbrPretrainDataset emits age_days and enables same-day dedup by default
    ds_tr = ClmbrPretrainDataset(stores["train"], max_seq_len=64, seed=1)
    sample = ds_tr[0]
    assert "age_days" in sample and sample["age_days"].shape == sample["code"].shape
    assert ds_tr._inner.dedup_same_day is True

    # Pretrain tiny CLMBR-T, roundtrip checkpoint, and run canonical_linear probe
    recipe = CLMBRT(size="tiny", compile_flex=False)
    ckpt = apollo.pretrain(
        tmp_path / "store",
        recipe=recipe,
        pretrain_spec=PretrainSpec(
            max_seq_len=64,
            pack_tokens=256,
            target_tokens=4000,
            warmup_steps=2,
            eval_every=20,
            val_batches=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "pt_clmbr",
    )
    loaded, _, _ = load_checkpoint(ckpt)
    assert isinstance(loaded, CausalLMFoundationModel)
    assert isinstance(loaded.input_emb, ClmbrInputEmbedding)
    assert loaded.lm_bias is not None and loaded.decile_head is not None

    # Also verify save/load roundtrip preserves exact representations
    save_checkpoint(loaded, tmp_path / "rt")
    loaded2, _, _ = load_checkpoint(tmp_path / "rt")
    loaded.eval()
    loaded2.eval()
    b_chk = collate_packed([sample], fixed_total_len=64)
    with torch.no_grad():
        torch.testing.assert_close(loaded.encode(b_chk), loaded2.encode(b_chk))

    # Build tiny binary labels and verify ClmbrDownstreamDataset + canonical_linear probe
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
    ds_ds = ClmbrDownstreamDataset(stores["held_out"], cohort["held_out"], max_seq_len=64)
    assert ds_ds.dedup_same_day is True
    assert "age_days" in ds_ds[0]

    res = apollo.adapt(
        ckpt,
        stores,
        cohort,
        adapt_spec=AdaptSpec(
            task_type="binary",
            mode="linear_probe",
            readout="canonical_linear",
            max_seq_len=64,
            pack_tokens=128,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "adapt_clmbr",
    )
    assert "linear_probe" in res
    assert 0.0 <= float(res["linear_probe"]["held_out"]["auroc"]) <= 1.0
