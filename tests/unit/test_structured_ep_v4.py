"""Verification tests for Apollo v4 StructuredNullKeyEP readout & Smooth FT (post-warmup EMA)."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

import apollo
from apollo.cli import _resolve_readout_dims
from apollo.core.errors import SpecError
from apollo.core.specs import BOS_ID, AdaptSpec, ModelSpec, PretrainSpec
from apollo.data.builder import TimelineStoreBuilder
from apollo.engine.adapt import build_llrd_optimizer
from apollo.modeling.adapters import DownstreamClassifier, StructuredNullKeyEP
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.packing import collate_packed
from apollo.recipes import get_recipe


def _build_synthetic_meds(tmp_path: Path) -> tuple[Path, Path, Path]:
    meds_dir = tmp_path / "meds"
    bin_dir = tmp_path / "labels_binary"
    cr_dir = tmp_path / "labels_cr"
    bin_dir.mkdir(parents=True)
    cr_dir.mkdir(parents=True)

    rng = np.random.default_rng(104)
    base = datetime(2021, 1, 1, tzinfo=UTC)
    codes_pool = ["DIAG//HTN", "DIAG//CKD", "DRUG//ACEI", "LAB//CREATININE", "LAB//BICARB"]

    for split, s0, n_subj in (("train", 0, 28), ("tuning", 100, 14), ("held_out", 200, 14)):
        ev_rows: list[dict[str, object]] = []
        bin_rows: list[dict[str, object]] = []
        cr_rows: list[dict[str, object]] = []
        for i in range(n_subj):
            sid = s0 + i
            high_risk = i % 2 == 0
            ev_rows.append(
                {
                    "subject_id": sid,
                    "time": datetime(1962, 5, 1, tzinfo=UTC),
                    "code": "MEDS_BIRTH",
                    "numeric_value": None,
                }
            )
            ev_rows.append(
                {
                    "subject_id": sid,
                    "time": None,
                    "code": "GENDER//M" if high_risk else "GENDER//F",
                    "numeric_value": None,
                }
            )
            for k in range(12):
                c = codes_pool[k % len(codes_pool)]
                val = (
                    float(rng.normal((0.5 + 0.3 * k) if high_risk else -0.5, 0.3))
                    if c.startswith("LAB//")
                    else None
                )
                ev_rows.append(
                    {
                        "subject_id": sid,
                        "time": base + timedelta(days=k * 3),
                        "code": c,
                        "numeric_value": val,
                    }
                )
            pred_t = base + timedelta(days=40)
            bin_rows.append(
                {
                    "subject_id": sid,
                    "prediction_time": pred_t,
                    "boolean_value": bool(high_risk),
                }
            )
            cr_rows.append(
                {
                    "subject_id": sid,
                    "prediction_time": pred_t,
                    "event_time_days": float(120 + 60 * i),
                    "event_type": int(i % 3),
                }
            )
        sp_dir = meds_dir / "data" / split
        sp_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(ev_rows).write_parquet(sp_dir / "part0.parquet")
        (bin_dir / split).mkdir(parents=True, exist_ok=True)
        pl.DataFrame(bin_rows).write_parquet(bin_dir / split / "part0.parquet")
        (cr_dir / split).mkdir(parents=True, exist_ok=True)
        pl.DataFrame(cr_rows).write_parquet(cr_dir / split / "part0.parquet")
    return meds_dir, bin_dir, cr_dir


def test_structured_null_key_ep_invariants_and_bf16(tmp_path: Path) -> None:
    """StructuredNullKeyEP: zero cross-doc leakage, [PATIENT] retention, BF16->FP32 safe."""
    torch.manual_seed(0)
    meds_dir, _, _ = _build_synthetic_meds(tmp_path)
    stores = apollo.ingest_meds(
        meds_dir,
        tmp_path / "store",
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=2),
    )
    st = stores["train"]
    it1 = st.slice_continuous_v2(0, 0, 12, max_len=32)
    it2 = st.slice_continuous_v2(1, 0, 12, max_len=32)
    it0 = {
        "code": np.array([BOS_ID], dtype=np.int64),
        "num_q": np.zeros(1, dtype=np.float32),
        "num_z": np.zeros(1, dtype=np.float32),
        "has_num": np.zeros(1, dtype=np.float32),
        "delta_z": np.zeros(1, dtype=np.float32),
        "has_prev": np.zeros(1, dtype=np.float32),
        "age_yrs": np.array([62.0], dtype=np.float32),
        "dt_min": np.zeros(1, dtype=np.float32),
        "time_min": np.zeros(1, dtype=np.float32),
        "ts_pos_id": np.zeros(1, dtype=np.int64),
        "is_prefix": np.array([True], dtype=bool),
        "patient_feats": np.array([1.0, 0.0, 0.62, 0.0, 0.0], dtype=np.float32),
        "pred_gap_min": 0.0,
        "pred_age_yrs": 62.0,
    }

    b1 = collate_packed([it1], fixed_total_len=64, strict_no_drop=True)
    b2 = collate_packed([it2], fixed_total_len=64, strict_no_drop=True)
    bp = collate_packed([it1, it0, it2], fixed_total_len=64, strict_no_drop=True)

    ep = StructuredNullKeyEP(hidden_size=32, n_queries=16, d_q=16, d_v=8)
    assert ep.n_queries == 16 and ep.d_q == 16 and ep.d_v == 8
    assert ep.ctx_dim == 16 * 8

    h1, x1 = torch.randn(1, 64, 32), torch.randn(1, 64, 32)
    h2, x2 = torch.randn(1, 64, 32), torch.randn(1, 64, 32)
    hp, xp = torch.zeros(1, 64, 32), torch.zeros(1, 64, 32)
    n1, n2 = it1["code"].size, it2["code"].size
    hp[:, :n1], xp[:, :n1] = h1[:, :n1], x1[:, :n1]
    hp[:, n1 : n1 + 1], xp[:, n1 : n1 + 1] = torch.randn(1, 1, 32), torch.randn(1, 1, 32)
    hp[:, n1 + 1 : n1 + 1 + n2], xp[:, n1 + 1 : n1 + 1 + n2] = h2[:, :n2], x2[:, :n2]

    with torch.no_grad():
        c1, s1, ln1 = ep(h1, b1, x0=x1)
        c2, s2, ln2 = ep(h2, b2, x0=x2)
        cp, sp, lnp = ep(hp, bp, x0=xp)
        assert torch.allclose(cp[0], c1[0], atol=1e-5)
        assert torch.allclose(sp[0], s1[0], atol=1e-5)
        assert torch.allclose(lnp[0], ln1[0], atol=1e-5)
        assert torch.allclose(cp[2], c2[0], atol=1e-5)
        assert torch.allclose(sp[2], s2[0], atol=1e-5)
        assert torch.allclose(lnp[2], ln2[0], atol=1e-5)
        # Prefix-only patient retains [PATIENT] demographics (0 < sink_mass < 1)
        assert bool((sp[1] > 0.0).all().item()) and bool((sp[1] < 0.999).all().item())
        assert torch.isfinite(lnp[1]).all()

        # pred_gap_min shifts null-sink tau cleanly
        b1_gap = collate_packed([{**it1, "pred_gap_min": 60.0 * 24.0 * 30.0}], fixed_total_len=64)
        _, s1_gap, _ = ep(h1, b1_gap, x0=x1)
        assert not torch.allclose(s1, s1_gap, atol=1e-5)

        # Pure-PAD (0 valid tokens) falls back to ctx==0, sink_mass==1, log_norm==0
        b_pad = collate_packed([it0], fixed_total_len=64, strict_no_drop=True)
        b_pad.code.fill_(0)
        cpad, spad, lnpad = ep(torch.randn(1, 64, 32), b_pad, x0=torch.randn(1, 64, 32))
        assert torch.allclose(cpad, torch.zeros_like(cpad), atol=1e-6)
        assert torch.allclose(spad, torch.ones_like(spad), atol=1e-6)
        assert torch.allclose(lnpad, torch.zeros_like(lnpad), atol=1e-6)

    # BF16 inputs into FP32 StructuredNullKeyEP must stay finite in forward + backward
    hp_bf16 = hp.to(torch.bfloat16).requires_grad_(True)
    xp_bf16 = xp.to(torch.bfloat16).requires_grad_(True)
    cp_b, sp_b, lnp_b = ep(hp_bf16, bp, x0=xp_bf16)
    assert cp_b.dtype == torch.float32 and sp_b.dtype == torch.float32
    assert torch.isfinite(cp_b).all() and torch.isfinite(sp_b).all() and torch.isfinite(lnp_b).all()
    (cp_b.sum() + sp_b.sum() + lnp_b.sum()).backward()
    assert hp_bf16.grad is not None and torch.isfinite(hp_bf16.grad).all()
    assert xp_bf16.grad is not None and torch.isfinite(xp_bf16.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in ep.parameters() if p.grad is not None)


def test_structured_ep_llrd_param_groups_and_spec_validation() -> None:
    """LLRD routes s4_* modules cleanly, AdaptSpec validates v4 fields, CLI defaults match."""
    spec = ModelSpec(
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
    model = ApolloFoundationModel(spec)
    clf = DownstreamClassifier(model, readout="structured_ep", n_queries=16, attn_dq=16, attn_dv=8)
    opt = build_llrd_optimizer(
        clf,
        lr_backbone=2.5e-5,
        lr_head=2e-4,
        lr_attn=1.2e-4,
        lr_plr=6e-5,
        llrd=0.90,
        weight_decay=0.05,
        backbone_weight_decay=0.0,
    )
    p2g = {id(p): pg for pg in opt.param_groups for p in pg["params"]}
    assert clf.s4_pool is not None and clf.s4_head is not None and clf.s4_hlast_proj is not None
    assert (
        clf.s4_ctx_norm is not None and clf.s4_hlast_norm is not None and clf.s4_q_norm is not None
    )
    assert abs(float(p2g[id(clf.s4_pool.k_h_proj.weight)]["lr"]) - 1.2e-4) < 1e-10
    assert abs(float(p2g[id(clf.s4_pool.v_x0_proj.weight)]["lr"]) - 1.2e-4) < 1e-10
    assert abs(float(p2g[id(clf.s4_head.w_lin.weight)]["lr"]) - 2e-4) < 1e-10
    assert abs(float(p2g[id(clf.s4_hlast_proj.weight)]["lr"]) - 2e-4) < 1e-10
    assert float(p2g[id(clf.s4_pool.queries)]["weight_decay"]) == 0.0
    assert float(p2g[id(clf.s4_ctx_norm.weight)]["weight_decay"]) == 0.0
    assert abs(float(p2g[id(clf.model.input_emb.plr.freq_q)]["lr"]) - 6e-5) < 1e-10

    # AdaptSpec validation
    ok = AdaptSpec(readout="structured_ep", probe_patience=2, post_warmup_ema=True)
    assert ok.readout == "structured_ep" and ok.probe_patience == 2 and ok.post_warmup_ema is True
    with pytest.raises(SpecError):
        AdaptSpec(probe_patience=-1)
    with pytest.raises(SpecError):
        AdaptSpec(readout="unknown_ep")  # type: ignore[arg-type]

    # CLI _resolve_readout_dims defaults
    ns_s4 = argparse.Namespace(readout="structured_ep", n_queries=None, attn_dq=None, attn_dv=None)
    assert _resolve_readout_dims(ns_s4) == (16, 64, 32)
    ns_v3 = argparse.Namespace(readout="numeric_ep_v3", n_queries=None, attn_dq=None, attn_dv=None)
    assert _resolve_readout_dims(ns_v3) == (16, 64, 16)
    ns_ep = argparse.Namespace(readout="ep", n_queries=None, attn_dq=None, attn_dv=None)
    assert _resolve_readout_dims(ns_ep) == (8, 64, 64)


def test_adapt_structured_ep_smooth_ft_binary_and_competing_risk(tmp_path: Path) -> None:
    """End-to-end pretrain + structured_ep Smooth FT (binary + cache hit + competing-risk)."""
    meds_dir, bin_dir, cr_dir = _build_synthetic_meds(tmp_path)
    store_dir = tmp_path / "store"
    stores = apollo.ingest_meds(
        meds_dir,
        store_dir,
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=2),
    )
    recipe = get_recipe(
        "unified_v2",
        size="tiny",
        backbone="causal_transformer",
        compile_flex=False,
    )
    ckpt_dir = apollo.pretrain(
        store_dir,
        recipe=recipe,
        pretrain_spec=PretrainSpec(
            max_seq_len=32,
            pack_tokens=256,
            target_tokens=600,
            eval_every=2,
            val_batches=2,
            log_every=2,
            surv_code_targets=4,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "pt",
    )

    bin_cohort = apollo.TaskCohort.from_meds(
        bin_dir, stores, task_type="binary", max_seq_len=32, name="met_acid"
    )
    ad_bin = AdaptSpec(
        task_type="binary",
        mode="both",
        readout="structured_ep",
        max_seq_len=32,
        pack_tokens=256,
        n_queries=8,
        attn_dq=16,
        attn_dv=8,
        attn_dropout=0.1,
        probe_epochs=2,
        probe_max_steps=6,
        probe_patience=1,
        ft_epochs=2,
        ft_max_epochs=2,
        min_steps=1,
        lr_backbone=2.5e-5,
        lr_head=2e-4,
        lr_attn=2e-4,
        l2_sp=10.0,
        ema_decay=0.99,
        post_warmup_ema=True,
        min_batch_patients=8,
        evals_per_epoch=2,
        calibrated_early_stop=True,
        reuse_cached_probe=True,
        save_ft_checkpoint=False,
        num_workers=0,
        compile_flex=False,
    )
    res_b = apollo.adapt(ckpt_dir, stores, bin_cohort, adapt_spec=ad_bin, out_dir=tmp_path / "ad_b")
    assert res_b["ep_probe"]["readout"] == "structured_ep"
    assert res_b["ft"]["readout"] == "structured_ep"
    assert res_b["ft"]["post_warmup_ema"] is True
    assert res_b["ft"]["l2_sp"] == 10.0

    # Cached probe hit reuses structured_ep adapter cleanly
    res_b2 = apollo.adapt(
        ckpt_dir, stores, bin_cohort, adapt_spec=ad_bin, out_dir=tmp_path / "ad_b"
    )
    assert res_b2["ft"]["readout"] == "structured_ep"

    # Competing-risk with structured_ep + Smooth FT
    cr_cohort = apollo.TaskCohort.from_meds(
        cr_dir, stores, task_type="competing_risk", max_seq_len=32, name="ckd_s4"
    )
    ad_cr = AdaptSpec(
        task_type="competing_risk",
        mode="both",
        readout="structured_ep",
        tar_days=1825.0,
        n_surv_bins=4,
        horizons_days=(1095.0, 1825.0),
        max_seq_len=32,
        pack_tokens=256,
        n_queries=8,
        attn_dq=16,
        attn_dv=8,
        probe_epochs=1,
        probe_max_steps=4,
        probe_patience=1,
        ft_epochs=1,
        ft_max_epochs=1,
        min_steps=1,
        l2_sp=5.0,
        ema_decay=0.99,
        post_warmup_ema=True,
        min_batch_patients=8,
        calibrated_early_stop=True,
        save_ft_checkpoint=False,
        num_workers=0,
        compile_flex=False,
    )
    res_cr = apollo.adapt(ckpt_dir, stores, cr_cohort, adapt_spec=ad_cr, out_dir=tmp_path / "ad_cr")
    assert res_cr["ep_probe"]["readout"] == "structured_ep"
    assert res_cr["ft"]["readout"] == "structured_ep"
    assert res_cr["ft"]["post_warmup_ema"] is True


def test_prognos_structured_ep_save_and_reload(tmp_path: Path) -> None:
    """Prognos bridge fits, saves, and reloads readout='structured_ep' + post_warmup_ema=True."""
    pytest.importorskip("prognos")
    from prognos.extend import Features, TrainingData

    from apollo.bridge.prognos import ApolloBinaryEstimator

    meds_dir, _, _ = _build_synthetic_meds(tmp_path)
    store_dir = tmp_path / "store"
    apollo.ingest_meds(
        meds_dir,
        store_dir,
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=2),
    )
    ckpt = apollo.pretrain(
        store_dir,
        recipe=get_recipe(
            "unified_v2", size="tiny", backbone="causal_transformer", compile_flex=False
        ),
        pretrain_spec=PretrainSpec(
            max_seq_len=32,
            pack_tokens=256,
            target_tokens=500,
            eval_every=2,
            val_batches=2,
            log_every=2,
            surv_code_targets=4,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "pt",
    )

    with pytest.raises(SpecError):
        ApolloBinaryEstimator(checkpoint_dir=str(ckpt), readout="invalid_ep")  # type: ignore[arg-type]

    import pyarrow as pa

    n_r = 16
    rng = np.random.default_rng(11)
    r_ids: list[int] = []
    c_ids: list[int] = []
    vals: list[float] = []
    for i in range(n_r):
        r_ids.extend([i, i, i])
        c_ids.extend([1, 2, 3])
        vals.extend(
            [
                float(rng.integers(0, 2)),
                float(rng.normal(60.0, 10.0)),
                float(rng.normal(1.2, 0.3)),
            ]
        )
    ref = pa.table(
        {
            "covariate_id": pa.array([1, 2, 3], type=pa.int64()),
            "covariate_name": pa.array(
                ["condition_era: DIAG//HTN", "age", "measurement: LAB//CREATININE"],
                type=pa.string(),
            ),
            "analysis_id": pa.array([101, 2, 701], type=pa.int64()),
            "concept_id": pa.array([1001, 0, 2001], type=pa.int64()),
        }
    )
    tbl = pa.table(
        {
            "row_id": pa.array(r_ids, type=pa.int64()),
            "covariate_id": pa.array(c_ids, type=pa.int64()),
            "value": pa.array(vals, type=pa.float64()),
        }
    )
    feats = Features.from_arrow(tbl, ref, row_ids=np.arange(n_r, dtype=np.int64))
    td = TrainingData(
        features=feats,
        outcome=np.array([i % 2 == 0 for i in range(n_r)], dtype=np.bool_),
        days_at_risk=np.full(n_r, 180, dtype=np.int64),
        validation=None,
        seed=7,
        threads=1,
    )

    est = ApolloBinaryEstimator(
        checkpoint_dir=str(ckpt),
        mode="ft",
        readout="structured_ep",
        n_queries=8,
        attn_dq=16,
        attn_dv=8,
        epochs=1,
        ft_epochs=1,
        l2_sp=2.0,
        ema_decay=0.99,
        post_warmup_ema=True,
        max_seq_len=32,
        pack_tokens=256,
        device="cpu",
    )
    fitted = est.fit(td)
    preds_before = fitted.predict_risk(feats)
    assert preds_before.shape == (n_r,) and np.all(np.isfinite(preds_before))

    save_dir = tmp_path / "saved_s4"
    fitted.save(save_dir)
    reloaded = est.load_fitted(save_dir)
    preds_after = reloaded.predict_risk(feats)
    assert np.allclose(preds_before, preds_after, atol=1e-6)
