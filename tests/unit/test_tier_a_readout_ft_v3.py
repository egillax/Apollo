"""Verification tests for Tier-A / v3 zero-retrain NumericAwareEP readout & FT Engine v3."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

import apollo
from apollo.core.specs import BOS_ID, AdaptSpec, ExportSpec, ModelSpec, PretrainSpec
from apollo.data.builder import TimelineStoreBuilder
from apollo.data.store import compute_causal_within_code_delta
from apollo.engine.adapt import (
    apply_temperature_probs,
    build_llrd_optimizer,
    fit_temperature_binary,
)
from apollo.modeling.adapters import DownstreamClassifier, NumericAwareEP, ResidualSwiGLUHead
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.packing import collate_packed
from apollo.recipes import get_recipe


def _build_synthetic_meds(tmp_path: Path) -> tuple[Path, Path, Path]:
    meds_dir = tmp_path / "meds"
    bin_dir = tmp_path / "labels_binary"
    cr_dir = tmp_path / "labels_cr"
    bin_dir.mkdir(parents=True)
    cr_dir.mkdir(parents=True)

    rng = np.random.default_rng(77)
    base = datetime(2021, 1, 1, tzinfo=UTC)
    codes_pool = ["DIAG//HTN", "DIAG//CKD", "DRUG//ACEI", "LAB//CREATININE", "LAB//BICARB"]

    for split, s0, n_subj in (("train", 0, 32), ("tuning", 100, 16), ("held_out", 200, 16)):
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
                if c.startswith("LAB//"):
                    # Rising lab trajectory on high-risk subjects so delta_z is informative
                    val = float(rng.normal((0.5 + 0.3 * k) if high_risk else -0.5, 0.3))
                else:
                    val = None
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


def test_causal_within_code_delta_strict_and_perm_invariant() -> None:
    """Within-code delta_z uses strictly earlier timestamps (t_j < t_i) and is perm-invariant."""
    codes = np.array([10, 10, 11, 10, 10, 10], dtype=np.int64)
    times = np.array([100, 100, 100, 3700, 3700, 7300], dtype=np.int64)
    zvals = np.array([1.0, 2.0, 0.5, 4.5, 0.5, 5.5], dtype=np.float32)
    hnum = np.ones(6, dtype=np.float32)

    dz, hp = compute_causal_within_code_delta(codes, times, zvals, hnum)
    assert np.all(hp[:3] == 0.0) and np.all(dz[:3] == 0.0)
    assert hp[3] == 1.0 and hp[4] == 1.0 and hp[5] == 1.0
    assert abs(float(dz[3]) - math.asinh(4.5 - 1.5) / 3.7) < 1e-5
    assert abs(float(dz[4]) - math.asinh(0.5 - 1.5) / 3.7) < 1e-5
    assert abs(float(dz[5]) - math.asinh(5.5 - 2.5) / 3.7) < 1e-5

    perm = np.array([1, 2, 0, 4, 3, 5], dtype=np.int64)
    dz_p, hp_p = compute_causal_within_code_delta(codes[perm], times[perm], zvals[perm], hnum[perm])
    assert np.allclose(dz_p, dz[perm], atol=1e-6)
    assert np.array_equal(hp_p, hp[perm])


def test_numeric_aware_ep_zero_leakage_0_event_finite_grad_and_tails(tmp_path: Path) -> None:
    """NumericAwareEP has zero cross-doc leakage, finite 0-event backward, and un-clipped tails."""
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
    b0 = collate_packed([it0], fixed_total_len=64, strict_no_drop=True)
    bp = collate_packed([it1, it0, it2], fixed_total_len=64, strict_no_drop=True)

    ep = NumericAwareEP(hidden_size=32, n_queries=8, d_q=16, d_v=8)
    h1, x1 = torch.randn(1, 64, 32), torch.randn(1, 64, 32)
    h2, x2 = torch.randn(1, 64, 32), torch.randn(1, 64, 32)
    hp, xp = torch.zeros(1, 64, 32), torch.zeros(1, 64, 32)
    n1, n2 = it1["code"].size, it2["code"].size
    hp[:, :n1], xp[:, :n1] = h1[:, :n1], x1[:, :n1]
    hp[:, n1 : n1 + 1], xp[:, n1 : n1 + 1] = torch.randn(1, 1, 32), torch.randn(1, 1, 32)
    hp[:, n1 + 1 : n1 + 1 + n2], xp[:, n1 + 1 : n1 + 1 + n2] = h2[:, :n2], x2[:, :n2]

    with torch.no_grad():
        c1, num1, s1, ln1 = ep(h1, x1, b1)
        c2, num2, s2, ln2 = ep(h2, x2, b2)
        cp, nump, sp, lnp = ep(hp, xp, bp)
        assert torch.allclose(cp[0], c1[0], atol=1e-5) and torch.allclose(
            nump[0], num1[0], atol=1e-5
        )
        assert torch.allclose(sp[0], s1[0], atol=1e-5) and torch.allclose(lnp[0], ln1[0], atol=1e-5)
        assert torch.allclose(cp[2], c2[0], atol=1e-5) and torch.allclose(
            nump[2], num2[0], atol=1e-5
        )
        assert torch.allclose(sp[2], s2[0], atol=1e-5) and torch.allclose(lnp[2], ln2[0], atol=1e-5)
        # Prefix-only (0 clinical events) patient retains [PATIENT] demographics (<1 sink mass)
        # while keeping the clinical numeric side-channel strictly zero.
        assert bool((sp[1] > 0.0).all().item()) and bool((sp[1] < 0.999).all().item())
        assert torch.allclose(nump[1], torch.zeros_like(nump[1]), atol=1e-6)
        assert torch.isfinite(lnp[1]).all()

    hp_req = hp.clone().requires_grad_(True)
    xp_req = xp.clone().requires_grad_(True)
    cp, nump, sp, lnp = ep(hp_req, xp_req, bp)
    (cp.sum() + nump.sum() + sp.sum() + lnp.sum()).backward()
    assert hp_req.grad is not None and torch.isfinite(hp_req.grad).all()
    assert xp_req.grad is not None and torch.isfinite(xp_req.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in ep.parameters() if p.grad is not None)

    c0, num0, s0, _ = ep(torch.randn(1, 64, 32), torch.randn(1, 64, 32), b0)
    assert torch.isfinite(c0).all()
    assert bool((s0 > 0.0).all().item()) and bool((s0 < 0.999).all().item())
    assert torch.allclose(num0, torch.zeros_like(num0), atol=1e-6)

    # Pure-PAD (0 valid tokens) still falls back cleanly to sink_mass == 1.0 and zero outputs
    b_pad = collate_packed([it0], fixed_total_len=64, strict_no_drop=True)
    b_pad.code.fill_(0)
    cpad, numpad, spad, lnpad = ep(torch.randn(1, 64, 32), torch.randn(1, 64, 32), b_pad)
    assert torch.allclose(cpad, torch.zeros_like(cpad), atol=1e-6)
    assert torch.allclose(numpad, torch.zeros_like(numpad), atol=1e-6)
    assert torch.allclose(spad, torch.ones_like(spad), atol=1e-6)
    assert torch.allclose(lnpad, torch.zeros_like(lnpad), atol=1e-6)

    head = ResidualSwiGLUHead(in_dim=32, out_dim=1, hidden_dim=16, dropout=0.1)
    with torch.no_grad():
        head.w_lin.bias.fill_(-1.8)
    z_in = torch.randn(4, 32, requires_grad=True)
    out = head(z_in)
    assert torch.allclose(out, torch.full_like(out, -1.8), atol=0.05)
    out.sum().backward()
    assert z_in.grad is not None and float(z_in.grad.abs().max().item()) > 0.0


def test_fit_temperature_binary_and_llrd_plr_exemption() -> None:
    """1-DOF temperature scaling recovers T~2.0 and LLRD exempts input_emb.plr cleanly."""
    rng = np.random.default_rng(7)
    z_true = rng.normal(0.0, 1.5, size=2000)
    y = (rng.random(2000) < (1.0 / (1.0 + np.exp(-z_true)))).astype(np.int8)
    p_over = 1.0 / (1.0 + np.exp(-2.0 * z_true))
    t_opt, cal_ll, p_cal = fit_temperature_binary(y, p_over)
    raw_ll = float(
        -np.mean(
            y * np.log(np.clip(p_over, 1e-7, 1 - 1e-7))
            + (1 - y) * np.log(np.clip(1 - p_over, 1e-7, 1 - 1e-7))
        )
    )
    assert cal_ll < raw_ll
    assert 1.6 < t_opt < 2.4
    assert np.allclose(p_cal, apply_temperature_probs(p_over, t_opt), atol=1e-7)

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
    clf = DownstreamClassifier(model, readout="numeric_ep_v3", n_queries=8, attn_dq=16, attn_dv=8)
    opt = build_llrd_optimizer(
        clf,
        lr_backbone=2.5e-5,
        lr_head=2e-4,
        lr_attn=1.5e-4,
        lr_plr=6e-5,
        llrd=0.90,
        weight_decay=0.05,
        backbone_weight_decay=0.0,
    )
    p2g = {id(p): pg for pg in opt.param_groups for p in pg["params"]}
    assert abs(float(p2g[id(clf.model.input_emb.plr.freq_q)]["lr"]) - 6e-5) < 1e-10
    assert abs(float(p2g[id(clf.model.input_emb.alpha_beta)]["lr"]) - 6e-5) < 1e-10
    assert abs(float(p2g[id(clf.model.input_emb.code_emb.weight)]["lr"]) - 2.5e-5 * 0.81) < 1e-10
    assert clf.v3_pool is not None and clf.v3_head is not None
    assert abs(float(p2g[id(clf.v3_head.w_lin.weight)]["lr"]) - 2e-4) < 1e-10
    assert abs(float(p2g[id(clf.v3_pool.k_h_proj.weight)]["lr"]) - 1.5e-4) < 1e-10
    assert float(p2g[id(clf.v3_pool.queries)]["weight_decay"]) == 0.0
    assert float(p2g[id(clf.model.backbone.layers[0].mlp.w_down.weight)]["weight_decay"]) == 0.0


def test_adapt_tier_a_v3_binary_and_competing_risk_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end Apollo v2 pretrain + Tier-A v3 adapt (binary & competing-risk + cache hit)."""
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
        bin_dir, stores, task_type="binary", max_seq_len=32, name="aki_bin"
    )
    ad_bin = AdaptSpec(
        task_type="binary",
        mode="both",
        readout="numeric_ep_v3",
        max_seq_len=32,
        pack_tokens=256,
        n_queries=8,
        attn_dq=16,
        attn_dv=8,
        attn_dropout=0.15,
        probe_epochs=1,
        probe_max_steps=4,
        ft_epochs=2,
        ft_max_epochs=2,
        min_steps=1,
        lr_backbone=2.5e-5,
        lr_head=2e-4,
        lr_attn=2e-4,
        lr_plr=6e-5,
        llrd=0.94,
        l2_sp=0.1,
        ema_decay=0.99,
        ft_backbone_dropout=0.1,
        min_batch_patients=8,
        evals_per_epoch=2,
        calibrated_early_stop=True,
        save_ft_checkpoint=True,
        num_workers=0,
        compile_flex=False,
    )
    res_b = apollo.adapt(ckpt_dir, stores, bin_cohort, adapt_spec=ad_bin, out_dir=tmp_path / "ad_b")
    assert res_b["ep_probe"]["readout"] == "numeric_ep_v3"
    assert res_b["ft"]["readout"] == "numeric_ep_v3"
    assert res_b["ft"]["calibrated_early_stop"] is True
    assert 0.25 <= res_b["ft"]["temp_cal"] <= 4.0
    assert res_b["ft"]["l2_sp"] == 0.1 and res_b["ft"]["min_batch_patients"] == 8

    for st_name in ("ep_probe", "ft"):
        p_path = tmp_path / "ad_b" / st_name / "progress.jsonl"
        assert p_path.exists()
        rows = [
            json.loads(line) for line in p_path.read_text(encoding="utf-8").splitlines() if line
        ]
        assert len(rows) >= 1
        assert rows == res_b[st_name]["epoch_logs"]
        for r in rows:
            assert r["stage"] == st_name
            assert r["cohort"] == "aki_bin"
            assert r["step"] > 0 and r["total_steps"] >= r["step"]
            assert isinstance(r["is_best"], bool)
            assert "tuning_nll" in r and "best_tuning_nll" in r
            assert "tuning_auroc" in r and "tuning_auprc" in r
            assert "train_nll" in r and "elapsed_s" in r

    # Verify small-cell export suppression redacts epoch_logs
    exp_json = apollo.export_study(
        tmp_path / "ad_b",
        tmp_path / "exp_b",
        spec=ExportSpec(min_cell_count=20),
    )
    exp_payload = json.loads(exp_json.read_text(encoding="utf-8"))
    assert exp_payload["summaries"]["ft/summary.json"]["epoch_logs"] == "<suppressed:20>"
    assert exp_payload["summaries"]["ep_probe/summary.json"]["epoch_logs"] == "<suppressed:20>"

    # Competing-risk with cause1_balance + calibrated_early_stop + reuse_cached_probe
    cr_cohort = apollo.TaskCohort.from_meds(
        cr_dir, stores, task_type="competing_risk", max_seq_len=32, name="ckd_cr"
    )
    ad_cr = AdaptSpec(
        task_type="competing_risk",
        mode="both",
        readout="numeric_ep_v3",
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
        ft_epochs=1,
        ft_max_epochs=1,
        min_steps=1,
        l2_sp=0.1,
        ema_decay=0.99,
        min_batch_patients=8,
        calibrated_early_stop=True,
        cause1_balance=True,
        save_ft_checkpoint=False,
        num_workers=0,
        compile_flex=False,
    )
    res_cr = apollo.adapt(ckpt_dir, stores, cr_cohort, adapt_spec=ad_cr, out_dir=tmp_path / "ad_cr")
    assert res_cr["ft"]["readout"] == "numeric_ep_v3"
    assert res_cr["ft"]["cause1_weight"] >= 1.0
    cr_rows = [
        json.loads(line)
        for line in (tmp_path / "ad_cr" / "ft" / "progress.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert len(cr_rows) >= 1 and cr_rows == res_cr["ft"]["epoch_logs"]
    assert "tuning_c1_nll" in cr_rows[-1] and "tuning_oe" in cr_rows[-1]

    captured = capsys.readouterr().out
    assert "[EP_PROBE_START aki_bin]" in captured
    assert "[EP_PROBE_EVAL aki_bin]" in captured
    assert "[FT_START aki_bin]" in captured
    assert "[FT_EVAL aki_bin]" in captured
    assert "[FT_EVAL ckd_cr]" in captured


@pytest.mark.gpu
def test_numeric_ep_v3_hybrid_gdn2_gpu(tmp_path: Path) -> None:
    """Blackwell GPU check: NumericAwareEP + ResidualSwiGLUHead on hybrid_gdn2 (fla) with bf16."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("fla")
    torch.manual_seed(0)
    dev = torch.device("cuda")
    meds_dir, _, _ = _build_synthetic_meds(tmp_path)
    stores = apollo.ingest_meds(
        meds_dir,
        tmp_path / "store",
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=2),
    )
    st = stores["train"]
    spec = ModelSpec(
        vocab_size=st.vocab_size,
        backbone="hybrid_gdn2",
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=512,
        gdn_mlp_size=448,
        dropout=0.1,
        compile_flex=False,
        use_survival_head=False,
    )
    model = ApolloFoundationModel(spec).to(device=dev, dtype=torch.float32)
    clf = DownstreamClassifier(
        model, readout="numeric_ep_v3", n_queries=16, attn_dq=64, attn_dv=16
    ).to(device=dev, dtype=torch.float32)
    items = [st.slice_continuous_v2(i, 0, 12, max_len=32) for i in range(4)]
    batch = collate_packed(items, fixed_total_len=128, strict_no_drop=True).to(dev)
    logits = clf.forward_logits(batch)
    assert logits.shape == (4,) and torch.isfinite(logits).all()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.tensor([1.0, 0.0, 1.0, 0.0], device=dev)
    )
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in clf.parameters() if p.grad is not None)
    assert clf.v3_pool is not None and clf.v3_head is not None
    assert clf.v3_pool.k_num_proj.weight.grad is not None
    assert float(clf.v3_pool.k_num_proj.weight.grad.abs().max().item()) > 0.0
    assert clf.v3_head.w_out.weight.grad is not None
    assert float(clf.v3_head.w_out.weight.grad.abs().max().item()) > 0.0
