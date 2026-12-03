from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

import apollo
from apollo.cli import main as cli_main
from apollo.core.specs import AdaptSpec, PretrainSpec
from apollo.data.builder import TimelineStoreBuilder


def _build_synthetic_meds_and_labels(tmp_path: Path) -> tuple[Path, Path, Path]:
    meds_dir = tmp_path / "meds"
    bin_dir = tmp_path / "labels_binary"
    cr_dir = tmp_path / "labels_cr"
    bin_dir.mkdir(parents=True)
    cr_dir.mkdir(parents=True)

    rng = np.random.default_rng(123)
    base = datetime(2021, 1, 1, tzinfo=UTC)
    codes_pool = ["DIAG//HTN", "DIAG//T2DM", "DRUG//METFORMIN", "LAB//GLUCOSE", "LAB//CREATININE"]

    for split, s0, n_subj in (("train", 0, 40), ("tuning", 100, 16), ("held_out", 200, 16)):
        ev_rows: list[dict[str, object]] = []
        bin_rows: list[dict[str, object]] = []
        cr_rows: list[dict[str, object]] = []
        for i in range(n_subj):
            sid = s0 + i
            high_risk = i % 2 == 0
            ev_rows.append(
                {
                    "subject_id": sid,
                    "time": datetime(1960, 1, 1, tzinfo=UTC),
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
            for k in range(10):
                c = codes_pool[int(rng.integers(0, len(codes_pool)))]
                val = (
                    float(rng.normal(2.0 if high_risk else -1.0, 0.5))
                    if c.startswith("LAB//")
                    else None
                )
                ev_rows.append(
                    {
                        "subject_id": sid,
                        "time": base + timedelta(days=k * 5),
                        "code": c,
                        "numeric_value": val,
                    }
                )
            if i % 6 == 0:
                ev_rows.append(
                    {
                        "subject_id": sid,
                        "time": base + timedelta(days=200),
                        "code": "MEDS_DEATH",
                        "numeric_value": None,
                    }
                )
            pred_t = base + timedelta(days=30)
            bin_rows.append(
                {
                    "subject_id": sid,
                    "prediction_time": pred_t,
                    "boolean_value": bool(high_risk if (i % 5 != 0) else (not high_risk)),
                }
            )
            ev_type = 1 if high_risk and (i % 3 != 0) else (2 if i % 6 == 0 else 0)
            ev_days = (
                float(rng.uniform(20.0, 300.0))
                if ev_type > 0
                else (365.0 if (i % 4 != 0) else float(rng.uniform(100.0, 350.0)))
            )
            cr_rows.append(
                {
                    "subject_id": sid,
                    "prediction_time": pred_t,
                    "event_time_days": ev_days,
                    "event_type": ev_type,
                }
            )

        sp_dir = meds_dir / "data" / split
        sp_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(ev_rows).write_parquet(sp_dir / "part_0.parquet")
        pl.DataFrame(bin_rows).write_parquet(bin_dir / f"{split}.parquet")
        pl.DataFrame(cr_rows).write_parquet(cr_dir / f"{split}.parquet")

    return meds_dir, bin_dir, cr_dir


def test_end_to_end_meds_pretrain_adapt_binary_and_competing_risk(tmp_path: Path) -> None:
    meds_dir, bin_dir, cr_dir = _build_synthetic_meds_and_labels(tmp_path)
    store_dir = tmp_path / "store"
    stores = apollo.ingest_meds(
        meds_dir,
        store_dir,
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=5),
    )

    recipe = apollo.recipes.UnifiedV2(
        size="tiny",
        backbone="causal_transformer",
        compile_flex=False,
    )
    pt_spec = PretrainSpec(
        max_seq_len=64,
        pack_tokens=256,
        target_tokens=600,
        eval_every=2,
        val_batches=2,
        log_every=1,
        surv_code_targets=8,
        surv_lab_targets=4,
        num_workers=0,
        compile_flex=False,
    )
    ckpt_dir = apollo.pretrain(
        stores, recipe=recipe, pretrain_spec=pt_spec, out_dir=tmp_path / "pt"
    )
    assert (ckpt_dir / "model.safetensors").exists()
    assert (ckpt_dir / "surv_spec.json").exists()
    assert (ckpt_dir / "vocab.parquet").exists()

    # Binary adaptation (both ep_probe + warm-started ft)
    bin_cohort = apollo.TaskCohort.from_meds(bin_dir, stores, task_type="binary", max_seq_len=64)
    bin_res = apollo.adapt(
        ckpt_dir,
        stores,
        bin_cohort,
        adapt_spec=AdaptSpec(
            task_type="binary",
            mode="both",
            max_seq_len=64,
            pack_tokens=256,
            probe_epochs=1,
            probe_max_steps=4,
            ft_epochs=1,
            ft_max_epochs=1,
            ft_max_steps=4,
            min_steps=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "eval_bin",
    )
    assert np.isfinite(bin_res["ep_probe"]["held_out"]["auroc"])
    assert np.isfinite(bin_res["ft"]["held_out"]["auroc"])
    assert (tmp_path / "eval_bin" / "ep_probe" / "head_state.safetensors").exists()

    # Competing-risk survival adaptation (ep_probe + warm-started ft)
    cr_cohort = apollo.TaskCohort.from_meds(
        cr_dir, stores, task_type="competing_risk", max_seq_len=64
    )
    cr_res = apollo.adapt(
        ckpt_dir,
        stores,
        cr_cohort,
        adapt_spec=AdaptSpec(
            task_type="competing_risk",
            mode="both",
            max_seq_len=64,
            pack_tokens=256,
            tar_days=365.0,
            n_surv_bins=4,
            horizons_days=(180.0, 365.0),
            probe_epochs=1,
            probe_max_steps=4,
            ft_epochs=1,
            ft_max_epochs=1,
            ft_max_steps=4,
            min_steps=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "eval_cr",
    )
    assert np.isfinite(cr_res["ep_probe"]["held_out"]["auroc"])
    assert np.isfinite(cr_res["ft"]["held_out"]["pe_nll"])
    assert "180d" in cr_res["ft"]["held_out_by_horizon"]

    # CLI aggregate export smoke test
    exp_dir = tmp_path / "export"
    rc = cli_main(["export", "--run-dir", str(tmp_path), "--out-dir", str(exp_dir)])
    assert rc == 0
    payload = json.loads((exp_dir / "aggregate_results.json").read_text())
    assert len(payload["summaries"]) >= 4
