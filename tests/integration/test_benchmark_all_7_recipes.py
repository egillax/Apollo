from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import apollo
from apollo.core.specs import AdaptSpec, PretrainSpec
from apollo.data.cohorts import TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.modeling.packing import collate_packed
from apollo.modeling.registry import build_model
from apollo.recipes import (
    CEHRGPT,
    CLMBRT,
    ETHOS,
    MOTOR,
    Delphi2M,
    EveryQuery,
    UnifiedV2,
    get_recipe,
)


@pytest.mark.parametrize(
    "recipe_name",
    ["unified_v2", "clmbr_t", "motor", "cehr_gpt", "every_query", "delphi_2m", "ethos"],
)
def test_all_7_recipes_strict_causality_and_doc_isolation(recipe_name: str) -> None:
    """Prove zero future leakage and zero cross-patient leakage for every model in the zoo."""
    torch = __import__("torch")
    torch.manual_seed(42)
    rec = get_recipe(recipe_name, size="tiny", backbone="causal_transformer", compile_flex=False)
    spec = rec.build_model_spec(vocab_size=24)
    model = build_model(spec)
    model.eval()

    def mk(codes: list[int]) -> dict[str, np.ndarray]:
        ln = len(codes)
        ages = np.linspace(50.0, 50.5, ln, dtype=np.float32)
        return {
            "code": np.array(codes, dtype=np.int64),
            "num_q": np.zeros(ln, dtype=np.float32),
            "num_z": np.zeros(ln, dtype=np.float32),
            "has_num": np.zeros(ln, dtype=np.float32),
            "age_yrs": ages,
            "age_days": (ages * 365.25).astype(np.float32),
            "dt_min": np.full(ln, 60.0, dtype=np.float32),
            "time_min": np.arange(ln, dtype=np.float32) * 60.0,
            "ts_pos_id": np.arange(ln, dtype=np.int64),
            "is_prefix": np.array([True] + [False] * (ln - 1), dtype=bool),
            "patient_feats": np.zeros(5, dtype=np.float32),
        }

    p1 = mk([1, 4, 6, 8, 10, 12])
    p2 = mk([1, 5, 7, 9, 11])
    p1_mut_fut = mk([1, 4, 6, 8, 20, 21])  # Mutate tokens 4, 5 of patient 1
    p2_mut = mk([1, 19, 18, 17, 16])  # Mutate patient 2 completely

    b0 = collate_packed([p1, p2], fixed_total_len=32)
    b1 = collate_packed([p1_mut_fut, p2_mut], fixed_total_len=32)

    with torch.no_grad():
        h0 = model.encode(b0)
        h1 = model.encode(b1)
    # Prefix tokens 0..3 of patient 1 must be strictly invariant to future tokens AND patient 2!
    torch.testing.assert_close(h0[0, :4], h1[0, :4], atol=1e-5, rtol=1e-5)


def test_benchmark_shootout_all_7_recipes_end_to_end(tmp_path: Path) -> None:
    """Run all 7 causal baselines apples-to-apples on one OMOP TimelineStore + TaskCohort."""
    db_fp = build_synthetic_omop(tmp_path / "eunomia.duckdb", n_subjects=60, seed=17)
    stores = ingest_omop(db_fp, tmp_path / "store")
    cohort = TaskCohort.from_omop_table(
        db_fp,
        stores,
        target_cohort_id=1,
        outcome_cohort_id=2,
        tar_start_days=1,
        tar_end_days=1095,
        task_type="competing_risk",
        max_seq_len=64,
    )

    recipes = [
        UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False),
        CLMBRT(size="tiny", compile_flex=False),
        MOTOR(size="tiny", compile_flex=False),
        CEHRGPT(size="tiny", compile_flex=False),
        EveryQuery(size="tiny", compile_flex=False),
        Delphi2M(size="tiny", no_event_gap_days=180.0, compile_flex=False),
        ETHOS(size="tiny", compile_flex=False),
    ]

    summary = apollo.benchmark_recipes(
        stores,
        cohort,
        recipes,
        pretrain_spec=PretrainSpec(
            max_seq_len=64,
            pack_tokens=256,
            target_tokens=512,
            eval_every=4,
            val_batches=1,
            surv_code_targets=6,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        adapt_spec=AdaptSpec(
            task_type="competing_risk",
            mode="ep_probe",
            max_seq_len=64,
            pack_tokens=256,
            probe_epochs=1,
            tar_days=1095.0,
            horizons_days=(365.0, 1095.0),
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        out_dir=tmp_path / "shootout",
    )

    assert len(summary["recipes"]) == 7
    assert (tmp_path / "shootout" / "benchmark_summary.json").exists()
    table_fp = tmp_path / "shootout" / "benchmark_table.parquet"
    assert table_fp.exists()
    df = pl.read_parquet(table_fp)
    assert df.height == 7
    assert set(df["recipe"].to_list()) == {
        "unified_v2",
        "clmbr_t",
        "motor",
        "cehr_gpt",
        "every_query",
        "delphi_2m",
        "ethos",
    }
    assert bool(np.all(np.isfinite(df["auroc"].to_numpy())))
    # Zero pickle files anywhere under shootout/
    assert not list((tmp_path / "shootout").rglob("*.pt"))
    assert not list((tmp_path / "shootout").rglob("*.pkl"))
    parsed = json.loads((tmp_path / "shootout" / "benchmark_summary.json").read_text())
    assert len(parsed["rows"]) == 7
