from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import apollo
from apollo.core.errors import MissingDependencyError
from apollo.core.specs import AdaptSpec, ExportSpec, PretrainSpec
from apollo.data.cohorts import TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.recipes.unified_v2 import UnifiedV2


@pytest.mark.parametrize("as_parquet_dir", [False, True])
def test_ingest_omop_visits_ontology_and_unit_invariance(
    tmp_path: Path, as_parquet_dir: bool
) -> None:
    target = tmp_path / ("omop_parquet" if as_parquet_dir else "omop.duckdb")
    src = build_synthetic_omop(target, n_subjects=60, seed=42, as_parquet_dir=as_parquet_dir)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        stores = ingest_omop(src, tmp_path / "store")

    tr = stores["train"]
    assert tr.n_subjects > 0
    assert tr.n_events > 0
    assert tr.has_visits, "Expected structured visit_occurrence spans to be extracted"
    assert tr.has_ontology, "Expected concept_ancestor CSR ontology to be extracted"
    assert tr.visit_offsets is not None
    assert tr.visit_span_sec is not None
    assert tr.death_sec is not None
    assert tr.obs_end_sec is not None

    # Verify ontology ancestor resolution: T2DM (201826) -> Diabetes (201820) internal code_id
    assert tr.vocab_df is not None
    key_to_cid = dict(
        zip(tr.vocab_df["canonical_key"].to_list(), tr.vocab_df["code_id"].to_list(), strict=True)
    )
    assert "OMOP:201826" in key_to_cid
    assert "OMOP:201820" in key_to_cid
    t2dm_cid = int(key_to_cid["OMOP:201826"])
    dm_cid = int(key_to_cid["OMOP:201820"])
    anc = set(tr.ancestors_of(t2dm_cid).tolist())
    assert dm_cid in anc

    # Verify mixed-unit glucose (OMOP:3004501 in mg/dL vs mmol/L) normalized independently per unit
    assert "OMOP:3004501" in key_to_cid
    glu_cid = int(key_to_cid["OMOP:3004501"])
    glu_mask = np.asarray(tr.codes) == glu_cid
    assert int(glu_mask.sum()) >= 20
    glu_units = np.unique(np.asarray(tr.unit_id)[glu_mask])
    assert glu_units.size >= 2, "Expected both mg/dL and mmol/L units for glucose"
    for uid in glu_units.tolist():
        sub_z = np.asarray(tr.num_z)[glu_mask & (np.asarray(tr.unit_id) == uid)]
        assert np.all(np.isfinite(sub_z))
        # Per-unit robust median centering puts each unit's median z close to 0.0
        assert abs(float(np.median(sub_z))) < 0.35


def test_omop_cohorts_pretrain_adapt_competing_risk_and_export(tmp_path: Path) -> None:
    db_fp = build_synthetic_omop(tmp_path / "eunomia.duckdb", n_subjects=90, seed=7)
    stores = ingest_omop(db_fp, tmp_path / "store")

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        cr_cohort = TaskCohort.from_omop_table(
            db_fp,
            stores,
            target_cohort_id=1,
            outcome_cohort_id=2,
            tar_start_days=1,
            tar_end_days=1095,
            remove_prior_outcome=True,
            task_type="competing_risk",
            max_seq_len=128,
        )
        bin_cohort = TaskCohort.from_omop_table(
            db_fp,
            stores,
            target_cohort_id=1,
            outcome_cohort_id=2,
            tar_start_days=1,
            tar_end_days=1095,
            remove_prior_outcome=True,
            task_type="binary",
            max_seq_len=128,
        )
        bin_cohort_no_tar = TaskCohort.from_omop_table(
            db_fp,
            stores,
            target_cohort_id=1,
            outcome_cohort_id=2,
            tar_start_days=1,
            tar_end_days=1095,
            remove_prior_outcome=True,
            require_time_at_risk=False,
            task_type="binary",
            max_seq_len=128,
        )

    assert len(cr_cohort["train"]) > 0
    assert len(cr_cohort["held_out"]) > 0
    # Default binary OHDSI PLP require_time_at_risk excludes censored/dead-before-TAR controls
    assert 0 < len(bin_cohort["train"]) < len(cr_cohort["train"])
    assert len(bin_cohort_no_tar["train"]) == len(cr_cohort["train"])
    all_ev_types = np.concatenate(
        [cr_cohort[sp].event_type for sp in ("train", "tuning", "held_out")]
    )
    assert 1 in all_ev_types, "Expected uncensored outcome events (cause 1)"
    assert 2 in all_ev_types or 0 in all_ev_types, "Expected death (cause 2) or censoring (0)"

    # Circepy raises crisp MissingDependencyError when ohdsi-circepy is not installed
    try:
        import importlib

        importlib.import_module("circe.cohortdefinition")
        has_circe = True
    except ImportError:
        has_circe = False
    if not has_circe:
        with pytest.raises(MissingDependencyError, match="ohdsi-circepy"):
            TaskCohort.from_circepy(
                db_fp, stores, target_json="{}", outcome_json="{}", task_type="binary"
            )

    # Full end-to-end pretrain -> competing-risk adapt -> aggregate small-cell-suppressed export
    recipe = UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False)
    pt_dir = tmp_path / "run" / "pretrain"
    best_ckpt = apollo.pretrain(
        tmp_path / "store",
        recipe=recipe,
        pretrain_spec=PretrainSpec(
            max_seq_len=64,
            pack_tokens=256,
            target_tokens=1024,
            eval_every=4,
            val_batches=2,
            surv_code_targets=6,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        out_dir=pt_dir,
    )
    assert (best_ckpt / "model.safetensors").exists()
    assert (best_ckpt / "vocab.parquet").exists()

    ev_dir = tmp_path / "run" / "eval" / "t2dm_to_mi"
    res = apollo.adapt(
        best_ckpt,
        stores,
        cr_cohort,
        adapt_spec=AdaptSpec(
            task_type="competing_risk",
            mode="both",
            max_seq_len=64,
            pack_tokens=256,
            probe_epochs=2,
            ft_epochs=2,
            ft_max_epochs=2,
            min_steps=2,
            tar_days=1095.0,
            horizons_days=(365.0, 1095.0),
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        out_dir=ev_dir,
    )
    assert "ep_probe" in res and "ft" in res
    assert np.isfinite(res["ft"]["held_out"]["auroc"])

    exp_fp = apollo.export_study(
        tmp_path / "run",
        tmp_path / "export",
        spec=ExportSpec(min_cell_count=5),
    )
    payload = json.loads(exp_fp.read_text())
    assert payload["provenance"]["schema_version"]
    assert payload["summaries"]
    # Zero pickle files anywhere under run/ or export/
    assert not list((tmp_path / "run").rglob("*.pt"))
    assert not list((tmp_path / "run").rglob("*.pkl"))
