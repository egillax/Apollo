from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import torch

import apollo
from apollo.core.specs import UNK_ID, ExportSpec, ModelSpec
from apollo.data.builder import TimelineStoreBuilder
from apollo.data.store import VocabAligner
from apollo.modeling.io import load_checkpoint, save_checkpoint
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.packing import collate_packed


def _make_unit_meds_dir(tmp_path: Path) -> Path:
    """Create a synthetic MEDS dataset where Glucose is recorded in both mg/dL and mmol/L."""
    meds_dir = tmp_path / "meds_units"
    rng = np.random.default_rng(7)
    base = datetime(2020, 1, 1, tzinfo=UTC)
    for split, s0, n_subj in (("train", 0, 30), ("tuning", 100, 8), ("held_out", 200, 8)):
        rows: list[dict[str, object]] = []
        for i in range(n_subj):
            sid = s0 + i
            rows.append(
                {
                    "subject_id": sid,
                    "time": datetime(1965, 6, 1, tzinfo=UTC),
                    "code": "MEDS_BIRTH",
                    "numeric_value": None,
                    "unit": None,
                }
            )
            rows.append(
                {
                    "subject_id": sid,
                    "time": None,
                    "code": "GENDER//M" if (i % 2 == 0) else "GENDER//F",
                    "numeric_value": None,
                    "unit": None,
                }
            )
            use_mmol = i % 2 == 1
            for k in range(8):
                z_true = float(rng.normal(0.0, 1.0))
                if use_mmol:
                    # mean 5.5 mmol/L, sd 1.0 mmol/L
                    val = 5.5 + 1.0 * z_true
                    unit = "mmol/L"
                else:
                    # exact 18x mg/dL equivalent: mean 99.0 mg/dL, sd 18.0 mg/dL
                    val = 99.0 + 18.0 * z_true
                    unit = "mg/dL"
                rows.append(
                    {
                        "subject_id": sid,
                        "time": base + timedelta(days=k * 10),
                        "code": "OMOP:3004501",
                        "numeric_value": val,
                        "unit": unit,
                    }
                )
            if i % 5 == 0:
                rows.append(
                    {
                        "subject_id": sid,
                        "time": base + timedelta(days=120),
                        "code": "MEDS_DEATH",
                        "numeric_value": None,
                        "unit": None,
                    }
                )
        sp_dir = meds_dir / "data" / split
        sp_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows).write_parquet(sp_dir / "shard_0.parquet")
    return meds_dir


def test_per_code_unit_normalization_prevents_unit_collision(tmp_path: Path) -> None:
    meds_dir = _make_unit_meds_dir(tmp_path)
    stores = apollo.ingest_meds(
        meds_dir,
        tmp_path / "store",
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=10),
    )
    tr = stores["train"]
    assert tr.vocab_df is not None
    # Single shared canonical concept ID for Glucose across both mg/dL and mmol/L!
    gluc_rows = tr.vocab_df.filter(pl.col("canonical_key") == "OMOP:3004501")
    assert gluc_rows.height == 1
    gluc_cid = int(gluc_rows["code_id"][0])

    # Both unit groups have median ~0 and IQR ~1 after per-(code, unit) robust normalization
    mask = np.asarray(tr.codes) == gluc_cid
    units = np.asarray(tr.unit_id)[mask]
    zs = np.asarray(tr.num_z)[mask]
    uniq_u = sorted(int(u) for u in np.unique(units) if int(u) > 0)
    assert len(uniq_u) == 2
    for u in uniq_u:
        zu = zs[units == u]
        assert abs(float(np.median(zu))) < 0.05
        assert abs(float(np.quantile(zu, 0.75) - np.quantile(zu, 0.25)) - 1.0) < 0.05


def test_cross_site_vocab_aligner() -> None:
    ckpt_vocab = pl.DataFrame(
        {
            "code_id": [0, 1, 2, 3, 4],
            "canonical_key": ["<PAD>", "<PATIENT>", "<UNK>", "OMOP:3004501", "OMOP:201826"],
            "omop_concept_id": [0, 0, 0, 3004501, 201826],
        }
    )
    site_vocab = pl.DataFrame(
        {
            "code_id": [0, 1, 2, 3, 4, 5],
            "canonical_key": [
                "<PAD>",
                "<PATIENT>",
                "<UNK>",
                "LOCAL_T2DM",
                "OMOP:3004501",
                "SITE_ONLY_CODE",
            ],
            "omop_concept_id": [0, 0, 0, 201826, 3004501, 9999999],
        }
    )
    aligned = VocabAligner.align(site_vocab, ckpt_vocab)
    assert aligned.matched_concepts == 2
    assert int(aligned.site_to_ckpt[3]) == 4  # matched via omop_concept_id
    assert int(aligned.site_to_ckpt[4]) == 3  # matched via canonical_key
    assert int(aligned.site_to_ckpt[5]) == UNK_ID


def test_safetensors_checkpoint_roundtrip_tied_and_untied(tmp_path: Path) -> None:
    for untie in (False, True):
        spec = ModelSpec.from_size(
            "tiny",
            vocab_size=32,
            backbone="causal_transformer",
            untie_lm_head=untie,
            use_survival_head=False,
            compile_flex=False,
        )
        m1 = ApolloFoundationModel(spec).eval()
        cdir = tmp_path / f"ckpt_untie_{untie}"
        save_checkpoint(m1, cdir)
        assert (cdir / "model.safetensors").exists()
        assert (cdir / "config.json").exists()
        assert (cdir / "provenance.json").exists()
        assert not list(cdir.glob("*.pt"))
        assert not list(cdir.glob("*.pkl"))

        m2, _, _ = load_checkpoint(cdir, compile_flex=False, device="cpu")
        m2.eval()
        if not untie:
            assert m2.lm_head.weight.data_ptr() == m2.input_emb.code_emb.weight.data_ptr()
        item = {
            "code": np.array([1, 5, 8, 12], dtype=np.int64),
            "num_q": np.array([0.0, 0.2, 0.8, 0.0], dtype=np.float32),
            "num_z": np.array([0.0, -0.5, 1.4, 0.0], dtype=np.float32),
            "has_num": np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32),
            "age_yrs": np.array([50.0, 50.0, 50.1, 50.2], dtype=np.float32),
            "dt_min": np.array([0.0, 0.0, 60.0, 120.0], dtype=np.float32),
            "time_min": np.array([0.0, 0.0, 60.0, 180.0], dtype=np.float32),
            "ts_pos_id": np.array([0, 1, 2, 3], dtype=np.int64),
            "is_prefix": np.array([True, False, False, False], dtype=bool),
            "patient_feats": np.array([1.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float32),
        }
        batch = collate_packed([item], fixed_total_len=128)
        with torch.no_grad():
            h1 = m1.encode(batch)
            h2 = m2.encode(batch)
        assert torch.allclose(h1, h2, atol=1e-6)


def test_aggregate_export_suppresses_small_cells(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "task_a").mkdir(parents=True)
    (run_dir / "task_a" / "summary.json").write_text(
        json.dumps({"n_ho": 100, "pos_ho": 3, "cause2_ho": 0, "auroc": 0.91})
    )
    (run_dir / "task_a" / "predictions.parquet").write_bytes(b"SECRET_PATIENT_DATA")

    out_fp = apollo.export_study(run_dir, tmp_path / "export", spec=ExportSpec(min_cell_count=5))
    payload = json.loads(out_fp.read_text())
    s = payload["summaries"]["task_a/summary.json"]
    assert s["n_ho"] == 100
    assert s["pos_ho"] == "<5"
    assert s["cause2_ho"] == 0
    assert not list((tmp_path / "export").rglob("*.parquet"))


def test_source_tree_has_zero_pickle_or_torch_save() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src" / "apollo"
    bad = re.compile(r"\b(import\s+pickle|pickle\.|torch\.save|torch\.load)\b")
    for py_fp in sorted(src_root.rglob("*.py")):
        txt = py_fp.read_text()
        assert not bad.search(txt), f"Forbidden pickle/torch.save/load found in {py_fp}"
