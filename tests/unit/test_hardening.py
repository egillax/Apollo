from __future__ import annotations

import os
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from apollo.core.errors import DataError, SpecError
from apollo.core.specs import BOS_ID, PAD_ID, ModelSpec
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.data.store import TimelineStore
from apollo.engine.ddp import init_distributed
from apollo.modeling.packing import PackedBatch, collate_packed


def _make_item(length: int) -> dict[str, np.ndarray]:
    return {
        "code": np.array([BOS_ID] + [4] * (length - 1), dtype=np.int64),
        "num_q": np.zeros(length, dtype=np.float32),
        "num_z": np.zeros(length, dtype=np.float32),
        "has_num": np.zeros(length, dtype=np.float32),
        "age_yrs": np.full(length, 55.0, dtype=np.float32),
        "dt_min": np.full(length, 30.0, dtype=np.float32),
        "time_min": np.arange(length, dtype=np.float32) * 30.0,
        "ts_pos_id": np.arange(length, dtype=np.int64),
        "is_prefix": np.array([True] + [False] * (length - 1), dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
    }


@given(
    lens=st.lists(st.integers(min_value=2, max_value=40), min_size=1, max_size=6),
    extra_pad=st.integers(min_value=0, max_value=96),
)
@settings(max_examples=40, deadline=None)
def test_collate_packed_closes_trailing_pad_segment_for_varlen_kernels(
    lens: list[int], extra_pad: int
) -> None:
    items = [_make_item(n) for n in lens]
    tot_real = sum(lens)
    fixed_len = tot_real + extra_pad
    batch = collate_packed(items, fixed_total_len=fixed_len, strict_no_drop=True)

    assert int(batch.code.shape[1]) == fixed_len
    assert int(batch.cu_seqlens[0].item()) == 0
    assert int(batch.cu_seqlens[-1].item()) == fixed_len
    assert bool((batch.cu_seqlens[1:] >= batch.cu_seqlens[:-1]).all().item())
    # Exact segment count: B+1 when exact fit, B+2 when trailing pad exists
    expected_cu_len = len(lens) + 1 + (1 if extra_pad > 0 else 0)
    assert int(batch.cu_seqlens.numel()) == expected_cu_len
    if extra_pad > 0:
        assert bool((batch.code[0, tot_real:] == PAD_ID).all().item())
        assert bool(batch.is_prefix[0, tot_real:].all().item())
        assert bool((batch.recency_min[tot_real:] > 1e8).all().item())
    # [PATIENT] prefix token at each doc start has recency_min == 0.0
    for start in batch.cu_seqlens[: len(lens)].tolist():
        assert float(batch.recency_min[start].item()) == 0.0


def test_packed_batch_rejects_unclosed_cu_seqlens() -> None:
    batch = collate_packed([_make_item(10), _make_item(12)], fixed_total_len=64)
    with pytest.raises(DataError, match="trailing pad"):
        PackedBatch(
            code=batch.code,
            num_q=batch.num_q,
            num_z=batch.num_z,
            has_num=batch.has_num,
            age_yrs=batch.age_yrs,
            dt_min=batch.dt_min,
            time_min=batch.time_min,
            position_ids=batch.position_ids,
            ts_pos_id=batch.ts_pos_id,
            is_prefix=batch.is_prefix,
            doc_id=batch.doc_id,
            cu_seqlens=torch.tensor([0, 10, 22], dtype=torch.int64),  # missing 64!
            last_idx=batch.last_idx,
            recency_min=batch.recency_min,
            row_indices=batch.row_indices,
        )


def test_store_sanitizes_nan_inf_numerics_and_extreme_timestamps(tmp_path: Path) -> None:
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=24, seed=11)
    ingest_omop(db_fp, tmp_path / "store")
    tr_dir = tmp_path / "store" / "train"

    # Inject corrupt NaN / +/-inf values and extreme timestamps into store arrays
    num_q = np.load(tr_dir / "num_q.npy")
    num_z = np.load(tr_dir / "num_z.npy")
    times = np.load(tr_dir / "times_sec.npy")
    num_q[0] = np.nan
    num_z[0] = np.inf
    if num_q.size > 1:
        num_q[1] = 0.5
        num_z[1] = -np.inf
    if times.size > 2:
        times[-1] = times[0] + 10**12  # extreme future jump (~31,000 years)
    np.save(tr_dir / "num_q.npy", num_q)
    np.save(tr_dir / "num_z.npy", num_z)
    np.save(tr_dir / "times_sec.npy", times)

    dirty_store = TimelineStore(tmp_path / "store", "train")
    for si in range(dirty_store.n_subjects):
        n_ev = int(dirty_store.offsets[si + 1] - dirty_store.offsets[si])
        item = dirty_store.slice_continuous_v2(si, 0, n_ev, max_len=128)
        for key in ("num_q", "num_z", "has_num", "age_yrs", "dt_min", "time_min", "patient_feats"):
            assert np.all(np.isfinite(item[key])), f"Non-finite values leaked in {key}"
        assert float(item["dt_min"].min()) >= 0.0
        assert float(item["time_min"].min()) >= 0.0


def test_ingest_omop_zero_duckdb_user_warnings(tmp_path: Path) -> None:
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=20, seed=19)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        stores = ingest_omop(db_fp, tmp_path / "store")
    assert stores["train"].n_subjects > 0


def test_ddp_missing_master_addr_raises_clear_spec_error() -> None:
    env = {k: v for k, v in os.environ.items() if k != "MASTER_ADDR"}
    env.update({"WORLD_SIZE": "2", "RANK": "0", "LOCAL_RANK": "0"})
    with mock.patch.dict(os.environ, env, clear=True):
        with pytest.raises(SpecError, match="MASTER_ADDR"):
            init_distributed(prefer_cuda=False)


def test_zero_pickle_across_entire_apollo_package() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src" / "apollo"
    forbidden = ("import pickle", "from pickle", "torch.save(", "torch.load(", "joblib.")
    hits: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        text = py_file.read_text()
        for tok in forbidden:
            if tok in text:
                hits.append(f"{py_file.relative_to(src_root)}: {tok}")
    assert not hits, f"Forbidden pickle/unsafe serialization calls found: {hits}"


def test_model_spec_and_adapt_spec_hardened_defaults() -> None:
    spec = ModelSpec.from_size("tiny", vocab_size=32, backbone="causal_transformer")
    assert spec.vocab_size == 32
    from apollo.core.specs import AdaptSpec

    ad = AdaptSpec()
    assert ad.lr_backbone <= 1.5e-5
    assert ad.lr_head <= 1.5e-5
    assert ad.ft_epochs == 2
