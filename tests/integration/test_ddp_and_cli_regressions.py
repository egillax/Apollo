"""Real 2-rank gloo DDP tests (all 7 recipes + NaN recovery), CLI & VocabAligner tests."""

from __future__ import annotations

import dataclasses
import json
import os
import socket
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import apollo
from apollo.cli import main as cli_main
from apollo.core.specs import AdaptSpec
from apollo.data.cohorts import TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.data.store import TimelineStore, build_survival_target_spec
from apollo.modeling.packing import PackedBatch, collate_packed
from apollo.modeling.registry import build_model
from apollo.modeling.views import build_pretrain_dataset
from apollo.recipes import (
    CEHRGPT,
    CLMBRT,
    ETHOS,
    MOTOR,
    Delphi2M,
    EveryQuery,
    UnifiedV2,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker_all_7_recipes_and_nan(
    rank: int, world_size: int, port: int, store_dir: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        tr = TimelineStore(Path(store_dir), "train")
        surv_spec = build_survival_target_spec(tr, n_code_targets=4, n_lab_targets=2)
        recipes = [
            UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False),
            CLMBRT(size="tiny", compile_flex=False),
            MOTOR(size="tiny", compile_flex=False),
            CEHRGPT(size="tiny", compile_flex=False),
            EveryQuery(size="tiny", compile_flex=False),
            Delphi2M(size="tiny", compile_flex=False),
            ETHOS(size="tiny", compile_flex=False),
        ]

        for rec in recipes:
            torch.manual_seed(17)
            spec = rec.build_model_spec(tr.vocab_size)
            if spec.use_survival_head:
                spec = dataclasses.replace(spec, surv_n_targets=surv_spec.n_targets)
            base_model = build_model(spec)
            ddp_model = DDP(base_model, find_unused_parameters=False)
            opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
            ds = build_pretrain_dataset(
                spec, tr, max_seq_len=32, surv_spec=surv_spec, seed=1 + rank
            )

            # Step 1: Normal step (rank 0 tests empty-lab / empty-survival skip branches!)
            item = dict(ds[rank % len(ds)])
            if rank == 0:
                item["has_num"] = np.zeros_like(item["has_num"])
                if "surv_anc_pos" in item:
                    item["surv_anc_pos"] = np.zeros(0, dtype=np.int64)
                    item["surv_next_dt"] = np.zeros((0, surv_spec.n_targets), dtype=np.float16)
                    item["surv_c_days"] = np.zeros(0, dtype=np.float16)
                if "eq_anc_pos" in item:
                    item["eq_anc_pos"] = np.zeros(0, dtype=np.int64)
                    item["eq_target_code"] = np.zeros(0, dtype=np.int64)
                    item["eq_horizon_days"] = np.zeros(0, dtype=np.float32)
                    item["eq_y_occurs"] = np.zeros(0, dtype=np.float32)
                    item["eq_y_cens"] = np.zeros(0, dtype=np.float32)
            batch: PackedBatch = collate_packed([item], fixed_total_len=64)
            opt.zero_grad(set_to_none=True)
            loss, _ = ddp_model(batch)
            assert bool(torch.isfinite(loss).item())
            loss.backward()
            opt.step()

            # Step 2 (B4 test on UnifiedV2): rank 1 ACTUALLY produces NaN loss -> exact
            # engine/pretrain.py del loss + zero_sync.backward() flush on BOTH ranks ->
            # Step 3 succeeds without C++ reducer crash!
            if rec.name == "unified_v2":
                batch2 = collate_packed([ds[(rank + 1) % len(ds)]], fixed_total_len=64)
                opt.zero_grad(set_to_none=True)
                loss2, _ = ddp_model(batch2)
                if rank == 1:
                    loss2 = loss2 * float("nan")
                bad = 0.0 if bool(torch.isfinite(loss2).item()) else 1.0
                bad_t = torch.tensor(bad, dtype=torch.float32)
                dist.all_reduce(bad_t, op=dist.ReduceOp.SUM)
                assert float(bad_t.item()) > 0.0
                # Exact B4 zero-grad DDP reducer flush from engine/pretrain.py lines 413-423
                del loss2
                zero_flush = (
                    sum(
                        (p.sum() for p in base_model.parameters() if p.requires_grad),
                        torch.zeros(()),
                    )
                    * 0.0
                )
                zero_flush.backward()
                opt.zero_grad(set_to_none=True)

                # Step 3: Next real step must succeed cleanly with zero reducer error!
                batch3 = collate_packed([ds[(rank + 2) % len(ds)]], fixed_total_len=64)
                opt.zero_grad(set_to_none=True)
                loss3, _ = ddp_model(batch3)
                loss3.backward()
                opt.step()
    finally:
        dist.destroy_process_group()


def _ddp_worker_run_pretrain_e2e(
    rank: int, world_size: int, port: int, store_dir: str, out_dir: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        from apollo.core.specs import PretrainSpec
        from apollo.engine.ddp import DistContext
        from apollo.engine.pretrain import run_pretrain

        dctx = DistContext(
            rank=rank,
            local_rank=rank,
            world_size=world_size,
            device=torch.device("cpu"),
            distributed=True,
        )
        stores = {
            sp: TimelineStore(Path(store_dir), sp)  # type: ignore[arg-type]
            for sp in ("train", "tuning", "held_out")
        }
        rec = EveryQuery(size="tiny", compile_flex=False)
        spec = rec.build_model_spec(stores["train"].vocab_size)
        pt_spec = PretrainSpec(
            max_seq_len=32,
            pack_tokens=128,
            target_tokens=256,
            eval_every=2,
            val_batches=1,
            num_workers=0,
            compile_flex=False,
            seed=13,
        )
        run_pretrain(stores, spec, pt_spec, out_dir=Path(out_dir), ctx=dctx)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_b3_b4_real_multirank_gloo_ddp_all_7_recipes_and_nan_recovery(tmp_path: Path) -> None:
    """B3 & B4: Real WORLD_SIZE=2 gloo DDP passes all 7 recipes, empty branches & NaN skip flush."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=24, seed=4)
    ingest_omop(db_fp, tmp_path / "store")
    port = _find_free_port()
    mp.spawn(
        _ddp_worker_all_7_recipes_and_nan,
        args=(2, port, str(tmp_path / "store")),
        nprocs=2,
        join=True,
    )


def test_r3_real_multirank_gloo_ddp_run_pretrain_end_to_end(tmp_path: Path) -> None:
    """R3: Real WORLD_SIZE=2 gloo DDP calls engine/pretrain.py run_pretrain() end-to-end."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=32, seed=19)
    ingest_omop(db_fp, tmp_path / "store")
    out_dir = tmp_path / "ddp_pt"
    port = _find_free_port()
    mp.spawn(
        _ddp_worker_run_pretrain_e2e,
        args=(2, port, str(tmp_path / "store"), str(out_dir)),
        nprocs=2,
        join=True,
    )
    assert (out_dir / "best" / "model.safetensors").exists()
    assert (out_dir / "train_log.jsonl").exists()


def test_cli_end_to_end_omop_adapt_benchmark_export_and_vocab_aligner(tmp_path: Path) -> None:
    """CLI smoke tests (ingest-omop/pretrain/adapt --omop-db/benchmark/export) & VocabAligner."""
    db_site_a = build_synthetic_omop(tmp_path / "site_a.duckdb", n_subjects=40, seed=10)
    store_a = tmp_path / "store_a"

    # 1. CLI ingest-omop
    assert (
        cli_main(
            [
                "ingest-omop",
                "--db-path",
                str(db_site_a),
                "--out-dir",
                str(store_a),
            ]
        )
        == 0
    )

    # 2. CLI pretrain
    pt_out = tmp_path / "run" / "pretrain"
    assert (
        cli_main(
            [
                "pretrain",
                "--store-dir",
                str(store_a),
                "--out-dir",
                str(pt_out),
                "--recipe",
                "unified_v2",
                "--backbone",
                "causal_transformer",
                "--size",
                "tiny",
                "--max-seq-len",
                "64",
                "--pack-tokens",
                "256",
                "--target-tokens",
                "512",
                "--surv-code-targets",
                "6",
                "--surv-lab-targets",
                "2",
                "--eval-every",
                "4",
                "--val-batches",
                "1",
                "--num-workers",
                "0",
                "--no-compile",
            ]
        )
        == 0
    )
    ckpt_a = pt_out / "best"
    assert (ckpt_a / "model.safetensors").exists()

    # 3. CLI adapt using OMOP DuckDB cohort flags (--omop-db --target-cohort-id --outcome-cohort-id)
    ev_out = tmp_path / "run" / "eval" / "t2dm_mi"
    assert (
        cli_main(
            [
                "adapt",
                "--ckpt-dir",
                str(ckpt_a),
                "--store-dir",
                str(store_a),
                "--out-dir",
                str(ev_out),
                "--omop-db",
                str(db_site_a),
                "--target-cohort-id",
                "1",
                "--outcome-cohort-id",
                "2",
                "--tar-start-days",
                "1",
                "--tar-end-days",
                "1095",
                "--tar-days",
                "1095",
                "--horizons",
                "365,1095",
                "--task-type",
                "competing_risk",
                "--mode",
                "ep_probe",
                "--max-seq-len",
                "64",
                "--pack-tokens",
                "256",
                "--num-workers",
                "0",
                "--no-compile",
            ]
        )
        == 0
    )
    assert (ev_out / "ep_probe" / "summary.json").exists()

    # 4. CLI benchmark across two recipes using OMOP cohort flags
    bench_out = tmp_path / "run" / "bench"
    assert (
        cli_main(
            [
                "benchmark",
                "--store-dir",
                str(store_a),
                "--out-dir",
                str(bench_out),
                "--recipes",
                "unified_v2,clmbr_t",
                "--backbone",
                "causal_transformer",
                "--omop-db",
                str(db_site_a),
                "--target-cohort-id",
                "1",
                "--outcome-cohort-id",
                "2",
                "--tar-end-days",
                "1095",
                "--tar-days",
                "1095",
                "--horizons",
                "365,1095",
                "--task-type",
                "competing_risk",
                "--mode",
                "ep_probe",
                "--size",
                "tiny",
                "--max-seq-len",
                "64",
                "--pack-tokens",
                "256",
                "--target-tokens",
                "256",
                "--num-workers",
                "0",
                "--no-compile",
            ]
        )
        == 0
    )
    assert (bench_out / "benchmark_summary.json").exists()
    assert (bench_out / "benchmark_table.parquet").exists()

    # 5. CLI export (aggregates both eval and benchmark summaries with small-cell suppression)
    exp_out = tmp_path / "export"
    assert (
        cli_main(
            [
                "export",
                "--run-dir",
                str(tmp_path / "run"),
                "--out-dir",
                str(exp_out),
                "--min-cell-count",
                "5",
            ]
        )
        == 0
    )
    exp_payload = json.loads((exp_out / "aggregate_results.json").read_text())
    assert exp_payload["provenance"]["schema_version"] == 1
    assert len(exp_payload["summaries"]) >= 2

    # 6. Cross-site VocabAligner end-to-end adapt(): permute Site B vocab.parquet concept ordering!
    db_site_b = build_synthetic_omop(tmp_path / "site_b.duckdb", n_subjects=36, seed=99)
    ingest_omop(db_site_b, tmp_path / "store_b")
    vb_fp = tmp_path / "store_b" / "vocab.parquet"
    vb = pl.read_parquet(vb_fp)
    # Reverse non-special clinical code IDs in vocab.parquet and remap codes.npy consistently
    spec_rows = vb.filter(pl.col("code_id") < 4)
    clin_rows = vb.filter(pl.col("code_id") >= 4)
    old_ids = clin_rows["code_id"].to_list()
    new_ids = list(reversed(old_ids))
    perm = {o: n for o, n in zip(old_ids, new_ids, strict=True)}
    clin_re = clin_rows.with_columns(
        pl.Series("code_id", new_ids, dtype=vb.schema["code_id"])
    ).sort("code_id")
    pl.concat([spec_rows, clin_re]).write_parquet(vb_fp)
    for sp in ("train", "tuning", "held_out"):
        cfp = tmp_path / "store_b" / sp / "codes.npy"
        arr = np.load(cfp, allow_pickle=False)
        lut = np.arange(max(old_ids) + 1, dtype=np.int32)
        for o, n in perm.items():
            lut[o] = n
        np.save(cfp, lut[arr])

    stores_b_re = apollo.open_store(tmp_path / "store_b")
    coh_b = TaskCohort.from_omop_table(
        db_site_b,
        stores_b_re,
        target_cohort_id=1,
        outcome_cohort_id=2,
        tar_start_days=1,
        tar_end_days=1095,
        task_type="binary",
        require_time_at_risk=False,
        max_seq_len=64,
    )
    res_cross = apollo.adapt(
        ckpt_a,
        stores_b_re,
        coh_b,
        adapt_spec=AdaptSpec(
            task_type="binary",
            mode="ep_probe",
            max_seq_len=64,
            pack_tokens=256,
            probe_epochs=1,
            probe_max_steps=3,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "eval_cross_site",
    )
    assert "ep_probe" in res_cross
    assert np.isfinite(res_cross["ep_probe"]["held_out"]["brier"])
