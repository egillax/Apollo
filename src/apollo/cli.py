"""Command-line interface for OHDSI/Apollo v2."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Literal, cast

from apollo.core.errors import SpecError
from apollo.core.specs import (
    AdaptSpec,
    BackboneName,
    ExportSpec,
    PretrainSpec,
    SplitName,
    TaskType,
)
from apollo.data.builder import TimelineStoreBuilder
from apollo.data.cohorts import TaskCohort
from apollo.data.export_omop_parquet import (
    ExportBackend,
    export_omop_parquet,
    open_omop_connection,
)
from apollo.data.ingest_meds import ingest_meds
from apollo.data.ingest_omop import ingest_omop_duckdb
from apollo.data.store import TimelineStore
from apollo.recipes import RECIPE_REGISTRY, get_recipe
from apollo.workflows.api import adapt, export_study, open_store, pretrain
from apollo.workflows.benchmark import benchmark_recipes

_ADAPT_MODES = ("ep_probe", "linear_probe", "ft", "both", "zeroshot")


def _json_safe(obj: Any) -> Any:  # noqa: ANN401
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    return obj


def _resolve_cli_tar_days(args: argparse.Namespace) -> float:
    if args.tar_days is None:
        if args.omop_db is not None:
            return float(args.tar_end_days)
        return 1825.0
    tar = float(args.tar_days)
    if args.omop_db is not None and tar > float(args.tar_end_days):
        raise SpecError(
            f"--tar-days ({tar}) exceeds --tar-end-days ({args.tar_end_days}) for --omop-db; "
            "pass --tar-end-days >= --tar-days or omit --tar-days to inherit --tar-end-days"
        )
    return tar


def _resolve_readout_dims(args: argparse.Namespace) -> tuple[int, int, int]:
    is_num_v3 = args.readout == "numeric_ep_v3"
    is_struct = args.readout == "structured_ep"
    n_q = (16 if (is_num_v3 or is_struct) else 8) if args.n_queries is None else int(args.n_queries)
    d_q = 64 if args.attn_dq is None else int(args.attn_dq)
    default_dv = 32 if is_struct else (16 if is_num_v3 else 64)
    d_v = default_dv if args.attn_dv is None else int(args.attn_dv)
    return n_q, d_q, d_v


def _add_cohort_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--labels-dir", type=Path, default=None, help="MEDS labels directory")
    parser.add_argument("--followup-parquet", type=Path, default=None)
    parser.add_argument("--omop-db", type=Path, default=None, help="OMOP DuckDB database path")
    parser.add_argument("--target-cohort-id", type=int, default=None)
    parser.add_argument("--outcome-cohort-id", type=int, default=None)
    parser.add_argument("--cohort-table", type=str, default="cohort")
    parser.add_argument("--cohort-schema", type=str, default="main")
    parser.add_argument("--cdm-schema", type=str, default="main")
    parser.add_argument("--tar-start-days", type=int, default=1)
    parser.add_argument("--tar-end-days", type=int, default=365)


def _load_cli_cohort(
    args: argparse.Namespace, stores: dict[SplitName, TimelineStore]
) -> TaskCohort:
    limit_rows = int(getattr(args, "limit_rows", 0))
    if args.labels_dir is not None and args.omop_db is not None:
        raise SpecError("Specify either --labels-dir (MEDS) or --omop-db (OMOP), not both")
    if args.labels_dir is not None:
        return TaskCohort.from_meds(
            args.labels_dir,
            stores,
            task_type=cast(TaskType, args.task_type),
            followup_parquet=args.followup_parquet,
            max_seq_len=args.max_seq_len,
            limit_rows=limit_rows,
        )
    if args.omop_db is not None:
        if args.target_cohort_id is None or args.outcome_cohort_id is None:
            raise SpecError("--omop-db requires both --target-cohort-id and --outcome-cohort-id")
        return TaskCohort.from_omop_table(
            args.omop_db,
            stores,
            target_cohort_id=args.target_cohort_id,
            outcome_cohort_id=args.outcome_cohort_id,
            cohort_table=args.cohort_table,
            cohort_schema=args.cohort_schema,
            cdm_schema=args.cdm_schema,
            tar_start_days=args.tar_start_days,
            tar_end_days=args.tar_end_days,
            task_type=cast(TaskType, args.task_type),
            max_seq_len=args.max_seq_len,
            limit_rows=limit_rows,
        )
    raise SpecError("Provide either --labels-dir (MEDS) or --omop-db (OMOP cohort table)")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``apollo`` CLI argument parser."""
    ap = argparse.ArgumentParser(prog="apollo", description="OHDSI/Apollo v2 EHR Foundation Models")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_im = sub.add_parser("ingest-meds", help="Compile MEDS v0.3/v0.4 parquets to TimelineStore v2")
    p_im.add_argument("--meds-dir", type=Path, required=True)
    p_im.add_argument("--out-dir", type=Path, required=True)
    p_im.add_argument("--subject-splits", type=Path, default=None)
    p_im.add_argument(
        "--quantile-grid", choices=("tail_refined", "uniform21"), default="tail_refined"
    )

    p_io = sub.add_parser(
        "ingest-omop",
        help="Stream an OMOP CDM DuckDB database or Parquet directory directly to TimelineStore v2",
    )
    p_io.add_argument("--db-path", type=Path, required=True)
    p_io.add_argument("--out-dir", type=Path, required=True)
    p_io.add_argument("--cdm-schema", type=str, default="main")
    p_io.add_argument("--subject-splits", type=Path, default=None)
    p_io.add_argument(
        "--quantile-grid", choices=("tail_refined", "uniform21"), default="tail_refined"
    )
    p_io.add_argument("--threads", type=int, default=0)
    p_io.add_argument("--memory-limit", type=str, default=None)
    p_io.add_argument("--temp-dir", type=Path, default=None)
    p_io.add_argument(
        "--shift-billing-to-visit-end",
        "--shift-discharge-conditions",
        dest="shift_billing_to_visit_end",
        action="store_true",
        help=(
            "Shift OMOP billing/discharge records (type_concept_id in 32821/32823/32824) "
            "stamped at visit_start_datetime to visit_end_datetime across all clinical "
            "event tables (prevents discharge-billing leakage without moving clinical findings)"
        ),
    )

    p_eo = sub.add_parser(
        "export-omop-parquet",
        help="Stream minimal OMOP CDM tables from Databricks/ADBC/DuckDB to a Parquet directory",
    )
    p_eo.add_argument(
        "--backend",
        choices=("databricks", "postgresql", "snowflake", "adbc", "duckdb"),
        required=True,
    )
    p_eo.add_argument("--out-dir", type=Path, required=True)
    p_eo.add_argument("--cdm-schema", type=str, default="main")
    p_eo.add_argument("--vocab-schema", type=str, default=None)
    p_eo.add_argument("--db-path", type=Path, default=None, help="DuckDB path (backend=duckdb)")
    p_eo.add_argument("--uri", type=str, default=None, help="Connection URI (or APOLLO_DB_URI)")
    p_eo.add_argument("--server-hostname", type=str, default=None, help="Databricks hostname")
    p_eo.add_argument("--http-path", type=str, default=None, help="Databricks SQL warehouse path")
    p_eo.add_argument("--adbc-driver", type=str, default=None, help="ADBC driver name/path")
    p_eo.add_argument("--tables", type=str, default="", help="Optional comma-separated table list")
    p_eo.add_argument("--person-buckets", type=int, default=1)
    p_eo.add_argument("--batch-rows", type=int, default=500_000)
    p_eo.add_argument("--rows-per-file", type=int, default=5_000_000)
    p_eo.add_argument("--overwrite", action="store_true")

    p_pt = sub.add_parser("pretrain", help="Pretrain a foundation model (supports torchrun DDP)")
    p_pt.add_argument("--store-dir", type=Path, required=True)
    p_pt.add_argument("--out-dir", type=Path, required=True)
    p_pt.add_argument("--recipe", choices=tuple(sorted(RECIPE_REGISTRY)), default="unified_v2")
    p_pt.add_argument("--size", choices=("tiny", "35m", "100m", "300m"), default="100m")
    p_pt.add_argument("--backbone", choices=("hybrid_gdn2", "causal_transformer"), default=None)
    p_pt.add_argument("--v3-all", action="store_true")
    p_pt.add_argument("--ct-gdn2", action="store_true")
    p_pt.add_argument("--gdn-expand-v", type=float, default=None)
    p_pt.add_argument("--deep-x0-bridge", action="store_true")
    p_pt.add_argument("--prefix-exempt-alibi", action="store_true")
    p_pt.add_argument("--obj-num-v3", action="store_true")
    p_pt.add_argument("--surv-rollup-ontology", action="store_true")
    p_pt.add_argument("--query-surv", action="store_true")
    p_pt.add_argument("--no-open-vocab-tail", action="store_true")
    p_pt.add_argument("--open-vocab-weight", type=float, default=None)
    p_pt.add_argument("--no-deep-x0-bridge", action="store_true")
    p_pt.add_argument("--no-lm-bridge", action="store_true")
    p_pt.add_argument("--no-ada-rmsnorm", action="store_true")
    p_pt.add_argument("--no-resformer", action="store_true")
    p_pt.add_argument("--num-kv-heads", type=int, default=None)
    p_pt.add_argument("--full-attn-every", type=int, default=None)
    p_pt.add_argument("--swa-window", type=int, default=None)
    p_pt.add_argument("--age-rope", action="store_true")
    p_pt.add_argument("--time-rope-min", action="store_true")
    p_pt.add_argument("--val-head-target", choices=("asinh_z", "quantile"), default=None)
    p_pt.add_argument("--num-hl-bins", type=int, default=None)
    p_pt.add_argument("--val-loss-weight", type=float, default=None)
    p_pt.add_argument("--val-dt0-weight", type=float, default=None)
    p_pt.add_argument("--dt-loss-weight", type=float, default=None)
    p_pt.add_argument("--snapshot-tokens", type=str, default="")
    p_pt.add_argument("--target-tokens", type=int, default=1_200_000_000)
    p_pt.add_argument("--max-seq-len", type=int, default=2048)
    p_pt.add_argument("--pack-tokens", type=int, default=32768)
    p_pt.add_argument("--lr", type=float, default=None)
    p_pt.add_argument("--min-lr-ratio", type=float, default=0.1)
    p_pt.add_argument("--weight-decay", type=float, default=None)
    p_pt.add_argument("--adam-beta2", type=float, default=None)
    p_pt.add_argument("--warmup-steps", type=int, default=1000)
    p_pt.add_argument("--eval-every", type=int, default=2000)
    p_pt.add_argument("--val-batches", type=int, default=80)
    p_pt.add_argument("--surv-code-targets", type=int, default=None)
    p_pt.add_argument("--surv-lab-targets", type=int, default=128)
    p_pt.add_argument("--surv-rank", type=int, default=None)
    p_pt.add_argument("--surv-max-anchors-pack", type=int, default=None)
    p_pt.add_argument("--surv-max-anchors-per-doc", type=int, default=None)
    p_pt.add_argument("--num-workers", type=int, default=6)
    p_pt.add_argument("--no-compile", action="store_true")
    p_pt.add_argument("--seed", type=int, default=1)

    p_ad = sub.add_parser(
        "adapt", help="Run zero-shot, frozen probe (EP/linear), and/or warm-started LLRD FT"
    )
    p_ad.add_argument("--ckpt-dir", type=Path, required=True)
    p_ad.add_argument("--store-dir", type=Path, required=True)
    _add_cohort_args(p_ad)
    p_ad.add_argument("--out-dir", type=Path, required=True)
    p_ad.add_argument("--task-type", choices=("binary", "competing_risk"), default="binary")
    p_ad.add_argument("--mode", choices=_ADAPT_MODES, default="both")
    p_ad.add_argument(
        "--readout",
        choices=(
            "ep",
            "structured_ep",
            "prompt_probe",
            "numeric_ep_v3",
            "linear",
            "canonical_linear",
        ),
        default="ep",
    )
    p_ad.add_argument("--n-queries", type=int, default=None)
    p_ad.add_argument("--attn-dq", type=int, default=None)
    p_ad.add_argument("--attn-dv", type=int, default=None)
    p_ad.add_argument("--structured-head-hidden-dim", type=int, default=64)
    p_ad.add_argument("--structured-hlast-skip", action="store_true")
    p_ad.add_argument("--prompt-n-queries", type=int, default=1)
    p_ad.add_argument("--ep-use-x0", action="store_true")
    p_ad.add_argument("--no-warmstart-ep", action="store_true")
    p_ad.add_argument("--warmstart-pool-lr-mult", type=float, default=0.1)
    p_ad.add_argument("--warmstart-head-warmup-frac", type=float, default=0.15)
    p_ad.add_argument("--probe-patience", type=int, default=None)
    p_ad.add_argument("--probe-evals-per-epoch", type=int, default=2)
    p_ad.add_argument("--probe-max-steps", type=int, default=5000)
    p_ad.add_argument("--ft-max-steps", type=int, default=8000)
    p_ad.add_argument("--target-steps-per-epoch", type=int, default=600)
    p_ad.add_argument("--lr-probe", type=float, default=1e-3)
    p_ad.add_argument("--lr-backbone", type=float, default=1e-5)
    p_ad.add_argument("--lr-head", type=float, default=1e-5)
    p_ad.add_argument("--lr-attn", type=float, default=None)
    p_ad.add_argument("--llrd", type=float, default=0.90)
    p_ad.add_argument("--ft-epochs", type=int, default=2)
    p_ad.add_argument("--ft-max-epochs", type=int, default=3)
    p_ad.add_argument("--calibrated-early-stop", action="store_true")
    p_ad.add_argument("--l2-sp", type=float, default=0.0)
    p_ad.add_argument("--l2-sp-head", type=float, default=None)
    p_ad.add_argument("--ema-decay", type=float, default=0.0)
    p_ad.add_argument("--post-warmup-ema", action="store_true")
    p_ad.add_argument("--lr-plr", type=float, default=0.0)
    p_ad.add_argument("--ft-backbone-dropout", type=float, default=0.0)
    p_ad.add_argument("--evals-per-epoch", type=int, default=0)
    p_ad.add_argument("--min-batch-patients", type=int, default=0)
    p_ad.add_argument("--cause1-balance", action="store_true")
    p_ad.add_argument(
        "--surv-edge-spacing", choices=("linear", "geometric", "quantile"), default="linear"
    )
    p_ad.add_argument("--recalibrate-baseline-hazard", action="store_true")
    p_ad.add_argument(
        "--zeroshot-target-codes",
        type=str,
        default="",
        help=(
            "Comma-separated targets: OMOP concept IDs, canonical keys (use 'omop:<id>' or "
            "'id:<id>' if a key contains commas), or internal vocab IDs, with optional lab-tail "
            "suffix (':crit_low', ':low', ':high', ':crit_high')"
        ),
    )
    p_ad.add_argument(
        "--zeroshot-method",
        choices=("auto", "survival", "rollout_rb", "rollout_mc"),
        default="auto",
    )
    p_ad.add_argument("--zeroshot-n-rollouts", type=int, default=16)
    p_ad.add_argument("--zeroshot-max-new-tokens", type=int, default=256)
    p_ad.add_argument("--max-seq-len", type=int, default=4096)
    p_ad.add_argument("--pack-tokens", type=int, default=49152)
    p_ad.add_argument("--tar-days", type=float, default=None)
    p_ad.add_argument("--horizons", type=str, default="")
    p_ad.add_argument("--limit-rows", type=int, default=0)
    p_ad.add_argument("--num-workers", type=int, default=4)
    p_ad.add_argument("--no-compile", action="store_true")
    p_ad.add_argument("--seed", type=int, default=1)

    p_ex = sub.add_parser(
        "export", help="Write aggregate-only study export with small-cell suppression"
    )
    p_ex.add_argument("--run-dir", type=Path, required=True)
    p_ex.add_argument("--out-dir", type=Path, required=True)
    p_ex.add_argument("--min-cell-count", type=int, default=5)
    p_ex.add_argument("--no-calibration-bins", action="store_true")

    p_bm = sub.add_parser(
        "benchmark", help="Run an apples-to-apples multi-recipe shootout benchmark"
    )
    p_bm.add_argument("--store-dir", type=Path, required=True)
    _add_cohort_args(p_bm)
    p_bm.add_argument("--out-dir", type=Path, required=True)
    p_bm.add_argument("--recipes", type=str, default="unified_v3,unified_v2,clmbr_t,motor")
    p_bm.add_argument("--size", choices=("tiny", "35m", "100m", "300m"), default="tiny")
    p_bm.add_argument("--backbone", choices=("hybrid_gdn2", "causal_transformer"), default=None)
    p_bm.add_argument("--task-type", choices=("binary", "competing_risk"), default="binary")
    p_bm.add_argument("--mode", choices=_ADAPT_MODES, default="ep_probe")
    p_bm.add_argument(
        "--readout",
        choices=(
            "ep",
            "structured_ep",
            "prompt_probe",
            "numeric_ep_v3",
            "linear",
            "canonical_linear",
        ),
        default="ep",
    )
    p_bm.add_argument("--n-queries", type=int, default=None)
    p_bm.add_argument("--attn-dq", type=int, default=None)
    p_bm.add_argument("--attn-dv", type=int, default=None)
    p_bm.add_argument("--structured-head-hidden-dim", type=int, default=64)
    p_bm.add_argument("--structured-hlast-skip", action="store_true")
    p_bm.add_argument("--prompt-n-queries", type=int, default=1)
    p_bm.add_argument("--ep-use-x0", action="store_true")
    p_bm.add_argument("--no-warmstart-ep", action="store_true")
    p_bm.add_argument("--warmstart-pool-lr-mult", type=float, default=0.1)
    p_bm.add_argument("--warmstart-head-warmup-frac", type=float, default=0.15)
    p_bm.add_argument("--probe-patience", type=int, default=None)
    p_bm.add_argument("--probe-evals-per-epoch", type=int, default=2)
    p_bm.add_argument("--probe-max-steps", type=int, default=5000)
    p_bm.add_argument("--ft-max-steps", type=int, default=8000)
    p_bm.add_argument("--target-steps-per-epoch", type=int, default=600)
    p_bm.add_argument("--lr-probe", type=float, default=1e-3)
    p_bm.add_argument("--lr-backbone", type=float, default=1e-5)
    p_bm.add_argument("--lr-head", type=float, default=1e-5)
    p_bm.add_argument("--lr-attn", type=float, default=None)
    p_bm.add_argument("--llrd", type=float, default=0.90)
    p_bm.add_argument("--ft-epochs", type=int, default=2)
    p_bm.add_argument("--ft-max-epochs", type=int, default=3)
    p_bm.add_argument("--calibrated-early-stop", action="store_true")
    p_bm.add_argument("--l2-sp", type=float, default=0.0)
    p_bm.add_argument("--l2-sp-head", type=float, default=None)
    p_bm.add_argument("--ema-decay", type=float, default=0.0)
    p_bm.add_argument("--post-warmup-ema", action="store_true")
    p_bm.add_argument("--lr-plr", type=float, default=0.0)
    p_bm.add_argument("--ft-backbone-dropout", type=float, default=0.0)
    p_bm.add_argument("--evals-per-epoch", type=int, default=0)
    p_bm.add_argument("--min-batch-patients", type=int, default=0)
    p_bm.add_argument("--cause1-balance", action="store_true")
    p_bm.add_argument(
        "--surv-edge-spacing", choices=("linear", "geometric", "quantile"), default="linear"
    )
    p_bm.add_argument("--recalibrate-baseline-hazard", action="store_true")
    p_bm.add_argument("--zeroshot-target-codes", type=str, default="")
    p_bm.add_argument(
        "--zeroshot-method",
        choices=("auto", "survival", "rollout_rb", "rollout_mc"),
        default="auto",
    )
    p_bm.add_argument("--zeroshot-n-rollouts", type=int, default=16)
    p_bm.add_argument("--zeroshot-max-new-tokens", type=int, default=256)
    p_bm.add_argument("--no-resume", action="store_true")
    p_bm.add_argument("--target-tokens", type=int, default=10_000_000)
    p_bm.add_argument("--max-seq-len", type=int, default=512)
    p_bm.add_argument("--pack-tokens", type=int, default=4096)
    p_bm.add_argument("--lr", type=float, default=None)
    p_bm.add_argument("--min-lr-ratio", type=float, default=0.1)
    p_bm.add_argument("--weight-decay", type=float, default=None)
    p_bm.add_argument("--adam-beta2", type=float, default=None)
    p_bm.add_argument("--warmup-steps", type=int, default=1000)
    p_bm.add_argument("--surv-code-targets", type=int, default=None)
    p_bm.add_argument("--surv-rank", type=int, default=None)
    p_bm.add_argument("--surv-max-anchors-pack", type=int, default=None)
    p_bm.add_argument("--tar-days", type=float, default=None)
    p_bm.add_argument("--horizons", type=str, default="")
    p_bm.add_argument("--num-workers", type=int, default=2)
    p_bm.add_argument("--no-compile", action="store_true")
    p_bm.add_argument("--seed", type=int, default=1)
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    if args.cmd == "ingest-meds":
        cfg = TimelineStoreBuilder(
            quantile_grid=cast(Literal["tail_refined", "uniform21"], args.quantile_grid)
        )
        stores = ingest_meds(
            args.meds_dir,
            args.out_dir,
            builder_config=cfg,
            subject_splits_path=args.subject_splits,
        )
        print(
            json.dumps(
                {
                    sp: {"n_subjects": st.n_subjects, "n_events": st.n_events}
                    for sp, st in stores.items()
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "export-omop-parquet":
        backend = cast(ExportBackend, args.backend)
        con = open_omop_connection(
            backend,
            uri=args.uri,
            server_hostname=args.server_hostname,
            http_path=args.http_path,
            adbc_driver=args.adbc_driver,
            db_path=args.db_path,
        )
        tbl_list = [t.strip() for t in args.tables.split(",") if t.strip()] if args.tables else None
        dialect = "databricks" if backend == "databricks" else "standard"
        try:
            manifest_fp = export_omop_parquet(
                con,
                args.out_dir,
                cdm_schema=args.cdm_schema,
                vocab_schema=args.vocab_schema,
                dialect=dialect,
                tables=tbl_list,
                person_buckets=int(args.person_buckets),
                batch_rows=int(args.batch_rows),
                rows_per_file=int(args.rows_per_file),
                overwrite=bool(args.overwrite),
            )
        finally:
            try:
                con.close()
            except Exception:
                pass
        print(f"Exported OMOP Parquet directory (manifest: {manifest_fp})")
        return 0

    if args.cmd == "ingest-omop":
        cfg = TimelineStoreBuilder(
            quantile_grid=cast(Literal["tail_refined", "uniform21"], args.quantile_grid)
        )
        stores = ingest_omop_duckdb(
            args.db_path,
            args.out_dir,
            cdm_schema=args.cdm_schema,
            builder_config=cfg,
            subject_splits_path=args.subject_splits,
            threads=args.threads,
            memory_limit=args.memory_limit,
            temp_dir=args.temp_dir,
            shift_billing_to_visit_end=bool(args.shift_billing_to_visit_end),
        )
        print(
            json.dumps(
                {
                    sp: {"n_subjects": st.n_subjects, "n_events": st.n_events}
                    for sp, st in stores.items()
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "pretrain":
        rec_kw: dict[str, object] = {
            "size": cast(Literal["tiny", "35m", "100m", "300m"], args.size),
            "compile_flex": not args.no_compile,
        }
        if args.backbone is not None:
            rec_kw["backbone"] = cast(BackboneName, args.backbone)
        v3_flags_used = any(
            [
                args.v3_all,
                args.ct_gdn2,
                args.gdn_expand_v is not None,
                args.deep_x0_bridge,
                args.prefix_exempt_alibi,
                args.obj_num_v3,
                args.surv_rollup_ontology,
            ]
        )
        if v3_flags_used and args.recipe not in ("unified_v2", "unified_v3", "unified_v4"):
            raise SpecError(
                f"v3 architecture flags (--v3-all/--ct-gdn2/--gdn-expand-v/--deep-x0-bridge/"
                f"--prefix-exempt-alibi/--obj-num-v3/--surv-rollup-ontology) are only supported "
                f"for 'unified_v2', 'unified_v3', and 'unified_v4', got --recipe {args.recipe!r}"
            )
        if args.query_surv and args.recipe not in ("unified_v2", "unified_v3", "unified_v4"):
            raise SpecError(
                f"--query-surv is only supported for unified_v2/v3/v4, got --recipe {args.recipe!r}"
            )
        if args.recipe in ("unified_v2", "unified_v3", "unified_v4"):
            if args.v3_all:
                rec_kw.update(
                    {
                        "use_ct_gdn2": True,
                        "use_deep_x0_bridge": True,
                        "use_prefix_exempt_alibi": True,
                        "use_obj_num_v3": True,
                        "surv_rollup_ontology": True,
                        "untie_lm_head": False,
                        "gdn_expand_v": 2.0
                        if args.gdn_expand_v is None
                        else float(args.gdn_expand_v),
                    }
                )
            else:
                if args.ct_gdn2:
                    rec_kw["use_ct_gdn2"] = True
                if args.gdn_expand_v is not None:
                    rec_kw["gdn_expand_v"] = float(args.gdn_expand_v)
                if args.deep_x0_bridge:
                    rec_kw["use_deep_x0_bridge"] = True
                    rec_kw["untie_lm_head"] = False
                if args.prefix_exempt_alibi:
                    rec_kw["use_prefix_exempt_alibi"] = True
                if args.obj_num_v3:
                    rec_kw["use_obj_num_v3"] = True
            if args.surv_rollup_ontology:
                rec_kw["surv_rollup_ontology"] = True
            if args.no_deep_x0_bridge:
                rec_kw["use_deep_x0_bridge"] = False
            if args.recipe == "unified_v4" or args.query_surv:
                if args.no_open_vocab_tail:
                    rec_kw["surv_open_vocab"] = False
                if args.open_vocab_weight is not None:
                    rec_kw["query_surv_open_vocab_weight"] = float(args.open_vocab_weight)
                if args.no_lm_bridge:
                    rec_kw["use_lm_bridge"] = False
                if args.no_ada_rmsnorm:
                    rec_kw["use_ada_rmsnorm"] = False
                if args.no_resformer:
                    rec_kw["use_resformer"] = False
                if args.num_kv_heads is not None:
                    rec_kw["num_kv_heads"] = int(args.num_kv_heads)
                if args.full_attn_every is not None:
                    rec_kw["full_attn_every"] = int(args.full_attn_every)
                if args.swa_window is not None:
                    rec_kw["swa_window"] = int(args.swa_window)
                if args.age_rope:
                    rec_kw["use_age_rope"] = True
                if args.time_rope_min:
                    rec_kw["use_time_rope_min"] = True
                if args.val_head_target is not None:
                    rec_kw["val_head_target"] = cast(
                        Literal["asinh_z", "quantile"], args.val_head_target
                    )
                if args.num_hl_bins is not None:
                    rec_kw["num_hl_bins"] = int(args.num_hl_bins)
                if args.val_loss_weight is not None:
                    rec_kw["val_loss_weight"] = float(args.val_loss_weight)
                if args.val_dt0_weight is not None:
                    rec_kw["val_dt0_weight"] = float(args.val_dt0_weight)
                if args.dt_loss_weight is not None:
                    rec_kw["dt_loss_weight"] = float(args.dt_loss_weight)
        if args.surv_rank is not None:
            if args.recipe != "motor":
                raise SpecError(
                    f"--surv-rank is only supported for --recipe 'motor', got {args.recipe!r}"
                )
            rec_kw["surv_rank"] = int(args.surv_rank)
        if args.query_surv and args.recipe != "unified_v4":
            recipe = get_recipe("unified_v4", **rec_kw)
        else:
            recipe = get_recipe(args.recipe, **rec_kw)
        snap_toks = (
            tuple(int(x.strip()) for x in args.snapshot_tokens.split(",") if x.strip())
            if args.snapshot_tokens
            else ()
        )
        pt_spec = PretrainSpec(
            max_seq_len=args.max_seq_len,
            pack_tokens=args.pack_tokens,
            target_tokens=args.target_tokens,
            lr=args.lr,
            min_lr_ratio=args.min_lr_ratio,
            weight_decay=args.weight_decay,
            adam_beta2=args.adam_beta2,
            warmup_steps=args.warmup_steps,
            eval_every=args.eval_every,
            val_batches=args.val_batches,
            surv_code_targets=args.surv_code_targets,
            surv_lab_targets=args.surv_lab_targets,
            surv_max_anchors_pack=args.surv_max_anchors_pack,
            surv_max_anchors_per_doc=args.surv_max_anchors_per_doc,
            snapshot_tokens=snap_toks,
            num_workers=args.num_workers,
            compile_flex=not args.no_compile,
            seed=args.seed,
        )
        best = pretrain(args.store_dir, recipe=recipe, pretrain_spec=pt_spec, out_dir=args.out_dir)
        print(f"Best checkpoint saved to {best}")
        return 0

    if args.cmd == "adapt":
        tar_days = _resolve_cli_tar_days(args)
        n_q, d_q, d_v = _resolve_readout_dims(args)
        stores = open_store(args.store_dir)
        cohort = _load_cli_cohort(args, stores)
        horizons = (
            tuple(float(x.strip()) for x in args.horizons.split(",") if x.strip())
            if args.horizons
            else ()
        )
        zs_codes: tuple[int | str, ...] = (
            tuple(x.strip() for x in args.zeroshot_target_codes.split(",") if x.strip())
            if args.zeroshot_target_codes
            else ()
        )
        ad_spec = AdaptSpec(
            task_type=cast(TaskType, args.task_type),
            mode=cast(Literal["ep_probe", "linear_probe", "ft", "both", "zeroshot"], args.mode),
            readout=cast(
                Literal[
                    "ep",
                    "structured_ep",
                    "prompt_probe",
                    "numeric_ep_v3",
                    "linear",
                    "canonical_linear",
                ],
                args.readout,
            ),
            n_queries=n_q,
            attn_dq=d_q,
            attn_dv=d_v,
            structured_head_hidden_dim=int(args.structured_head_hidden_dim),
            structured_hlast_skip=bool(args.structured_hlast_skip),
            prompt_n_queries=int(args.prompt_n_queries),
            ep_use_x0=bool(args.ep_use_x0),
            warmstart_ep=not bool(args.no_warmstart_ep),
            warmstart_pool_lr_mult=float(args.warmstart_pool_lr_mult),
            warmstart_head_warmup_frac=float(args.warmstart_head_warmup_frac),
            probe_patience=(None if args.probe_patience is None else int(args.probe_patience)),
            probe_evals_per_epoch=int(args.probe_evals_per_epoch),
            probe_max_steps=int(args.probe_max_steps),
            ft_max_steps=int(args.ft_max_steps),
            target_steps_per_epoch=int(args.target_steps_per_epoch),
            lr_probe=float(args.lr_probe),
            lr_backbone=float(args.lr_backbone),
            lr_head=float(args.lr_head),
            lr_attn=(None if args.lr_attn is None else float(args.lr_attn)),
            llrd=float(args.llrd),
            ft_epochs=int(args.ft_epochs),
            ft_max_epochs=int(args.ft_max_epochs),
            calibrated_early_stop=bool(args.calibrated_early_stop),
            l2_sp=float(args.l2_sp),
            l2_sp_head=(None if args.l2_sp_head is None else float(args.l2_sp_head)),
            ema_decay=float(args.ema_decay),
            post_warmup_ema=bool(args.post_warmup_ema),
            lr_plr=float(args.lr_plr),
            ft_backbone_dropout=float(args.ft_backbone_dropout),
            evals_per_epoch=int(args.evals_per_epoch),
            min_batch_patients=int(args.min_batch_patients),
            cause1_balance=bool(args.cause1_balance),
            surv_edge_spacing=cast(
                Literal["linear", "geometric", "quantile"], args.surv_edge_spacing
            ),
            recalibrate_baseline_hazard=bool(args.recalibrate_baseline_hazard),
            zeroshot_target_codes=zs_codes,
            zeroshot_method=cast(
                Literal["auto", "survival", "rollout_rb", "rollout_mc"], args.zeroshot_method
            ),
            zeroshot_n_rollouts=int(args.zeroshot_n_rollouts),
            zeroshot_max_new_tokens=int(args.zeroshot_max_new_tokens),
            max_seq_len=args.max_seq_len,
            pack_tokens=args.pack_tokens,
            tar_days=tar_days,
            horizons_days=horizons,
            num_workers=args.num_workers,
            compile_flex=not args.no_compile,
            seed=args.seed,
        )
        res = adapt(args.ckpt_dir, stores, cohort, adapt_spec=ad_spec, out_dir=args.out_dir)
        print(
            json.dumps(
                _json_safe({k: v.get("held_out", {}) for k, v in res.items()}),
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    if args.cmd == "export":
        out_fp = export_study(
            args.run_dir,
            args.out_dir,
            spec=ExportSpec(
                min_cell_count=args.min_cell_count,
                include_calibration_bins=not args.no_calibration_bins,
            ),
        )
        print(f"Exported aggregate study to {out_fp}")
        return 0

    if args.cmd == "benchmark":
        tar_days = _resolve_cli_tar_days(args)
        n_q, d_q, d_v = _resolve_readout_dims(args)
        stores = open_store(args.store_dir)
        cohort = _load_cli_cohort(args, stores)
        rec_kw: dict[str, object] = {
            "size": cast(Literal["tiny", "35m", "100m", "300m"], args.size),
            "compile_flex": not args.no_compile,
        }
        if args.backbone is not None:
            rec_kw["backbone"] = cast(BackboneName, args.backbone)
        rec_names = [r.strip() for r in args.recipes.split(",") if r.strip()]
        if args.surv_rank is not None and "motor" not in rec_names:
            raise SpecError(f"--surv-rank requires 'motor' in --recipes, got {args.recipes!r}")
        rec_list = []
        for r_name in rec_names:
            r_kw = dict(rec_kw)
            if args.surv_rank is not None and r_name == "motor":
                r_kw["surv_rank"] = int(args.surv_rank)
            rec_list.append(get_recipe(r_name, **r_kw))  # type: ignore[arg-type]
        horizons = (
            tuple(float(x.strip()) for x in args.horizons.split(",") if x.strip())
            if args.horizons
            else ()
        )
        pt_spec = PretrainSpec(
            max_seq_len=args.max_seq_len,
            pack_tokens=args.pack_tokens,
            target_tokens=args.target_tokens,
            lr=args.lr,
            min_lr_ratio=args.min_lr_ratio,
            weight_decay=args.weight_decay,
            adam_beta2=args.adam_beta2,
            warmup_steps=args.warmup_steps,
            surv_code_targets=args.surv_code_targets,
            surv_max_anchors_pack=args.surv_max_anchors_pack,
            num_workers=args.num_workers,
            compile_flex=not args.no_compile,
            seed=args.seed,
        )
        zs_codes_bm: tuple[int | str, ...] = (
            tuple(x.strip() for x in args.zeroshot_target_codes.split(",") if x.strip())
            if args.zeroshot_target_codes
            else ()
        )
        ad_spec = AdaptSpec(
            task_type=cast(TaskType, args.task_type),
            mode=cast(Literal["ep_probe", "linear_probe", "ft", "both", "zeroshot"], args.mode),
            readout=cast(
                Literal[
                    "ep",
                    "structured_ep",
                    "prompt_probe",
                    "numeric_ep_v3",
                    "linear",
                    "canonical_linear",
                ],
                args.readout,
            ),
            n_queries=n_q,
            attn_dq=d_q,
            attn_dv=d_v,
            structured_head_hidden_dim=int(args.structured_head_hidden_dim),
            structured_hlast_skip=bool(args.structured_hlast_skip),
            prompt_n_queries=int(args.prompt_n_queries),
            ep_use_x0=bool(args.ep_use_x0),
            warmstart_ep=not bool(args.no_warmstart_ep),
            warmstart_pool_lr_mult=float(args.warmstart_pool_lr_mult),
            warmstart_head_warmup_frac=float(args.warmstart_head_warmup_frac),
            probe_patience=(None if args.probe_patience is None else int(args.probe_patience)),
            probe_evals_per_epoch=int(args.probe_evals_per_epoch),
            probe_max_steps=int(args.probe_max_steps),
            ft_max_steps=int(args.ft_max_steps),
            target_steps_per_epoch=int(args.target_steps_per_epoch),
            lr_probe=float(args.lr_probe),
            lr_backbone=float(args.lr_backbone),
            lr_head=float(args.lr_head),
            lr_attn=(None if args.lr_attn is None else float(args.lr_attn)),
            llrd=float(args.llrd),
            ft_epochs=int(args.ft_epochs),
            ft_max_epochs=int(args.ft_max_epochs),
            calibrated_early_stop=bool(args.calibrated_early_stop),
            l2_sp=float(args.l2_sp),
            l2_sp_head=(None if args.l2_sp_head is None else float(args.l2_sp_head)),
            ema_decay=float(args.ema_decay),
            post_warmup_ema=bool(args.post_warmup_ema),
            lr_plr=float(args.lr_plr),
            ft_backbone_dropout=float(args.ft_backbone_dropout),
            evals_per_epoch=int(args.evals_per_epoch),
            min_batch_patients=int(args.min_batch_patients),
            cause1_balance=bool(args.cause1_balance),
            surv_edge_spacing=cast(
                Literal["linear", "geometric", "quantile"], args.surv_edge_spacing
            ),
            recalibrate_baseline_hazard=bool(args.recalibrate_baseline_hazard),
            zeroshot_target_codes=zs_codes_bm,
            zeroshot_method=cast(
                Literal["auto", "survival", "rollout_rb", "rollout_mc"], args.zeroshot_method
            ),
            zeroshot_n_rollouts=int(args.zeroshot_n_rollouts),
            zeroshot_max_new_tokens=int(args.zeroshot_max_new_tokens),
            max_seq_len=args.max_seq_len,
            pack_tokens=args.pack_tokens,
            tar_days=tar_days,
            horizons_days=horizons,
            num_workers=args.num_workers,
            compile_flex=not args.no_compile,
            seed=args.seed,
        )
        summary = benchmark_recipes(
            stores,
            cohort,
            rec_list,
            pretrain_spec=pt_spec,
            adapt_spec=ad_spec,
            out_dir=args.out_dir,
            resume=not args.no_resume,
        )
        print(json.dumps(summary["rows"], indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
