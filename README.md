# OHDSI/Apollo v2

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

**Foundation models for longitudinal EHR data on OMOP CDM and MEDS.**

Apollo v2 is a ground-up Python rewrite of `OHDSI/Apollo` designed as a standalone peer to
[`OHDSI/Circepy`](https://github.com/OHDSI/Circepy) (cohorts) and
[`OHDSI/prognos`](https://github.com/OHDSI/prognos) (patient-level prediction).

## Architecture Highlights

- **Dual Native Ingest (OMOP CDM + MEDS):** Streams OMOP CDM 5.x databases (DuckDB, Parquet
  directories, or open DuckDB connections) or MEDS v0.3/v0.4 parquet shards directly into a
  single zero-copy memory-mapped binary CSR store (`TimelineStore v2`) — with zero
  `meds-torch-data` dependency, multi-observation-period CSR spans, structured visit spans,
  and compact `concept_ancestor` ontology tables.
- **Cross-Site Unit-Invariant Vocabulary & Tail-Refined Numerics:** Uses canonical
  `OMOP:<concept_id>` identity paired with train-only per-`(concept, unit)` robust median/IQR
  and 33-point tail-refined quantiles (`0.001..0.999`, immune to single-value data-entry
  outliers) so `mmol/L` and `mg/dL` never collide and checkpoints transfer cleanly across sites.
- **5 Orthogonal Protocols & Paper-Faithful Causal Model Zoo:** Decouples `TimelineView`,
  `Backbone`, `PretrainObjective`, `DownstreamAdapter`, and `Recipe` so **UnifiedV3**,
  **UnifiedV2**, **MOTOR**, **CEHR-GPT**, **EveryQuery**, **Delphi-2M**, **ETHOS/MEICAR**, and
  **CLMBR-T** run apples-to-apples via resumable `benchmark_recipes(...)` on identical patient
  timelines, splits, and evaluators.
- **Unified Architecture v3 (`UnifiedV3`):** Continuous-Time GatedDeltaNet-2 (`CT-GDN2` with
  `log1p(dt_min)` decay and zero simultaneous-panel erasure), all-layer `x0`-mixin + zero-init
  Pre-LM SwiGLU bridge (tied `lm_head` with activation-checkpointed chunked CE), Prefix-Exempt
  Time-ALiBi with chronic zero-slope heads, code-conditioned bilinear PLE+PLR with causal
  within-code `delta_z`, and optional OMOP `concept_ancestor` survival target rollup.
- **Clinical & Security Rigor:** Blanche et al. (2013) IPCW competing-risk evaluation, linear /
  geometric / empirical-quantile survival interval edges, exact closed-form cause-specific
  baseline-hazard recalibration, L2-SP / EMA / calibrated-early-stop fine-tuning, `hypothesis`
  causal-leakage fuzzing, zero-pickle `safetensors` + JSON checkpoints, air-gap friendly Docker
  packaging (`docker/Dockerfile.airgapped`), and aggregate-only exports with small-cell suppression.
- **Fast by Default:** Packed variable-length sequences (`flex_attention` / `cu_seqlens`, zero
  padding waste), FP32 master weights + `bf16` activation autocast, native `torchrun` DDP, and
  an isolated `apollo.bridge.prognos` estimator bridge.

## Quick Example

```python
import apollo

# 1. Ingest OMOP CDM (or MEDS via apollo.ingest_meds) into zero-copy TimelineStore v2
store = apollo.ingest_omop("data/omop.duckdb", out_dir="stores/my_store")

# 2. Pretrain Unified Architecture v3 (continuous-time generative + competing-risk survival)
ckpt = apollo.pretrain(
    store,
    recipe=apollo.recipes.UnifiedV3(size="100m"),
    pretrain_spec=apollo.PretrainSpec(max_seq_len=4096, pack_tokens=32768),
    out_dir="runs/v3_100m",
)

# 3. Adapt on OMOP competing-risk or MEDS binary cohorts
task = apollo.TaskCohort.from_omop_table(
    "data/omop.duckdb",
    store,
    target_cohort_id=1,
    outcome_cohort_id=2,
    tar_end_days=1825,
    task_type="competing_risk",
)
res = apollo.adapt(
    ckpt,
    store,
    task,
    adapt_spec=apollo.AdaptSpec(
        task_type="competing_risk",
        mode="both",
        readout="ep",
        ep_use_x0=True,
        surv_edge_spacing="geometric",
        recalibrate_baseline_hazard=True,
        calibrated_early_stop=True,
        l2_sp=0.1,
        ema_decay=0.995,
    ),
    out_dir="runs/eval/outcome",
)
```

## CLI Quick Reference

```bash
apollo ingest-omop --db-path omop.duckdb --out-dir stores/site_a
apollo pretrain --store-dir stores/site_a --out-dir runs/v3 --recipe unified_v3 --size 100m --max-seq-len 4096
apollo adapt --ckpt-dir runs/v3/best --store-dir stores/site_a --omop-db omop.duckdb \
  --target-cohort-id 1 --outcome-cohort-id 2 --task-type competing_risk --tar-end-days 1825 \
  --ep-use-x0 --surv-edge-spacing geometric --recalibrate-baseline-hazard \
  --calibrated-early-stop --l2-sp 0.1 --ema-decay 0.995 --out-dir runs/eval
apollo benchmark --store-dir stores/site_a --omop-db omop.duckdb \
  --target-cohort-id 1 --outcome-cohort-id 2 --recipes unified_v3,unified_v2,motor,clmbr_t \
  --out-dir runs/shootout
```

## Air-Gapped GPU Docker (Blackwell `sm_120` + Ada `sm_89`)

```bash
docker build -f docker/Dockerfile.airgapped -t apollo-v2:latest .
docker run --rm --gpus all --network none --ipc=host apollo-v2:latest pytest -q tests/gpu/
```

## Development

```bash
uv sync --group dev
uv run ruff format --check src tests
uv run ruff check src tests
uv run ty check
uv run lint-imports
uv run pytest
```
