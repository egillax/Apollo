from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from apollo.core.specs import BOS_ID, MOTOR_DEFAULT_EDGES_DAYS, SEC_PER_DAY
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.data.store import build_survival_target_spec
from apollo.modeling.io import load_checkpoint, save_checkpoint
from apollo.modeling.objectives.motor import MotorFoundationModel, MotorSurvivalHead
from apollo.modeling.packing import collate_packed
from apollo.modeling.views.motor import rollup_future_events_with_ontology
from apollo.recipes.motor import MOTOR


def test_motor_loss_matches_upstream_femr_survival_equation() -> None:
    """Exact numerical parity with FEMR transformer.py SurvivalTask lines 370-406."""
    torch.manual_seed(7)
    edges = (0.0, 1.0, 7.0, 30.0, 365.0)
    head = MotorSurvivalHead(hidden_size=32, n_targets=3, edges_days=edges, dim=16)

    h = torch.randn(1, 8, 32)
    anc_idx = torch.tensor([2, 5], dtype=torch.long)
    c_days = torch.tensor([100.0, 10.0], dtype=torch.float16)
    next_dt = torch.tensor([[5.0, 2000.0, 25.0], [2.0, 2000.0, 2000.0]], dtype=torch.float16)

    batch = collate_packed(
        [
            {
                "code": np.array([BOS_ID, 4, 5, 6, 7, 8, 9, 10], dtype=np.int64),
                "num_q": np.zeros(8, dtype=np.float32),
                "num_z": np.zeros(8, dtype=np.float32),
                "has_num": np.zeros(8, dtype=np.float32),
                "age_yrs": np.full(8, 50.0, dtype=np.float32),
                "dt_min": np.full(8, 60.0, dtype=np.float32),
                "time_min": np.arange(8, dtype=np.float32) * 60.0,
                "ts_pos_id": np.arange(8, dtype=np.int64),
                "is_prefix": np.array([True] + [False] * 7, dtype=bool),
                "patient_feats": np.zeros(5, dtype=np.float32),
                "surv_anc_pos": anc_idx.numpy(),
                "surv_c_days": c_days.numpy(),
                "surv_next_dt": next_dt.numpy(),
            }
        ],
        fixed_total_len=16,
    )

    loss_apollo = head.forward_loss(h, batch)

    # Literal FEMR reference implementation (base-2 hazards)
    log2_haz = head.forward_log2_hazards(h[0, anc_idx])  # [S, M, K]
    e_t = torch.tensor(edges, dtype=torch.float32)
    c_cap = c_days.float().clamp(min=1e-4, max=edges[-1]).unsqueeze(-1)
    ndt = next_dt.float()
    is_censor = ndt > c_cap
    tau = torch.minimum(ndt, c_cap).unsqueeze(-1)
    time_in_bin = torch.clamp(tau - e_t[:-1], min=0.0)
    time_in_bin = torch.minimum(time_in_bin, e_t[1:] - e_t[:-1])
    within_bin = (tau > e_t[:-1]) & (tau <= e_t[1:])
    is_event = (~is_censor).unsqueeze(-1) & within_bin

    denom = float(log2_haz.shape[0] * log2_haz.shape[1])
    ref_event = -math.log(2.0) * (log2_haz * is_event.float()).sum() / denom
    ref_surv = (time_in_bin * torch.exp2(log2_haz)).sum() / denom
    loss_ref = ref_event + ref_surv

    torch.testing.assert_close(loss_apollo, loss_ref, atol=1e-6, rtol=1e-6)


def test_motor_ontology_rollup_embedding_zeroshot_and_safetensors(tmp_path: Path) -> None:
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=40, seed=13)
    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]
    assert tr.has_ontology and tr.ontology_indptr is not None and tr.ontology_ancestors is not None
    assert tr.vocab_df is not None

    key_to_cid = dict(
        zip(tr.vocab_df["canonical_key"].to_list(), tr.vocab_df["code_id"].to_list(), strict=True)
    )
    t2dm_cid = int(key_to_cid["OMOP:201826"])
    dm_cid = int(key_to_cid["OMOP:201820"])

    # 1. Survival target ontology rollup: descendant T2DM triggers ancestor DM event at exact time
    code_to_slot = np.full(tr.vocab_size, -1, dtype=np.int32)
    code_to_slot[dm_cid] = 0
    fut_c = np.array([t2dm_cid], dtype=np.int64)
    fut_t = np.array([int(40 * SEC_PER_DAY)], dtype=np.int64)
    rc, rt, _, _ = rollup_future_events_with_ontology(
        tr,
        fut_c,
        fut_t,
        np.array([-1.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        code_to_slot,
    )
    assert dm_cid in rc.tolist()
    assert int(rt[rc == dm_cid][0]) == int(40 * SEC_PER_DAY)

    # 2. Hierarchical embedding responds to ancestor embedding changes
    surv_spec = build_survival_target_spec(
        tr, n_code_targets=6, n_lab_targets=0, edges_days=MOTOR_DEFAULT_EDGES_DAYS
    )
    spec = MOTOR(size="tiny", compile_flex=False).build_model_spec(tr.vocab_size)
    spec = type(spec).from_dict({**spec.to_dict(), "surv_n_targets": surv_spec.n_targets})
    model = MotorFoundationModel(spec)
    model.input_emb.set_ontology(tr.ontology_indptr, tr.ontology_ancestors)
    assert model.surv_head is not None
    model.surv_head.set_spec_and_null_stats(surv_spec)

    item = tr.slice_continuous_v2(0, 0, min(8, int(tr.offsets[1] - tr.offsets[0])), max_len=16)
    item["code"][1] = t2dm_cid
    batch = collate_packed([item], fixed_total_len=32)

    with torch.no_grad():
        x_before = model.input_emb(batch).clone()
        model.input_emb.code_emb.weight[dm_cid] += 1.5
        x_after = model.input_emb(batch).clone()
    assert float((x_after[0, 1] - x_before[0, 1]).abs().max().item()) > 0.05

    # 3. 1-pass zero-shot risk is bounded in [0, 1] and monotonically non-decreasing in horizon
    model.eval()
    r7 = model.predict_zeroshot_risk(batch, horizon_days=7.0)
    r30 = model.predict_zeroshot_risk(batch, horizon_days=30.0)
    r365 = model.predict_zeroshot_risk(batch, horizon_days=365.0)
    assert r7.shape == (1, surv_spec.n_targets)
    assert bool(((r7 >= 0.0) & (r365 <= 1.0)).all().item())
    assert bool((r30 >= r7 - 1e-6).all().item())
    assert bool((r365 >= r30 - 1e-6).all().item())

    # 4. Zero-pickle safetensors save/load roundtrip preserves ont_ancestors and exact risk
    ckpt = save_checkpoint(
        model, tmp_path / "motor_ckpt", surv_spec=surv_spec, vocab_df=tr.vocab_df
    )
    reloaded, _, _ = load_checkpoint(ckpt, compile_flex=False, device="cpu")
    assert isinstance(reloaded, MotorFoundationModel)
    reloaded.eval()
    r365_reload = reloaded.predict_zeroshot_risk(batch, horizon_days=365.0)
    torch.testing.assert_close(r365, r365_reload, atol=1e-6, rtol=1e-6)
