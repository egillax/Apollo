from __future__ import annotations

import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from apollo.core.specs import BOS_ID, ModelSpec
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.packing import collate_packed


def _build_item(codes: list[int], dts: list[float], zs: list[float]) -> dict[str, object]:
    n = len(codes)
    code_arr = np.array([BOS_ID, *codes], dtype=np.int64)
    dt_arr = (
        np.array([0.0, 0.0, *dts[1:]], dtype=np.float32) if n > 0 else np.zeros(1, dtype=np.float32)
    )
    t_arr = np.cumsum(dt_arr, dtype=np.float32)
    ts_pos = np.zeros(n + 1, dtype=np.int64)
    if n > 0:
        ts_pos[1:] = 1 + np.cumsum(dt_arr[1:] > 0.0, dtype=np.int64)
    z_arr = np.array([0.0, *zs], dtype=np.float32)
    hv = np.array([0.0, *[1.0 if abs(v) > 0.0 else 0.0 for v in zs]], dtype=np.float32)
    q_arr = np.clip(0.5 + 0.1 * z_arr, 0.0, 1.0).astype(np.float32)
    age = (55.0 + t_arr / 525949.2).astype(np.float32)
    is_pref = np.zeros(n + 1, dtype=bool)
    is_pref[0] = True
    return {
        "code": code_arr,
        "num_q": q_arr,
        "num_z": z_arr,
        "has_num": hv,
        "age_yrs": age,
        "dt_min": dt_arr,
        "time_min": t_arr,
        "ts_pos_id": ts_pos,
        "is_prefix": is_pref,
        "patient_feats": np.array([1.0, 0.0, 0.55, 0.0, 0.0], dtype=np.float32),
    }


@settings(max_examples=12, deadline=None)
@given(
    n_events=st.integers(min_value=4, max_value=18),
    cut=st.integers(min_value=1, max_value=16),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_strict_temporal_causality_and_doc_isolation(n_events: int, cut: int, seed: int) -> None:
    """Mutating future tokens (t > cut) or other packed patients must produce 0.0 diff at <= cut."""
    cut_eff = min(cut, n_events - 1)
    rng = np.random.default_rng(seed)

    torch.manual_seed(0)
    spec = ModelSpec.from_size(
        "tiny",
        vocab_size=32,
        backbone="causal_transformer",
        use_survival_head=False,
        compile_flex=False,
    )
    model = ApolloFoundationModel(spec).eval()

    codes_a = rng.integers(3, 30, size=n_events).tolist()
    dts_a = rng.choice([0.0, 5.0, 60.0, 1440.0], size=n_events).tolist()
    zs_a = rng.normal(0.0, 1.5, size=n_events).tolist()

    # Mutate strictly after `cut_eff`
    codes_a_mut = list(codes_a)
    dts_a_mut = list(dts_a)
    zs_a_mut = list(zs_a)
    for k in range(cut_eff, n_events):
        codes_a_mut[k] = int(((codes_a_mut[k] - 3 + 7) % 27) + 3)
        dts_a_mut[k] = float(dts_a_mut[k] + 30.0)
        zs_a_mut[k] = float(-zs_a_mut[k] + 2.0)

    # Second patient in the same packed batch (also mutated to verify zero cross-patient leakage)
    codes_b1 = rng.integers(3, 30, size=6).tolist()
    codes_b2 = rng.integers(3, 30, size=6).tolist()
    item_b1 = _build_item(codes_b1, [0.0, 10.0, 20.0, 30.0, 40.0, 50.0], [0.0] * 6)
    item_b2 = _build_item(codes_b2, [0.0, 99.0, 0.0, 500.0, 10.0, 5.0], [1.0] * 6)

    b1 = collate_packed([_build_item(codes_a, dts_a, zs_a), item_b1], fixed_total_len=128)
    b2 = collate_packed(
        [_build_item(codes_a_mut, dts_a_mut, zs_a_mut), item_b2], fixed_total_len=128
    )

    with torch.no_grad():
        h1 = model.encode(b1)[0, : cut_eff + 1]
        h2 = model.encode(b2)[0, : cut_eff + 1]

    max_diff = float((h1 - h2).abs().max().item())
    assert max_diff < 1e-6, f"Causal or cross-document leakage detected: max_diff={max_diff}"
