from __future__ import annotations

import numpy as np
import pytest
import torch

from apollo.core.specs import ModelSpec
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.packing import collate_packed


@pytest.mark.gpu
@pytest.mark.fla
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_gpu_hybrid_gdn2_fla_bf16_and_survival() -> None:
    pytest.importorskip("fla")
    dev = torch.device("cuda")
    spec = ModelSpec.from_size(
        "tiny",
        vocab_size=32,
        backbone="hybrid_gdn2",
        untie_lm_head=True,
        use_survival_head=True,
        surv_n_targets=4,
        compile_flex=True,
    )
    model = ApolloFoundationModel(spec).to(device=dev, dtype=torch.float32)

    item = {
        "code": np.array([1, 4, 7, 11, 15, 19, 22, 25], dtype=np.int64),
        "num_q": np.array([0.0, 0.2, 0.0, 0.85, 0.0, 0.5, 0.0, 0.95], dtype=np.float32),
        "num_z": np.array([0.0, -0.8, 0.0, 1.9, 0.0, 0.1, 0.0, 2.8], dtype=np.float32),
        "has_num": np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        "age_yrs": np.array(
            [65.0, 65.0, 65.01, 65.02, 65.03, 65.04, 65.05, 65.06], dtype=np.float32
        ),
        "dt_min": np.array([0.0, 0.0, 30.0, 60.0, 0.0, 120.0, 1440.0, 60.0], dtype=np.float32),
        "time_min": np.array([0.0, 0.0, 30.0, 90.0, 90.0, 210.0, 1650.0, 1710.0], dtype=np.float32),
        "ts_pos_id": np.array([0, 1, 2, 3, 3, 4, 5, 6], dtype=np.int64),
        "is_prefix": np.array([True, False, False, False, False, False, False, False], dtype=bool),
        "patient_feats": np.array([1.0, 0.0, 0.65, 0.0, 0.0], dtype=np.float32),
    }
    batch = collate_packed([item], fixed_total_len=128).to(dev)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        h, x0 = model.encode(batch, return_x0=True)
        loss, _ = model.pretrain_loss(batch)
    assert x0.dtype == torch.bfloat16
    assert h.dtype == torch.bfloat16
    loss.backward()
    assert torch.isfinite(loss)
    bad_grads = [
        name
        for name, param in model.named_parameters()
        if param.grad is not None and not torch.isfinite(param.grad).all()
    ]
    assert not bad_grads, f"Non-finite gradients found: {bad_grads}"
    assert int(batch.cu_seqlens[-1].item()) == int(batch.code.shape[1])

    # B13 regression: CUDA GatedDeltaNet2Block must also run cleanly OUTSIDE outer autocast (FP32)
    with torch.no_grad():
        h_fp32 = model.encode(batch)
    assert torch.isfinite(h_fp32).all()
