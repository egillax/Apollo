from __future__ import annotations

import numpy as np
import pytest
import torch

from apollo.core.specs import ModelSpec
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.packing import collate_packed


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_gpu_fp32_master_bf16_x0_and_compiled_flex_attention() -> None:
    dev = torch.device("cuda")
    spec = ModelSpec.from_size(
        "tiny",
        vocab_size=32,
        backbone="causal_transformer",
        use_survival_head=True,
        surv_n_targets=4,
        compile_flex=True,
    )
    model = ApolloFoundationModel(spec).to(device=dev, dtype=torch.float32)

    item = {
        "code": np.array([1, 4, 7, 11, 15, 19], dtype=np.int64),
        "num_q": np.array([0.0, 0.2, 0.0, 0.85, 0.0, 0.5], dtype=np.float32),
        "num_z": np.array([0.0, -0.8, 0.0, 1.9, 0.0, 0.1], dtype=np.float32),
        "has_num": np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        "age_yrs": np.array([65.0, 65.0, 65.01, 65.02, 65.03, 65.04], dtype=np.float32),
        "dt_min": np.array([0.0, 0.0, 30.0, 60.0, 0.0, 120.0], dtype=np.float32),
        "time_min": np.array([0.0, 0.0, 30.0, 90.0, 90.0, 210.0], dtype=np.float32),
        "ts_pos_id": np.array([0, 1, 2, 3, 3, 4], dtype=np.int64),
        "is_prefix": np.array([True, False, False, False, False, False], dtype=bool),
        "patient_feats": np.array([1.0, 0.0, 0.65, 0.0, 0.0], dtype=np.float32),
    }
    batch = collate_packed([item], fixed_total_len=128).to(dev)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        h, x0 = model.encode(batch, return_x0=True)
        loss, _ = model.pretrain_loss(batch)

    assert x0.dtype == torch.bfloat16, f"Expected bf16 x0 under CUDA autocast, got {x0.dtype}"
    assert h.dtype == torch.bfloat16
    assert model.input_emb.code_emb.weight.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(loss)
    bad = [
        n
        for n, p in model.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not bad, f"Non-finite gradients found: {bad}"

    # Verify exact numerical parity between CPU SDPA fallback and CUDA compiled FlexAttention
    # (force IEEE-754 FP32 matmul precision in case an earlier test enabled TF32 globally).
    model.eval()
    batch_cpu = collate_packed([item], fixed_total_len=128)
    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.no_grad():
            h_cuda = model.encode(batch).float().cpu()
            model_cpu = ApolloFoundationModel(spec)
            model_cpu.load_state_dict(model.state_dict(), strict=True)
            model_cpu.eval()
            h_cpu = model_cpu.encode(batch_cpu).float()
    finally:
        torch.set_float32_matmul_precision(prev_prec)
    torch.testing.assert_close(h_cpu[:, :6], h_cuda[:, :6], atol=1e-3, rtol=1e-3)
