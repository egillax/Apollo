"""Tests for Apollo v4 (UnifiedV4, ApolloQuerySurv, Triton pooler, Prompt-Probe, LP-FT)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from apollo._kernels.triton_pooler import HAS_TRITON, causal_null_key_pool_triton
from apollo.core.specs import AdaptSpec, ModelSpec, PretrainSpec
from apollo.data.cohorts import TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop_duckdb
from apollo.engine.adapt import run_adapt
from apollo.engine.pretrain import run_pretrain
from apollo.modeling.adapters.null_key_ep import DownstreamClassifier
from apollo.modeling.io import load_checkpoint
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.objectives.unified_gen_surv import (
    ApolloQuerySurvHead,
    _ChunkedQuerySurvCoreFn,
)
from apollo.modeling.packing import collate_packed
from apollo.recipes import UnifiedV4, get_recipe


def test_triton_pooler_cuda_exact_parity() -> None:
    if not (torch.cuda.is_available() and HAS_TRITON):
        return
    torch.manual_seed(11)
    dev = torch.device("cuda")
    k_q, d_v = 16, 32
    lens = [15, 39, 11, 72]
    cu = torch.tensor([0, *list(np.cumsum(lens))], device=dev, dtype=torch.long)
    n_tok = int(cu[-1].item())

    cs_ref = torch.randn(n_tok, k_q, device=dev, dtype=torch.float32, requires_grad=True)
    v_ref = torch.randn(n_tok, k_q, d_v, device=dev, dtype=torch.float32, requires_grad=True)
    t_all = torch.cumsum(torch.rand(n_tok, device=dev, dtype=torch.float32) * 50.0, dim=0)
    is_pref = torch.zeros(n_tok, device=dev, dtype=torch.bool)
    is_pref[cu[:-1]] = True
    valid = torch.ones(n_tok, device=dev, dtype=torch.bool)

    for unique_doc in (False, True):
        if unique_doc:
            anc_doc = torch.arange(len(lens), device=dev, dtype=torch.long)
            anc_idx = cu[1:] - 1
        else:
            anc_doc = torch.tensor([0, 0, 1, 1, 2, 3, 3], device=dev, dtype=torch.long)
            anc_idx = torch.tensor(
                [4, 14, 15 + 8, 15 + 38, 54 + 10, 65 + 20, 65 + 71], device=dev, dtype=torch.long
            )
        s_n = int(anc_idx.numel())
        tau_ref = torch.randn(s_n, k_q, device=dev, dtype=torch.float32, requires_grad=True)
        alpha_ref = torch.rand(k_q, device=dev, dtype=torch.float32, requires_grad=True)
        beta_ref = torch.rand(k_q, device=dev, dtype=torch.float32, requires_grad=True)
        mu_ref = (torch.rand(k_q, device=dev, dtype=torch.float32) * 4.0).requires_grad_(True)

        o_list, s_list = [], []
        for s_i in range(s_n):
            d = int(anc_doc[s_i].item())
            j0, j1 = int(cu[d].item()), int(anc_idx[s_i].item()) + 1
            rel = (t_all[anc_idx[s_i]] - t_all[j0:j1]).clamp(min=0.0)
            pr = is_pref[j0:j1]
            rel = torch.where(pr, torch.zeros_like(rel), rel)
            lr = torch.log1p(rel)
            tb = -alpha_ref.unsqueeze(0) * lr.unsqueeze(1) - beta_ref.unsqueeze(0) * (
                (lr.unsqueeze(1) - mu_ref.unsqueeze(0)) ** 2
            )
            tb = torch.where(pr.unsqueeze(1), torch.zeros_like(tb), tb)
            sc = cs_ref[j0:j1] + tb
            m_v = torch.maximum(tau_ref[s_i], sc.max(dim=0).values).detach()
            w_t = torch.exp((sc - m_v).clamp(min=-80.0))
            w_s = torch.exp((tau_ref[s_i] - m_v).clamp(min=-80.0))
            den = (w_s + w_t.sum(dim=0)).clamp(min=1e-12)
            p_t = w_t / den
            o_list.append((p_t.unsqueeze(-1) * v_ref[j0:j1]).sum(dim=0).reshape(-1))
            s_list.append(w_s / den)
        o_ref = torch.stack(o_list, dim=0)
        sk_ref = torch.stack(s_list, dim=0)
        ln_ref = 0.5 * torch.log1p((o_ref.view(s_n, k_q, d_v) ** 2).sum(dim=-1))

        w_o = torch.randn_like(o_ref)
        w_sk = torch.randn_like(sk_ref)
        w_ln = torch.randn_like(ln_ref)

        cs_t = cs_ref.detach().clone().requires_grad_(True)
        v_t = v_ref.detach().clone().requires_grad_(True)
        tau_t = tau_ref.detach().clone().requires_grad_(True)
        alpha_t = alpha_ref.detach().clone().requires_grad_(True)
        beta_t = beta_ref.detach().clone().requires_grad_(True)
        mu_t = mu_ref.detach().clone().requires_grad_(True)

        o_tr, sk_tr, ln_tr = causal_null_key_pool_triton(
            cs_t,
            v_t,
            t_all,
            is_pref,
            valid,
            cu,
            anc_idx,
            anc_doc,
            tau_t,
            alpha_t,
            beta_t,
            mu_t,
            unique_doc=unique_doc,
        )
        assert torch.allclose(o_tr, o_ref, atol=1e-4, rtol=1e-4)
        assert torch.allclose(sk_tr, sk_ref, atol=1e-4, rtol=1e-4)
        assert torch.allclose(ln_tr, ln_ref, atol=1e-4, rtol=1e-4)

        ((o_ref * w_o).sum() + (sk_ref * w_sk).sum() + (ln_ref * w_ln).sum()).backward()
        ((o_tr * w_o).sum() + (sk_tr * w_sk).sum() + (ln_tr * w_ln).sum()).backward()

        for g_tr, g_rf in (
            (cs_t.grad, cs_ref.grad),
            (v_t.grad, v_ref.grad),
            (tau_t.grad, tau_ref.grad),
            (alpha_t.grad, alpha_ref.grad),
            (beta_t.grad, beta_ref.grad),
            (mu_t.grad, mu_ref.grad),
        ):
            assert g_tr is not None and g_rf is not None
            assert torch.allclose(g_tr, g_rf, atol=2e-4, rtol=2e-4)
        cs_ref.grad = None
        v_ref.grad = None


def test_chunked_query_surv_core_grad_parity() -> None:
    torch.manual_seed(7)
    s_n, m_tot, k_bins, rank, c_dim = 40, 24, 9, 16, 32
    u = torch.randn(s_n, k_bins, rank, requires_grad=True)
    t_p = torch.randn(m_tot, rank, requires_grad=True)
    o_c = torch.randn(s_n, c_dim, requires_grad=True)
    q_c = torch.randn(m_tot, c_dim, requires_grad=True)
    bias = torch.full((m_tot, k_bins), -4.0, requires_grad=True)
    edges = torch.tensor([0.0, 0.25, 1.0, 3.0, 7.0, 30.0, 180.0, 365.0, 1095.0, 1825.0])
    c_cap = torch.rand(s_n, 1) * 400.0 + 1.0
    ndt = torch.where(torch.rand(s_n, m_tot) < 0.2, torch.rand(s_n, m_tot) * c_cap, torch.inf)
    tw = torch.rand(m_tot) + 0.5
    nd = torch.tensor(1.7)

    # Materialized reference
    eta = (
        torch.einsum("skd,md->smk", u, t_p) * (rank**-0.5)
        + (o_c @ q_c.t()).unsqueeze(-1) * (c_dim**-0.5)
        + bias.unsqueeze(0)
    ).clamp(-25.0, 5.0)
    e0, e1 = edges[:-1].view(1, 1, k_bins), edges[1:].view(1, 1, k_bins)
    ev = torch.isfinite(ndt) & (ndt <= c_cap)
    tau = torch.where(ev, ndt, c_cap).unsqueeze(-1)
    expo = (torch.minimum(tau, e1) - e0).clamp(min=0.0)
    in_b = ev.unsqueeze(-1) & (tau > e0) & (tau <= e1)
    log_e = torch.where(in_b, torch.log(expo.clamp(min=1e-7)), torch.zeros_like(expo))
    r = expo * torch.exp(eta)
    dev = torch.where(in_b, r - 1.0 - (eta + log_e), r).sum(dim=-1)
    loss_ref = (tw * dev.mean(dim=0)).mean() / nd
    loss_ref.backward()

    u2 = u.detach().clone().requires_grad_(True)
    t2 = t_p.detach().clone().requires_grad_(True)
    o2 = o_c.detach().clone().requires_grad_(True)
    q2 = q_c.detach().clone().requires_grad_(True)
    b2 = bias.detach().clone().requires_grad_(True)
    loss_ck = _ChunkedQuerySurvCoreFn.apply(
        u2, t2, o2, q2, b2, c_cap, ndt, edges, tw, nd, -25.0, 13, None, None
    )
    loss_ck.backward()

    assert torch.allclose(loss_ck, loss_ref, atol=1e-5, rtol=1e-5)
    for g1, g2 in (
        (u2.grad, u.grad),
        (t2.grad, t_p.grad),
        (o2.grad, o_c.grad),
        (q2.grad, q_c.grad),
        (b2.grad, bias.grad),
    ):
        assert g1 is not None and g2 is not None
        assert torch.allclose(g1, g2, atol=1e-4, rtol=1e-4)

    # Also verify exact analytical backward with per-horizon bin_mod and custom ctx_scale
    # (use interior scale so random draws stay inside (-25, 5); saturated restoring-clamp
    # behavior is verified explicitly in test_chunked_query_surv_restoring_clamp_and_haz_max).
    u3 = (u.detach() * 0.5).requires_grad_(True)
    t3 = t_p.detach().clone().requires_grad_(True)
    o3 = (o_c.detach() * 0.5).requires_grad_(True)
    q3 = q_c.detach().clone().requires_grad_(True)
    b3 = bias.detach().clone().requires_grad_(True)
    bm = (1.0 + torch.tanh(torch.randn(m_tot, k_bins) * 0.5)).detach().requires_grad_(True)
    d_v_scale = 8.0**-0.5

    eta_g_raw = (
        torch.einsum("skd,md->smk", u3, t3) * (rank**-0.5)
        + ((o3 @ q3.t()) * d_v_scale).unsqueeze(-1) * bm.unsqueeze(0)
        + b3.unsqueeze(0)
    )
    assert bool(((eta_g_raw > -25.0) & (eta_g_raw < 5.0)).all().item())
    eta_g = eta_g_raw.clamp(-25.0, 5.0)
    r_g = expo * torch.exp(eta_g)
    dev_g = torch.where(in_b, r_g - 1.0 - (eta_g + log_e), r_g).sum(dim=-1)
    loss_ref_g = (tw * dev_g.mean(dim=0)).mean() / nd
    loss_ref_g.backward()

    u4 = (u.detach() * 0.5).requires_grad_(True)
    t4 = t_p.detach().clone().requires_grad_(True)
    o4 = (o_c.detach() * 0.5).requires_grad_(True)
    q4 = q_c.detach().clone().requires_grad_(True)
    b4 = bias.detach().clone().requires_grad_(True)
    bm4 = bm.detach().clone().requires_grad_(True)
    loss_ck_g = _ChunkedQuerySurvCoreFn.apply(
        u4, t4, o4, q4, b4, c_cap, ndt, edges, tw, nd, -25.0, 13, bm4, d_v_scale
    )
    loss_ck_g.backward()

    assert torch.allclose(loss_ck_g, loss_ref_g, atol=1e-5, rtol=1e-5)
    for g1, g2 in (
        (u4.grad, u3.grad),
        (t4.grad, t3.grad),
        (o4.grad, o3.grad),
        (q4.grad, q3.grad),
        (b4.grad, b3.grad),
        (bm4.grad, bm.grad),
    ):
        assert g1 is not None and g2 is not None
        assert torch.allclose(g1, g2, atol=1e-4, rtol=1e-4)


def test_unified_v4_end_to_end_pretrain_zeroshot_prompt_and_lpft(tmp_path: Path) -> None:
    db_path = build_synthetic_omop(tmp_path / "omop.duckdb", n_subjects=120, seed=42)
    stores = ingest_omop_duckdb(db_path, tmp_path / "store")
    recipe = get_recipe(
        "unified_v4", size="tiny", backbone="causal_transformer", compile_flex=False
    )
    assert isinstance(recipe, UnifiedV4)
    spec = recipe.build_model_spec(stores["train"].vocab_size)
    assert spec.use_query_surv is True
    assert ModelSpec.from_dict(spec.to_dict()) == spec

    pt_dir = tmp_path / "pt_v4"
    best_dir = run_pretrain(
        stores,
        spec,
        PretrainSpec(
            max_seq_len=128,
            pack_tokens=512,
            target_tokens=3000,
            eval_every=4,
            val_batches=2,
            log_every=2,
            surv_code_targets=4,
            surv_lab_targets=2,
            surv_max_anchors_pack=64,
            snapshot_tokens=(1500,),
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        pt_dir,
    )
    assert (best_dir / "model.safetensors").exists()
    assert (pt_dir / "snapshots" / "tok_1500" / "model.safetensors").exists()

    # Reload checkpoint and verify ApolloQuerySurvHead + _has_tail_stats restored cleanly
    loaded, ckpt_surv, _ = load_checkpoint(best_dir)
    assert isinstance(loaded, ApolloFoundationModel)
    assert isinstance(loaded.surv_head, ApolloQuerySurvHead)
    assert ckpt_surv is not None and ckpt_surv.val_quintiles is True
    assert loaded.surv_head._has_tail_stats is True

    # Find both a core concept and an open-vocabulary (out-of-core) concept
    core_cids = set(int(c) for c in ckpt_surv.target_code_ids.tolist())
    all_v = int(stores["train"].vocab_size)
    open_cids = [c for c in range(3, all_v) if c not in core_cids]
    assert open_cids, "Expected at least one open-vocabulary code outside top-12 core targets"
    open_cid = open_cids[0]

    # 1) 1-pass Zero-Shot on an UNSEEN open-vocab concept (competing-risk CIF!)
    cr_cohort = TaskCohort.from_omop_table(
        db_path,
        stores,
        target_cohort_id=1,
        outcome_cohort_id=2,
        tar_start_days=1,
        tar_end_days=365,
        task_type="competing_risk",
        max_seq_len=128,
    )
    zs_res = run_adapt(
        best_dir,
        stores,
        cr_cohort,
        AdaptSpec(
            task_type="competing_risk",
            mode="zeroshot",
            zeroshot_target_codes=(f"id:{open_cid}",),
            zeroshot_method="auto",
            max_seq_len=128,
            pack_tokens=512,
            tar_days=365.0,
            horizons_days=(180.0, 365.0),
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        tmp_path / "adapt_zs_openvocab",
    )
    assert zs_res["zeroshot"]["zeroshot_method_used"] == "query_surv"
    assert len(zs_res["zeroshot"]["open_vocab_targets"]) == 1

    # 2) Cached Prompt-Probe on binary AND competing_risk
    bin_cohort = TaskCohort.from_omop_table(
        db_path,
        stores,
        target_cohort_id=1,
        outcome_cohort_id=2,
        tar_start_days=1,
        tar_end_days=365,
        task_type="binary",
        max_seq_len=128,
    )
    pp_bin = run_adapt(
        best_dir,
        stores,
        bin_cohort,
        AdaptSpec(
            task_type="binary",
            mode="ep_probe",
            readout="prompt_probe",
            max_seq_len=128,
            pack_tokens=512,
            probe_epochs=2,
            probe_max_steps=10,
            lr_probe=5e-3,
            calibrated_early_stop=True,
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        tmp_path / "adapt_pp_bin",
    )
    assert pp_bin["ep_probe"]["head_params"] < 2000

    pp_cr = run_adapt(
        best_dir,
        stores,
        cr_cohort,
        AdaptSpec(
            task_type="competing_risk",
            mode="ep_probe",
            readout="prompt_probe",
            max_seq_len=128,
            pack_tokens=512,
            probe_epochs=2,
            probe_max_steps=10,
            lr_probe=5e-3,
            tar_days=365.0,
            n_surv_bins=4,
            horizons_days=(180.0, 365.0),
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        tmp_path / "adapt_pp_cr",
    )
    assert pp_cr["ep_probe"]["head_params"] < 2000

    # 3) Warm-Start StructuredNullKeyEP with LP-FT differential LR + head warmup + Smooth FT
    lpft_res = run_adapt(
        best_dir,
        stores,
        bin_cohort,
        AdaptSpec(
            task_type="binary",
            mode="both",
            readout="structured_ep",
            n_queries=16,
            attn_dq=64,
            attn_dv=32,
            warmstart_ep=True,
            warmstart_pool_lr_mult=0.1,
            warmstart_head_warmup_frac=0.25,
            max_seq_len=128,
            pack_tokens=512,
            probe_epochs=2,
            probe_max_steps=8,
            ft_epochs=1,
            ft_max_epochs=1,
            ft_max_steps=4,
            min_steps=2,
            l2_sp=1.0,
            ema_decay=0.99,
            post_warmup_ema=True,
            calibrated_early_stop=True,
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        tmp_path / "adapt_lpft",
    )
    assert "ep_probe" in lpft_res and "ft" in lpft_res
    assert np.isfinite(lpft_res["ft"]["held_out"]["auroc"])

    # 4) Verify DownstreamClassifier warmstart_pool_modules & cold-start toggle
    clf_warm = DownstreamClassifier(
        loaded, readout="structured_ep", n_queries=16, attn_dq=64, attn_dv=32, warmstart_ep=True
    )
    assert clf_warm.warmstarted_from_query_surv is True
    assert len(clf_warm.warmstart_pool_modules()) == 6
    clf_cold = DownstreamClassifier(
        loaded, readout="structured_ep", n_queries=16, attn_dq=64, attn_dv=32, warmstart_ep=False
    )
    assert clf_cold.warmstarted_from_query_surv is False
    assert clf_cold.warmstart_pool_modules() == []

    # 5) Strict causality: mutating tokens after anchor does NOT change ApolloQuerySurvHead output
    st_tr = stores["train"]
    it = st_tr.slice_continuous_v2(subj_idx=0, st=0, end=20, max_len=64)
    it_mut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in it.items()}
    if it_mut["code"].size > 6:
        it_mut["code"][-2:] = 3
        it_mut["num_z"][-2:] = 9.0
    b1 = collate_packed([it], fixed_total_len=64, strict_no_drop=True)
    b2 = collate_packed([it_mut], fixed_total_len=64, strict_no_drop=True)
    loaded.eval()
    anc_i = torch.tensor([min(3, int(b1.last_idx[0].item()) - 2)], dtype=torch.long)
    anc_d = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        h1, x01 = loaded.encode(b1, return_x0=True)
        h2, x02 = loaded.encode(b2, return_x0=True)
        z1, _ = loaded.surv_head.encode_anchors(h1, x01, b1, loaded.time_plr, anc_i, anc_d)
        z2, _ = loaded.surv_head.encode_anchors(h2, x02, b2, loaded.time_plr, anc_i, anc_d)
    assert torch.allclose(z1, z2, atol=1e-5, rtol=1e-5)


def test_query_surv_gated_interaction_breaks_lab_tail_additive_collapse(tmp_path: Path) -> None:
    """Per-tail FiLM + residual query MLP + gated head/bin_mod resolves (lab, tail) XOR interaction
    without breaking legacy checkpoint deserialization (query_surv_gated_interaction=False).
    """
    from apollo.modeling.io import save_checkpoint
    from apollo.modeling.registry import build_model

    torch.manual_seed(11)
    h_dim, vocab_sz, n_q, d_q, d_v, rank, k_bins = 32, 16, 4, 8, 8, 16, 9
    head = ApolloQuerySurvHead(
        h_dim,
        vocab_size=vocab_sz,
        n_targets=4,
        time_cond_dim=16,
        rank=rank,
        n_queries=n_q,
        d_q=d_q,
        d_v=d_v,
        n_tail_roles=6,
        open_vocab=False,
        gated_interaction=True,
    )
    assert head.tail_scale is not None and head.w_head_bin is not None and head.w_q_ctx is None

    # 1) Step-0 pre-normed FiLM identity & balanced Jacobians even for tiny tied code_emb (RMS ~0.03)
    code_emb = torch.randn(vocab_sz, h_dim) * 0.03
    e0 = head._compose_query_emb(code_emb[4:6], torch.tensor([1, 5], dtype=torch.long))
    assert torch.allclose(e0, head.concept_norm(code_emb[4:6]), atol=1e-6)
    _, w_q0, bm0, _ = head._project_queries(e0)
    assert float(w_q0.detach().abs().max()) < 0.25
    assert bm0 is not None and torch.allclose(bm0, torch.ones_like(bm0), atol=1e-6)

    # Verify O(1) Jacobian parity between tail_scale and tail_emb + nonzero step-0 gate/bin grads
    u_chk = torch.randn(2, k_bins, rank)
    o_chk = torch.randn(2, n_q * d_v)
    e_chk = head._compose_query_emb(code_emb[4:6], torch.tensor([1, 5], dtype=torch.long))
    eta_chk = head.score_queries_from_u(u_chk, o_chk, e_chk, torch.zeros(2, k_bins))
    (eta_chk**2).mean().backward()
    assert head.tail_scale.weight.grad is not None and head.tail_emb.weight.grad is not None
    g_ts = float(head.tail_scale.weight.grad[[1, 5]].norm())
    g_tb = float(head.tail_emb.weight.grad[[1, 5]].norm())
    assert g_ts > 0.0 and g_tb > 0.0
    assert 0.2 < (g_ts / g_tb) < 5.0, f"FiLM Jacobian skew: g_ts={g_ts:.4e} vs g_tb={g_tb:.4e}"
    assert head.w_head_gate is not None and head.w_head_gate.weight.grad is not None
    assert float(head.w_head_gate.weight.grad.abs().sum()) > 0.0
    assert head.w_head_bin is not None and head.w_head_bin.weight.grad is not None
    assert float(head.w_head_bin.weight.grad.abs().sum()) > 0.0
    head.zero_grad()

    # 2) 2-lab x 2-tail XOR interaction:
    #    Patient 0: Lab A (id 4) is crit_high (t5) & Lab B (id 5) is crit_low (t1)
    #    Patient 1: Lab A (id 4) is crit_low  (t1) & Lab B (id 5) is crit_high (t5)
    #    An additive (code + tail) linear scorer cannot separate all 4 pairs simultaneously.
    u_fixed = torch.randn(2, k_bins, rank)
    o_fixed = torch.randn(2, n_q * d_v)
    cids = torch.tensor([4, 4, 5, 5], dtype=torch.long)
    tids = torch.tensor([1, 5, 1, 5], dtype=torch.long)
    # Target log-hazards: high (+2.0) for matching (patient, lab, tail), low (-2.0) for opposite,
    # modulated differently at acute bin 0 vs chronic bin 8.
    target = torch.zeros(2, 4, k_bins)
    target[0, :, 0] = torch.tensor([-2.0, 2.0, 2.0, -2.0])
    target[1, :, 0] = torch.tensor([2.0, -2.0, -2.0, 2.0])
    target[0, :, 8] = torch.tensor([0.0, 0.0, 0.0, 0.0])
    target[1, :, 8] = torch.tensor([0.0, 0.0, 0.0, 0.0])
    base = torch.zeros(4, k_bins)

    opt = torch.optim.Adam(head.parameters(), lr=3e-2)
    for _ in range(80):
        opt.zero_grad()
        e_q = head._compose_query_emb(code_emb[cids], tids)
        eta = head.score_queries_from_u(u_fixed, o_fixed, e_q, base)
        loss = torch.nn.functional.mse_loss(eta[:, :, [0, 8]], target[:, :, [0, 8]])
        loss.backward()
        opt.step()

    with torch.no_grad():
        e_q = head._compose_query_emb(code_emb[cids], tids)
        eta = head.score_queries_from_u(u_fixed, o_fixed, e_q, base)
    # Patient 0: Lab A t5 >> t1 AND Lab B t1 >> t5 at acute bin 0
    assert float(eta[0, 1, 0] - eta[0, 0, 0]) > 2.5
    assert float(eta[0, 2, 0] - eta[0, 3, 0]) > 2.5
    # Patient 1: exact opposite direction for both labs!
    assert float(eta[1, 0, 0] - eta[1, 1, 0]) > 2.5
    assert float(eta[1, 3, 0] - eta[1, 2, 0]) > 2.5
    # All gated modules received finite gradients and zero-init interaction weights moved away from 0
    for mod in (
        head.tail_scale,
        head.q_mlp_up,
        head.q_mlp_down,
        head.w_head_gate,
        head.w_head_v,
        head.w_head_bin,
    ):
        assert mod is not None
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in mod.parameters())
    for z_mod in (head.tail_scale, head.q_mlp_down, head.w_head_v, head.w_head_bin):
        assert z_mod is not None
        assert float(z_mod.weight.detach().abs().sum()) > 1e-3

    # 3) Legacy checkpoint backward-compatibility: config without query_surv_gated_interaction
    #    defaults to False (w_q_ctx path), while new UnifiedV4 defaults to True.
    v4_rec = get_recipe("unified_v4", size="tiny", backbone="causal_transformer", compile_flex=False)
    spec_new = v4_rec.build_model_spec(vocab_sz)
    assert spec_new.query_surv_gated_interaction is True

    legacy_dict = spec_new.to_dict()
    legacy_dict.pop("query_surv_gated_interaction")
    spec_legacy = ModelSpec.from_dict(legacy_dict)
    assert spec_legacy.query_surv_gated_interaction is False
    spec_legacy_t = ModelSpec.from_dict({**spec_legacy.to_dict(), "surv_n_targets": 4})
    m_leg = build_model(spec_legacy_t)
    assert isinstance(m_leg, ApolloFoundationModel) and isinstance(
        m_leg.surv_head, ApolloQuerySurvHead
    )
    assert m_leg.surv_head.gated_interaction is False and m_leg.surv_head.w_q_ctx is not None
    cdir = tmp_path / "legacy_v4_ckpt"
    save_checkpoint(m_leg, cdir)
    m_reloaded, _, _ = load_checkpoint(cdir)
    assert isinstance(m_reloaded, ApolloFoundationModel) and isinstance(
        m_reloaded.surv_head, ApolloQuerySurvHead
    )
    assert m_reloaded.surv_head.gated_interaction is False


def test_chunked_query_surv_restoring_clamp_and_haz_max() -> None:
    """Verify log_haz_max=7.0 and one-sided restoring gradients on saturated hazards."""
    torch.manual_seed(3)
    s_n, m_tot, k_bins, rank, c_dim = 4, 2, 3, 4, 4
    edges = torch.tensor([0.0, 1.0, 7.0, 30.0])
    c_cap = torch.full((s_n, 1), 30.0)
    # Target 0: never happens -> g_raw = expo * exp(7) > 0 (wants to pull saturated bias DOWN)
    # Target 1: happens immediately in bin 0 with tiny expo=1e-4 -> expo * exp(7) = 0.11 < 1 -> g_raw < 0
    ndt = torch.full((s_n, m_tot), float("inf"))
    ndt[:, 1] = 1e-4
    u = torch.zeros(s_n, k_bins, rank, requires_grad=True)
    t_p = torch.zeros(m_tot, rank, requires_grad=True)
    o_c = torch.zeros(s_n, c_dim, requires_grad=True)
    q_c = torch.zeros(m_tot, c_dim, requires_grad=True)
    bias = torch.full((m_tot, k_bins), 9.0, requires_grad=True)  # Saturated above 7.0
    tw = torch.ones(m_tot)
    nd = torch.tensor(1.0)

    loss = _ChunkedQuerySurvCoreFn.apply(
        u, t_p, o_c, q_c, bias, c_cap, ndt, edges, tw, nd, -25.0, 4, None, None, 7.0
    )
    loss.backward()
    assert bias.grad is not None
    # Target 0 bin 0: saturated above 7.0, g_raw > 0 -> restoring gradient MUST pass through (> 0)
    assert float(bias.grad[0, 0]) > 0.0
    # Target 1 bin 0: saturated above 7.0, g_raw = 1e-4*exp(7) - 1 < 0 -> outward push blocked (== 0)
    assert float(bias.grad[1, 0]) == 0.0


def test_open_vocab_reservoir_tail_unbiased() -> None:
    """Unbiased reservoir-HT tail estimator matches exact full-tail deviance with >8 positives."""
    from apollo._kernels.suffix_min import compute_open_vocab_tail_targets

    rng = np.random.default_rng(17)
    vocab_sz = 40
    tail_mask = np.zeros(vocab_sz, dtype=bool)
    tail_mask[10:35] = True  # 25 tail codes
    # 15 distinct future tail positives (> max_tail_pos=4) at single anchor t=0
    pos_codes = np.arange(10, 25, dtype=np.int64)
    pos_times_sec = (np.arange(1, 16, dtype=np.int64) * 3600).astype(np.int64)
    c_days = np.array([10.0], dtype=np.float32)

    edges = torch.tensor([0.0, 0.25, 1.0, 3.0, 7.0, 30.0])
    k_bins = edges.numel() - 1
    e0, e1 = edges[:-1].view(1, k_bins), edges[1:].view(1, k_bins)
    c_t = torch.tensor([[10.0]])
    expo_c = (torch.minimum(c_t, e1) - e0).clamp(min=0.0)

    torch.manual_seed(5)
    head = ApolloQuerySurvHead(
        16,
        vocab_size=vocab_sz,
        n_targets=2,
        time_cond_dim=8,
        edges_days=tuple(edges.tolist()),
        rank=8,
        n_queries=4,
        d_q=8,
        d_v=4,
        open_vocab=True,
        open_vocab_neg=64,
        gated_interaction=True,
    )
    tail_ids = np.flatnonzero(tail_mask)
    rates = np.linspace(0.01, 0.08, tail_ids.size)
    probs = rates**0.75
    probs = probs / probs.sum()
    null_lh = np.full(vocab_sz, -12.0, dtype=np.float32)
    null_lh[tail_ids] = np.log(rates).astype(np.float32)
    head.set_tail_stats(
        {
            "tail_code_ids": tail_ids,
            "tail_sample_prob": probs.astype(np.float32),
            "tail_null_log_haz": null_lh,
            "tail_null_denom": 1.0,
        }
    )

    code_emb = torch.randn(vocab_sz, 16)
    u_proj = torch.randn(1, k_bins, 8)
    o_ctx = torch.randn(1, 16)
    # Exact exhaustive population tail deviance over ALL 25 tail codes
    all_c = torch.tensor(tail_ids, dtype=torch.long)
    e_all = head._compose_query_emb(code_emb[all_c], 0)
    base_all = head.tail_null_log_haz[all_c].unsqueeze(-1)
    eta_all = head.score_queries_from_u(u_proj, o_ctx, e_all, base_all)[0]  # [25, K]
    pos_dt_map = {int(c): float(t) / 86400.0 for c, t in zip(pos_codes, pos_times_sec, strict=True)}
    exact_tot = 0.0
    with torch.no_grad():
        for idx_i, cid in enumerate(tail_ids.tolist()):
            eta_c = eta_all[idx_i : idx_i + 1]
            if cid in pos_dt_map:
                tau = torch.tensor([[pos_dt_map[cid]]])
                exp_p = (torch.minimum(tau, e1) - e0).clamp(min=0.0)
                in_b = (tau > e0) & (tau <= e1)
                le = torch.where(in_b, torch.log(exp_p.clamp(min=1e-7)), torch.zeros_like(exp_p))
                r_c = exp_p * torch.exp(eta_c)
                exact_tot += float(torch.where(in_b, r_c - 1.0 - (eta_c + le), r_c).sum().item())
            else:
                exact_tot += float((expo_c * torch.exp(eta_c)).sum().item())

    # Monte Carlo average of unbiased reservoir-HT estimator over 250 independent draws
    mc_vals: list[float] = []
    for _ in range(250):
        tc, tdt, tinvp = compute_open_vocab_tail_targets(
            anc_t_sec=np.array([0], dtype=np.int64),
            t_cens_sec=int(10 * 86400),
            c_days_f32=c_days,
            fut_codes=pos_codes,
            fut_times_sec=pos_times_sec,
            open_vocab_mask=tail_mask,
            h_max_days=30.0,
            max_tail_pos=4,
            rng=rng,
            return_inv_prob=True,
        )
        assert float(tinvp[0]) == 15.0 / 4.0
        c_i = torch.from_numpy(tc[0])
        dt_i = torch.from_numpy(tdt[0])
        with torch.no_grad():
            e_p = head._compose_query_emb(code_emb[c_i], 0)
            eta_p = head.score_queries_from_u(
                u_proj, o_ctx, e_p, head.tail_null_log_haz[c_i].unsqueeze(-1)
            )[0]
            tau_p = dt_i.unsqueeze(-1)
            exp_p = (torch.minimum(tau_p, e1) - e0).clamp(min=0.0)
            in_b = (tau_p > e0) & (tau_p <= e1)
            le = torch.where(in_b, torch.log(exp_p.clamp(min=1e-7)), torch.zeros_like(exp_p))
            exp_eta_p = torch.exp(eta_p)
            dev_p = torch.where(in_b, exp_p * exp_eta_p - 1.0 - (eta_p + le), exp_p * exp_eta_p).sum(-1)
            h_cens = (expo_c * exp_eta_p).sum(-1)
            pos_corr = float(((dev_p - h_cens) * float(tinvp[0])).sum().item())

            neg_c = torch.multinomial(head.tail_sample_prob_v, num_samples=64, replacement=True)
            neg_q = head.tail_sample_prob_v[neg_c]
            e_n = head._compose_query_emb(code_emb[neg_c], 0)
            eta_n = head.score_queries_from_u(
                u_proj, o_ctx, e_n, head.tail_null_log_haz[neg_c].unsqueeze(-1)
            )[0]
            r_n = (expo_c * torch.exp(eta_n)).sum(-1)
            neg_est = float((r_n / (64.0 * neg_q)).sum().item())
        mc_vals.append(pos_corr + neg_est)

    mc_mean = float(np.mean(mc_vals))
    assert abs(mc_mean - exact_tot) / max(1.0, abs(exact_tot)) < 0.04, (
        f"Reservoir-HT estimator biased: mc_mean={mc_mean:.4f} vs exact={exact_tot:.4f}"
    )


def test_vectorized_delta_z_and_pruned_csr_parity() -> None:
    """Vectorized delta_z and pruned ontology CSR match reference implementations bit-for-bit."""
    import math as _math
    from types import SimpleNamespace

    from apollo.data.store import (
        build_pruned_ontology_csr,
        compute_causal_within_code_delta,
        rollup_future_events_csr,
    )

    rng = np.random.default_rng(123)
    for _ in range(25):
        n = int(rng.integers(5, 120))
        codes = rng.integers(0, 12, size=n, dtype=np.int64)
        times = np.sort(rng.integers(0, 15, size=n, dtype=np.int64)) * 60
        num_z = rng.normal(0.0, 3.0, size=n).astype(np.float32)
        has_num = (rng.random(n) < 0.65).astype(np.float32)

        dz_vec, hp_vec = compute_causal_within_code_delta(codes, times, num_z, has_num)

        # Reference strictly-causal (t_j < t_i) Python loop
        dz_ref = np.zeros(n, dtype=np.float32)
        hp_ref = np.zeros(n, dtype=np.float32)
        num_idx = np.flatnonzero((has_num > 0.5) & (codes >= 3))
        if num_idx.size > 1:
            last_z: dict[int, float] = {}
            pending: dict[int, tuple[float, int]] = {}
            cur_t = int(times[num_idx[0]])
            for idx in num_idx.tolist():
                ti = int(times[idx])
                if ti > cur_t:
                    for pc, (zs, cnt) in pending.items():
                        last_z[pc] = zs / cnt
                    pending.clear()
                    cur_t = ti
                ci = int(codes[idx])
                zi = float(num_z[idx])
                if ci in last_z:
                    dz_ref[idx] = _math.asinh(zi - last_z[ci]) / 3.7
                    hp_ref[idx] = 1.0
                if ci in pending:
                    pending[ci] = (pending[ci][0] + zi, pending[ci][1] + 1)
                else:
                    pending[ci] = (zi, 1)
        assert np.allclose(dz_vec, dz_ref, atol=1e-6, rtol=1e-6)
        assert np.array_equal(hp_vec, hp_ref)

    # Pruned ontology CSR bit-for-bit parity (with and without remap / exclude_numeric)
    v_site = 30
    indptr = [0]
    ancs: list[int] = []
    for _ in range(v_site):
        k = int(rng.integers(0, 6))
        if k > 0:
            ancs.extend(rng.integers(0, v_site, size=k).tolist())
        indptr.append(len(ancs))
    fake_store: Any = SimpleNamespace(
        has_ontology=True,
        ontology_indptr=np.array(indptr, dtype=np.int64),
        ontology_ancestors=np.array(ancs, dtype=np.int64),
    )
    code_to_slot = np.full(v_site, -1, dtype=np.int32)
    code_to_slot[[5, 11, 17, 23]] = np.arange(4, dtype=np.int32)
    fut_c = rng.integers(0, v_site, size=80, dtype=np.int64)
    fut_t = np.sort(rng.integers(100, 9000, size=80, dtype=np.int64))
    fut_q = np.where(rng.random(80) < 0.5, rng.random(80), -1.0).astype(np.float32)
    fut_z = rng.normal(0.0, 1.0, size=80).astype(np.float32)
    for remap in (None, rng.integers(0, v_site, size=v_site, dtype=np.int32)):
        for excl in (False, True):
            fc_m = remap[fut_c].astype(np.int64) if remap is not None else fut_c
            pruned = build_pruned_ontology_csr(fake_store, code_to_slot, code_remap=remap)
            r_raw = rollup_future_events_csr(
                fake_store,
                fut_codes_site=fut_c,
                fut_codes_mapped=fc_m,
                fut_times_sec=fut_t,
                fut_num_q=fut_q,
                fut_num_z=fut_z,
                code_to_slot=code_to_slot,
                code_remap=remap,
                exclude_numeric=excl,
            )
            r_fast = rollup_future_events_csr(
                fake_store,
                fut_codes_site=fut_c,
                fut_codes_mapped=fc_m,
                fut_times_sec=fut_t,
                fut_num_q=fut_q,
                fut_num_z=fut_z,
                code_to_slot=code_to_slot,
                code_remap=remap,
                exclude_numeric=excl,
                pruned_csr=pruned,
            )
            for a_raw, a_fast in zip(r_raw, r_fast, strict=True):
                assert np.array_equal(a_raw, a_fast)


def test_v5_q_hl_gauss_swa_time_rope_and_step0_readouts() -> None:
    """Verify Run B (q-HL-Gauss), Run C (2:1 Prefix-SWA + Time-RoPE), and Step 0 readouts."""
    from apollo.engine.adapt import build_llrd_optimizer
    from apollo.modeling.registry import build_model

    torch.manual_seed(9)
    rec = get_recipe(
        "unified_v4",
        size="tiny",
        backbone="causal_transformer",
        num_kv_heads=4,
        full_attn_every=2,
        swa_window=8,
        use_ada_rmsnorm=False,
        use_deep_x0_bridge=False,
        use_lm_bridge=False,
        use_time_rope_min=True,
        val_head_target="quantile",
        num_hl_bins=32,
        val_loss_weight=1.0,
        val_dt0_weight=0.25,
        dt_loss_weight=0.25,
        compile_flex=False,
    )
    spec = ModelSpec.from_dict({**rec.build_model_spec(32).to_dict(), "surv_n_targets": 4})
    assert ModelSpec.from_dict(spec.to_dict()) == spec
    model = build_model(spec)
    assert isinstance(model, ApolloFoundationModel)
    assert model.lm_bridge is None and model.val_head.target_space == "quantile"

    # Build a synthetic packed batch with dt=0 ties
    t_len = 24
    item = {
        "code": np.array([1] + list(np.random.default_rng(1).integers(3, 30, size=t_len - 1)), dtype=np.int64),
        "num_q": np.linspace(0.05, 0.95, t_len, dtype=np.float32),
        "num_z": np.linspace(-2.0, 2.0, t_len, dtype=np.float32),
        "has_num": np.array([0.0] + [1.0] * (t_len - 1), dtype=np.float32),
        "age_yrs": np.full(t_len, 55.0, dtype=np.float32),
        "dt_min": np.array([0.0, 0.0, 0.0, 15.0] * 6, dtype=np.float32),
        "time_min": np.cumsum(np.array([0.0, 0.0, 0.0, 15.0] * 6, dtype=np.float32)),
        "ts_pos_id": np.arange(t_len, dtype=np.int64),
        "is_prefix": np.array([True] + [False] * (t_len - 1), dtype=bool),
        "surv_anc_pos": np.array([4, 12], dtype=np.int64),
        "surv_c_days": np.array([10.0, 5.0], dtype=np.float32),
        "surv_next_dt": np.full((2, 4), np.inf, dtype=np.float32),
    }
    batch = collate_packed([item], fixed_total_len=32, strict_no_drop=True)
    loss, m = model(batch, surv_weight=1.0, return_metrics=True)
    assert bool(torch.isfinite(loss).item())
    assert "loss_surv_core" in m and "loss_surv_tail" in m
    loss.backward()

    # Step 0 readouts: wide structured_ep + h_last skip + warmstart s4_hlast_proj -> a_lr
    clf_s4 = DownstreamClassifier(
        model,
        readout="structured_ep",
        n_queries=16,
        attn_dq=64,
        attn_dv=32,
        warmstart_ep=True,
        structured_head_hidden_dim=192,
        structured_hlast_skip=True,
    )
    assert clf_s4.warmstarted_from_query_surv is True
    assert clf_s4.s4_hlast_skip is not None
    out_s4 = clf_s4.forward_logits(batch, frozen_backbone=True)
    assert out_s4.shape == (1,) and bool(torch.isfinite(out_s4).all().item())
    opt = build_llrd_optimizer(
        clf_s4,
        lr_backbone=2.5e-5,
        lr_head=1e-4,
        lr_attn=2.5e-5,
        llrd=0.85,
        weight_decay=0.05,
        head_weight_decay=0.0,
    )
    assert clf_s4.s4_hlast_proj is not None
    hlast_pid = id(clf_s4.s4_hlast_proj.weight)
    hlast_lr = [
        pg["lr"] for pg in opt.param_groups if any(id(p) == hlast_pid for p in pg["params"])
    ]
    assert hlast_lr == [2.5e-5]

    # Multi-prompt PromptProbe (Q=4)
    clf_pp = DownstreamClassifier(model, readout="prompt_probe", prompt_n_queries=4)
    assert clf_pp.prompt_head is not None and clf_pp.prompt_head.prompt_emb.shape == (4, 128)
    out_pp = clf_pp.forward_logits(batch, frozen_backbone=True)
    assert out_pp.shape == (1,) and bool(torch.isfinite(out_pp).all().item())
