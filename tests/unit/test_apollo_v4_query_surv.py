"""Tests for Apollo v4 (UnifiedV4, ApolloQuerySurv, Triton pooler, Prompt-Probe, LP-FT)."""

from __future__ import annotations

from pathlib import Path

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
    u3 = u.detach().clone().requires_grad_(True)
    t3 = t_p.detach().clone().requires_grad_(True)
    o3 = o_c.detach().clone().requires_grad_(True)
    q3 = q_c.detach().clone().requires_grad_(True)
    b3 = bias.detach().clone().requires_grad_(True)
    bm = (1.0 + torch.tanh(torch.randn(m_tot, k_bins) * 0.5)).detach().requires_grad_(True)
    d_v_scale = 8.0**-0.5

    eta_g = (
        torch.einsum("skd,md->smk", u3, t3) * (rank**-0.5)
        + ((o3 @ q3.t()) * d_v_scale).unsqueeze(-1) * bm.unsqueeze(0)
        + b3.unsqueeze(0)
    ).clamp(-25.0, 5.0)
    r_g = expo * torch.exp(eta_g)
    dev_g = torch.where(in_b, r_g - 1.0 - (eta_g + log_e), r_g).sum(dim=-1)
    loss_ref_g = (tw * dev_g.mean(dim=0)).mean() / nd
    loss_ref_g.backward()

    u4 = u.detach().clone().requires_grad_(True)
    t4 = t_p.detach().clone().requires_grad_(True)
    o4 = o_c.detach().clone().requires_grad_(True)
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

    # 1) Step-0 identity: FiLM scale=0, head_v=0, bin_mod=1.0
    code_emb = torch.randn(vocab_sz, h_dim)
    e0 = head._compose_query_emb(code_emb[4:6], torch.tensor([1, 5], dtype=torch.long))
    assert torch.allclose(e0, code_emb[4:6], atol=1e-6)
    _, w_q0, bm0, _ = head._project_queries(e0)
    assert torch.allclose(w_q0, torch.zeros_like(w_q0), atol=1e-6)
    assert bm0 is not None and torch.allclose(bm0, torch.ones_like(bm0), atol=1e-6)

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
