# ruff: noqa: ANN001, ANN401
"""Fused Triton Causal Null-Key Attention Pooling Kernel for ``StructuredNullKeyEP``.

Replaces multi-anchor Python loops and scatter/index_add passes with a single Flash-style
streaming Triton kernel for both:
  - ``StructuredNullKeyEP.forward_at_anchors(...)`` (multi-anchor causal pretraining)
  - ``StructuredNullKeyEP.forward(...)`` (downstream 1-anchor-per-document readout, zero-atomic bwd)

Exact mathematical equivalence (zero approximation):
  For anchor ``s`` at packed position ``anc_idx[s]`` in document ``d = anc_doc[s]``:
    ``j in [cu_seqlens[d], anc_idx[s]]`` with ``valid[j] == True``:
      ``rel_rec_j = 0.0 if is_pref[j] else max(0.0, t[anc_idx[s]] - t[j])``
      ``log_r_j   = log(1 + rel_rec_j)``
      ``bias_{j,k} = 0.0 if is_pref[j] else (-alpha[k] * log_r_j - beta[k] * (log_r_j - mu[k])^2)``
      ``z_{j,k}   = content_scores[j, k] + bias_{j,k}``
    Null sink logit: ``tau_{s,k}``
    ``Z_{s,k}     = exp(tau_{s,k}) + sum_j exp(z_{j,k}) = exp(lse_{s,k})``
    ``o_ctx[s, k] = sum_j (exp(z_{j,k} - lse_{s,k}) * v[j, k])``
    ``sink[s, k]  = exp(tau_{s,k} - lse_{s,k})``
"""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _causal_null_key_fwd_kernel(  # type: ignore[misc]
        CS_ptr,  # [N_tok, K] float32
        V_ptr,  # [N_tok, K, DV] float32
        T_ptr,  # [N_tok] float32
        PREF_ptr,  # [N_tok] int8 (1 if prefix)
        VALID_ptr,  # [N_tok] int8 (1 if valid token)
        CU_ptr,  # [B+1] int64
        ANC_IDX_ptr,  # [S] int64
        ANC_DOC_ptr,  # [S] int64
        TAU_ptr,  # [S, K] float32
        ALPHA_ptr,  # [K] float32
        BETA_ptr,  # [K] float32
        MU_ptr,  # [K] float32
        OUT_ptr,  # [S, K, DV] float32
        SINK_ptr,  # [S, K] float32
        LSE_ptr,  # [S, K] float32
        K: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        s = tl.program_id(0)
        k = tl.program_id(1)

        anc_pos = tl.load(ANC_IDX_ptr + s)
        doc_id = tl.load(ANC_DOC_ptr + s)
        doc_start = tl.load(CU_ptr + doc_id)
        t_anc = tl.load(T_ptr + anc_pos)

        tau = tl.load(TAU_ptr + s * K + k)
        alpha = tl.load(ALPHA_ptr + k)
        beta = tl.load(BETA_ptr + k)
        mu = tl.load(MU_ptr + k)

        m_i = tau
        l_i = 1.0
        dv_offs = tl.arange(0, DV)
        acc = tl.zeros([DV], dtype=tl.float32)

        n_end = anc_pos + 1
        n_offs_base = tl.arange(0, BLOCK_N)
        for j0 in range(doc_start, n_end, BLOCK_N):
            j = j0 + n_offs_base
            in_rng = j < n_end
            v_ok = tl.load(VALID_ptr + j, mask=in_rng, other=0) != 0
            mask = in_rng & v_ok

            cs = tl.load(CS_ptr + j * K + k, mask=mask, other=-1e9)
            tj = tl.load(T_ptr + j, mask=mask, other=t_anc)
            is_pref = tl.load(PREF_ptr + j, mask=mask, other=1) != 0

            rel_rec = tl.maximum(t_anc - tj, 0.0)
            rel_rec = tl.where(is_pref, 0.0, rel_rec)
            log_r = tl.log(1.0 + rel_rec)
            diff = log_r - mu
            tbias = tl.where(is_pref, 0.0, -alpha * log_r - beta * diff * diff)

            sc = tl.where(mask, cs + tbias, -1e9)
            m_blk = tl.max(sc, axis=0)
            m_new = tl.maximum(m_i, m_blk)

            scale_old = tl.exp(tl.maximum(m_i - m_new, -80.0))
            p = tl.where(mask, tl.exp(tl.maximum(sc - m_new, -80.0)), 0.0)

            l_i = l_i * scale_old + tl.sum(p, axis=0)
            v_ptrs = V_ptr + (j[:, None] * K + k) * DV + dv_offs[None, :]
            v_tile = tl.load(v_ptrs, mask=mask[:, None], other=0.0)
            acc = acc * scale_old + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        l_safe = tl.maximum(l_i, 1e-12)
        out_vec = acc / l_safe
        sink_m = tl.exp(tl.maximum(tau - m_i, -80.0)) / l_safe
        lse = m_i + tl.log(l_safe)

        tl.store(OUT_ptr + (s * K + k) * DV + dv_offs, out_vec)
        tl.store(SINK_ptr + s * K + k, sink_m)
        tl.store(LSE_ptr + s * K + k, lse)

    @triton.jit
    def _causal_null_key_bwd_kernel(  # type: ignore[misc]
        CS_ptr,
        V_ptr,
        T_ptr,
        PREF_ptr,
        VALID_ptr,
        CU_ptr,
        ANC_IDX_ptr,
        ANC_DOC_ptr,
        TAU_ptr,
        ALPHA_ptr,
        BETA_ptr,
        MU_ptr,
        OUT_ptr,
        SINK_ptr,
        LSE_ptr,
        DO_ptr,
        DSINK_ptr,
        DCS_ptr,
        DV_ptr,
        DTAU_ptr,
        DALPHA_SK_ptr,
        DBETA_SK_ptr,
        DMU_SK_ptr,
        K: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_N: tl.constexpr,
        UNIQUE_DOC: tl.constexpr,
    ) -> None:
        s = tl.program_id(0)
        k = tl.program_id(1)

        anc_pos = tl.load(ANC_IDX_ptr + s)
        doc_id = tl.load(ANC_DOC_ptr + s)
        doc_start = tl.load(CU_ptr + doc_id)
        t_anc = tl.load(T_ptr + anc_pos)

        alpha = tl.load(ALPHA_ptr + k)
        beta = tl.load(BETA_ptr + k)
        mu = tl.load(MU_ptr + k)
        sink_m = tl.load(SINK_ptr + s * K + k)
        lse = tl.load(LSE_ptr + s * K + k)
        d_sink = tl.load(DSINK_ptr + s * K + k)

        dv_offs = tl.arange(0, DV)
        o_vec = tl.load(OUT_ptr + (s * K + k) * DV + dv_offs)
        do_vec = tl.load(DO_ptr + (s * K + k) * DV + dv_offs)

        d_val = tl.sum(do_vec * o_vec, axis=0)
        d_tau = sink_m * (d_sink * (1.0 - sink_m) - d_val)
        tl.store(DTAU_ptr + s * K + k, d_tau)

        shift_const = d_val + d_sink * sink_m
        d_alpha_acc = 0.0
        d_beta_acc = 0.0
        d_mu_acc = 0.0

        n_end = anc_pos + 1
        n_offs_base = tl.arange(0, BLOCK_N)
        for j0 in range(doc_start, n_end, BLOCK_N):
            j = j0 + n_offs_base
            in_rng = j < n_end
            v_ok = tl.load(VALID_ptr + j, mask=in_rng, other=0) != 0
            mask = in_rng & v_ok

            cs = tl.load(CS_ptr + j * K + k, mask=mask, other=-1e9)
            tj = tl.load(T_ptr + j, mask=mask, other=t_anc)
            is_pref = tl.load(PREF_ptr + j, mask=mask, other=1) != 0

            rel_rec = tl.maximum(t_anc - tj, 0.0)
            rel_rec = tl.where(is_pref, 0.0, rel_rec)
            log_r = tl.log(1.0 + rel_rec)
            diff = log_r - mu
            tbias = tl.where(is_pref, 0.0, -alpha * log_r - beta * diff * diff)

            sc = cs + tbias
            p = tl.where(mask, tl.exp(tl.maximum(sc - lse, -80.0)), 0.0)

            v_ptrs = V_ptr + (j[:, None] * K + k) * DV + dv_offs[None, :]
            v_tile = tl.load(v_ptrs, mask=mask[:, None], other=0.0)

            dot_gov = tl.sum(v_tile * do_vec[None, :], axis=1)
            d_z = p * (dot_gov - shift_const)

            not_pref = mask & (~is_pref)
            d_alpha_acc += tl.sum(tl.where(not_pref, -d_z * log_r, 0.0), axis=0)
            d_beta_acc += tl.sum(tl.where(not_pref, -d_z * diff * diff, 0.0), axis=0)
            d_mu_acc += tl.sum(tl.where(not_pref, d_z * (2.0 * beta * diff), 0.0), axis=0)

            d_v_tile = p[:, None] * do_vec[None, :]
            if UNIQUE_DOC:
                tl.store(DCS_ptr + j * K + k, d_z, mask=mask)
                tl.store(
                    DV_ptr + (j[:, None] * K + k) * DV + dv_offs[None, :],
                    d_v_tile,
                    mask=mask[:, None],
                )
            else:
                tl.atomic_add(DCS_ptr + j * K + k, d_z, mask=mask)
                tl.atomic_add(
                    DV_ptr + (j[:, None] * K + k) * DV + dv_offs[None, :],
                    d_v_tile,
                    mask=mask[:, None],
                )

        tl.store(DALPHA_SK_ptr + s * K + k, d_alpha_acc)
        tl.store(DBETA_SK_ptr + s * K + k, d_beta_acc)
        tl.store(DMU_SK_ptr + s * K + k, d_mu_acc)


class _CausalNullKeyPoolFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        content_scores: torch.Tensor,
        v_ctx: torch.Tensor,
        t_all: torch.Tensor,
        is_pref_i8: torch.Tensor,
        valid_i8: torch.Tensor,
        cu_seqlens: torch.Tensor,
        anc_idx: torch.Tensor,
        anc_doc: torch.Tensor,
        tau: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        mu: torch.Tensor,
        unique_doc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cs = content_scores.contiguous()
        v = v_ctx.contiguous()
        t = t_all.contiguous()
        pref = is_pref_i8.contiguous()
        valid = valid_i8.contiguous()
        cu = cu_seqlens.contiguous()
        a_idx = anc_idx.contiguous()
        a_doc = anc_doc.contiguous()
        tau_c = tau.contiguous()
        alpha_c = alpha.contiguous()
        beta_c = beta.contiguous()
        mu_c = mu.contiguous()

        s_n = int(a_idx.numel())
        k_q = int(cs.shape[1])
        d_v = int(v.shape[2])
        dev = cs.device

        out = torch.empty((s_n, k_q, d_v), device=dev, dtype=torch.float32)
        sink = torch.empty((s_n, k_q), device=dev, dtype=torch.float32)
        lse = torch.empty((s_n, k_q), device=dev, dtype=torch.float32)

        if s_n > 0:
            _causal_null_key_fwd_kernel[(s_n, k_q)](
                cs,
                v,
                t,
                pref,
                valid,
                cu,
                a_idx,
                a_doc,
                tau_c,
                alpha_c,
                beta_c,
                mu_c,
                out,
                sink,
                lse,
                K=k_q,
                DV=d_v,
                BLOCK_N=128,
            )

        ctx.save_for_backward(
            cs, v, t, pref, valid, cu, a_idx, a_doc, tau_c, alpha_c, beta_c, mu_c, out, sink, lse
        )
        ctx.unique_doc = bool(unique_doc)
        return out.view(s_n, k_q * d_v), sink

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        d_out_flat: torch.Tensor,
        d_sink: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            cs,
            v,
            t,
            pref,
            valid,
            cu,
            a_idx,
            a_doc,
            tau_c,
            alpha_c,
            beta_c,
            mu_c,
            out,
            sink,
            lse,
        ) = ctx.saved_tensors
        s_n = int(a_idx.numel())
        _, k_q, d_v = v.shape
        dev = cs.device

        d_cs = torch.zeros_like(cs)
        d_v_t = torch.zeros_like(v)
        d_tau = torch.zeros_like(tau_c)
        d_alpha = torch.zeros_like(alpha_c)
        d_beta = torch.zeros_like(beta_c)
        d_mu = torch.zeros_like(mu_c)

        if s_n > 0:
            do = d_out_flat.contiguous().view(s_n, k_q, d_v)
            ds = d_sink.contiguous()
            d_alpha_sk = torch.empty((s_n, k_q), device=dev, dtype=torch.float32)
            d_beta_sk = torch.empty((s_n, k_q), device=dev, dtype=torch.float32)
            d_mu_sk = torch.empty((s_n, k_q), device=dev, dtype=torch.float32)

            _causal_null_key_bwd_kernel[(s_n, k_q)](
                cs,
                v,
                t,
                pref,
                valid,
                cu,
                a_idx,
                a_doc,
                tau_c,
                alpha_c,
                beta_c,
                mu_c,
                out,
                sink,
                lse,
                do,
                ds,
                d_cs,
                d_v_t,
                d_tau,
                d_alpha_sk,
                d_beta_sk,
                d_mu_sk,
                K=k_q,
                DV=d_v,
                BLOCK_N=128,
                UNIQUE_DOC=bool(ctx.unique_doc),
            )
            d_alpha = d_alpha_sk.sum(dim=0)
            d_beta = d_beta_sk.sum(dim=0)
            d_mu = d_mu_sk.sum(dim=0)

        return (
            d_cs,
            d_v_t,
            None,
            None,
            None,
            None,
            None,
            None,
            d_tau,
            d_alpha,
            d_beta,
            d_mu,
            None,
        )


def can_use_triton_pooler(x: torch.Tensor, d_v: int) -> bool:
    """Return True if the fused Triton causal null-key pooler can run on ``x``."""
    return HAS_TRITON and x.is_cuda and d_v > 0 and (d_v & (d_v - 1)) == 0 and d_v <= 128


def causal_null_key_pool_triton(
    content_scores: torch.Tensor,
    v_ctx: torch.Tensor,
    t_all: torch.Tensor,
    is_pref: torch.Tensor,
    valid: torch.Tensor,
    cu_seqlens: torch.Tensor,
    anc_idx: torch.Tensor,
    anc_doc: torch.Tensor,
    tau: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    mu: torch.Tensor,
    *,
    unique_doc: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused Triton causal null-key pooling and return ``(o_ctx, sink_mass, log_norm)``."""
    o_ctx, sink_mass = _CausalNullKeyPoolFn.apply(
        content_scores.float(),
        v_ctx.float(),
        t_all.float(),
        is_pref.to(torch.int8),
        valid.to(torch.int8),
        cu_seqlens.long(),
        anc_idx.long(),
        anc_doc.long(),
        tau.float(),
        alpha.float(),
        beta.float(),
        mu.float(),
        bool(unique_doc),
    )
    s_n = int(anc_idx.numel())
    k_q = int(content_scores.shape[1])
    d_v = int(v_ctx.shape[2])
    log_norm = 0.5 * torch.log1p((o_ctx.view(s_n, k_q, d_v) ** 2).sum(dim=-1))
    return o_ctx, sink_mass, log_norm
