"""Paper-faithful EveryQuery (Chandak, McDermott et al., ICML 2026 / arXiv:2603.07900).

Implements task-conditioned promptable EHR querying:
  - Encodes causal patient history up to anchor ``t*``
  - Conditions structured query tokens ``q = (target_code, horizon_days)`` via block-chunked
    strictly causal prefix cross-attention over tokens ``<= t*`` in the same patient document
  - Predicts occurrence probability ``P(event | x, q)`` and censoring probability ``P(cens | x, q)``
    with the exact censored-masked BCE loss:
      ``L_occurs = mean((1 - y_cens) * BCE(y_hat_occ, y_occ))``
  - Enables 1-pass zero-shot clinical querying across arbitrary codes and horizons.
"""

from __future__ import annotations

from typing import Literal, overload

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from apollo.core.specs import PAD_ID, ModelSpec
from apollo.modeling.backbones import build_backbone
from apollo.modeling.embeddings import ContinuousInputEmbedding, RMSNorm, TimePLR
from apollo.modeling.objectives._utils import chunked_lm_cross_entropy_sum, zero_params_touch
from apollo.modeling.packing import PackedBatch


class EveryQueryHead(nn.Module):
    """Causal prefix cross-attention query decoder with occurrence & censoring MLP heads."""

    def __init__(
        self, hidden_size: int, *, num_heads: int = 4, query_chunk_size: int = 256
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = max(1, int(num_heads))
        if self.hidden_size % self.num_heads != 0:
            self.num_heads = 1
        self.head_dim = self.hidden_size // self.num_heads
        self.query_chunk_size = max(16, int(query_chunk_size))

        # Structured query encoding: target code + log-horizon + query block role vector
        self.horizon_mlp = nn.Sequential(
            nn.Linear(2, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.query_block_vec = nn.Parameter(torch.randn(1, self.hidden_size) * 0.02)

        self.q_norm = RMSNorm(self.hidden_size)
        self.kv_norm = RMSNorm(self.hidden_size)
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.out_norm = RMSNorm(self.hidden_size)
        self.occurs_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_size // 2, 1),
        )
        self.cens_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_size // 2, 1),
        )

    def forward_queries(
        self,
        h: torch.Tensor,
        batch: PackedBatch,
        code_emb_weight: torch.Tensor,
        *,
        anc_idx: torch.Tensor,
        q_doc_id: torch.Tensor,
        target_code: torch.Tensor,
        horizon_days: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(logit_occurs, logit_cens)`` of shape ``[Q]`` with strict causal masking.

        Runs in FP32 with query-block chunking (``<= query_chunk_size``) so peak cross-attention
        VRAM stays bounded at <150 MB even for ``T = 32768..98304`` packs.
        """
        h_2d = h[0].float()  # [T, H]
        t_len = h_2d.shape[0]
        q_len = int(anc_idx.numel())
        dev = h_2d.device
        if q_len == 0:
            empty = h_2d.new_zeros(0)
            return empty, empty

        # Disable outer BF16 autocast so projections & cross-attn softmax always run in FP32
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            c_safe = target_code.clamp(0, code_emb_weight.shape[0] - 1)
            c_emb = code_emb_weight[c_safe].float()
            h_f = horizon_days.float().clamp(min=1e-3)
            h_feat = torch.stack([torch.log1p(h_f) / 10.0, h_f.clamp(max=3650.0) / 3650.0], dim=-1)
            q_in = c_emb + self.horizon_mlp(h_feat) + self.query_block_vec.float()

            q_all = (
                self.q_proj(self.q_norm(q_in))
                .view(q_len, self.num_heads, self.head_dim)
                .transpose(0, 1)
            )  # [nh, Q, D]
            kv_in = self.kv_norm(h_2d)
            k_v = (
                self.k_proj(kv_in).view(t_len, self.num_heads, self.head_dim).transpose(0, 1)
            )  # [nh, T, D]
            v_v = (
                self.v_proj(kv_in).view(t_len, self.num_heads, self.head_dim).transpose(0, 1)
            )  # [nh, T, D]

            t_arange = torch.arange(t_len, device=dev).unsqueeze(0)  # [1, T]
            scale = self.head_dim**-0.5

            def _attn_block(
                q_blk: torch.Tensor,
                k_t: torch.Tensor,
                v_t: torch.Tensor,
                doc_sub: torch.Tensor,
                anc_sub: torch.Tensor,
            ) -> torch.Tensor:
                same_doc = batch.doc_id.unsqueeze(0) == doc_sub.unsqueeze(1)  # [qc, T]
                causal_ok = t_arange <= anc_sub.unsqueeze(1)  # [qc, T]
                allowed = same_doc & causal_ok
                scores = torch.matmul(q_blk, k_t.transpose(-2, -1)) * scale
                scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
                attn = F.softmax(scores, dim=-1)
                return (
                    torch.matmul(attn, v_t)
                    .transpose(0, 1)
                    .contiguous()
                    .view(q_blk.shape[1], self.hidden_size)
                )

            use_ckpt = (
                torch.is_grad_enabled()
                and q_len > self.query_chunk_size
                and (q_all.requires_grad or k_v.requires_grad or v_v.requires_grad)
            )
            ctx_chunks: list[torch.Tensor] = []
            for q0 in range(0, q_len, self.query_chunk_size):
                q1 = min(q_len, q0 + self.query_chunk_size)
                q_blk = q_all[:, q0:q1, :]  # [nh, qc, D]
                if use_ckpt:
                    ctx_b = checkpoint(
                        _attn_block,
                        q_blk,
                        k_v,
                        v_v,
                        q_doc_id[q0:q1],
                        anc_idx[q0:q1],
                        use_reentrant=False,
                    )
                else:
                    ctx_b = _attn_block(q_blk, k_v, v_v, q_doc_id[q0:q1], anc_idx[q0:q1])
                ctx_chunks.append(ctx_b)

            ctx = torch.cat(ctx_chunks, dim=0) if len(ctx_chunks) > 1 else ctx_chunks[0]
            z_q = self.out_norm(q_in + self.o_proj(ctx) + h_2d[anc_idx])
            logit_occ = self.occurs_head(z_q).squeeze(-1)
            logit_cens = self.cens_head(z_q).squeeze(-1)
        return logit_occ, logit_cens

    def forward_loss(
        self,
        h: torch.Tensor,
        batch: PackedBatch,
        code_emb_weight: torch.Tensor,
        *,
        cens_weight: float = 0.25,
    ) -> tuple[torch.Tensor, float, float]:
        """Compute exact arXiv:2603.07900 masked occurrence BCE + censoring BCE."""
        if (
            batch.eq_anc_idx is None
            or batch.eq_doc_id is None
            or batch.eq_target_code is None
            or batch.eq_horizon_days is None
            or batch.eq_y_occurs is None
            or batch.eq_y_cens is None
            or batch.eq_anc_idx.numel() == 0
        ):
            zero = zero_params_touch(h, self)
            return zero, 0.0, 0.0

        logit_occ, logit_cens = self.forward_queries(
            h,
            batch,
            code_emb_weight,
            anc_idx=batch.eq_anc_idx,
            q_doc_id=batch.eq_doc_id,
            target_code=batch.eq_target_code,
            horizon_days=batch.eq_horizon_days,
        )
        y_occ = batch.eq_y_occurs.float()
        y_cens = batch.eq_y_cens.float()
        uncens = (1.0 - y_cens).clamp(0.0, 1.0)
        bce_occ_vec = F.binary_cross_entropy_with_logits(logit_occ, y_occ, reduction="none")
        loss_occ = (uncens * bce_occ_vec).sum() / uncens.sum().clamp(min=1.0)
        loss_cens = F.binary_cross_entropy_with_logits(logit_cens, y_cens, reduction="mean")
        total = loss_occ + float(cens_weight) * loss_cens
        return total, float(loss_occ.detach()), float(loss_cens.detach())


class EveryQueryFoundationModel(nn.Module):
    """Promptable EveryQuery foundation model supporting 1-pass zero-shot clinical queries."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.time_plr = TimePLR(d_c=spec.time_dim)
        self.input_emb = ContinuousInputEmbedding(
            spec.vocab_size,
            spec.hidden_size,
            time_dim=spec.time_dim,
            film_alpha_beta=spec.film_alpha_beta,
        )
        self.backbone = build_backbone(spec)
        self.query_head = EveryQueryHead(spec.hidden_size, num_heads=spec.num_heads)
        self.lm_head: nn.Linear | None = (
            nn.Linear(spec.hidden_size, spec.vocab_size, bias=False)
            if spec.every_query_lm_weight > 0.0
            else None
        )
        if self.lm_head is not None and not spec.untie_lm_head:
            self.lm_head.weight = self.input_emb.code_emb.weight
        self.surv_head: nn.Module | None = None

    @overload
    def encode(self, batch: PackedBatch, *, return_x0: Literal[False] = False) -> torch.Tensor: ...

    @overload
    def encode(
        self, batch: PackedBatch, *, return_x0: Literal[True]
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode(
        self, batch: PackedBatch, *, return_x0: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode packed causal patient histories."""
        c_t = self.time_plr(batch.dt_min, batch.age_yrs)
        x0 = self.input_emb(batch, c_t)
        h = self.backbone.forward_packed(
            x0,
            time_min=batch.time_min,
            ts_pos_id=batch.ts_pos_id,
            cu_seqlens=batch.cu_seqlens,
            doc_ids=batch.doc_id,
            c_t=c_t,
            dt_min=batch.dt_min,
            is_prefix_1d=batch.is_prefix[0],
        )
        if return_x0:
            return h, x0
        return h

    def forward(
        self, batch: PackedBatch, *, surv_weight: float = 1.0
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """DDP-compatible pretraining forward entrypoint."""
        return self.pretrain_loss(batch, surv_weight=surv_weight)

    def pretrain_loss(
        self, batch: PackedBatch, *, surv_weight: float = 1.0
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute EveryQuery masked occurrence + censoring BCE loss (+ optional LM aux)."""
        del surv_weight
        h = self.encode(batch)
        n_tok = float(int(((batch.code[0] != PAD_ID) & (~batch.is_prefix[0])).sum().item()))
        loss_q, l_occ, l_cens = self.query_head.forward_loss(
            h,
            batch,
            self.input_emb.code_emb.weight,
            cens_weight=self.spec.every_query_cens_weight,
        )
        total = loss_q
        l_code = 0.0
        if self.lm_head is not None and self.spec.every_query_lm_weight > 0.0:
            tgt = batch.code[0, 1:]
            keep = (tgt != PAD_ID) & (batch.position_ids[0, 1:] != 0) & (~batch.is_prefix[0, 1:])
            n_k = int(keep.sum().item())
            if n_k > 0:
                lc_t = chunked_lm_cross_entropy_sum(
                    self.lm_head, h[0, :-1][keep], tgt[keep]
                ) / float(n_k)
                total = total + float(self.spec.every_query_lm_weight) * lc_t
                l_code = float(lc_t.detach())
            else:
                total = total + zero_params_touch(h, self.lm_head)

        return total, {
            "loss_total": float(total.detach()),
            "loss_event": l_code,
            "loss_code": l_code,
            "loss_val": 0.0,
            "loss_dt": 0.0,
            "loss_surv": l_occ,
            "loss_cens": l_cens,
            "n_tok": n_tok,
        }

    @torch.no_grad()
    def predict_query_risk(
        self,
        batch: PackedBatch,
        *,
        target_codes: list[int] | torch.Tensor,
        horizon_days: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """1-pass zero-shot query prediction ``(p_occurs [B, M], p_cens [B, M])``."""
        dev = batch.code.device
        with torch.amp.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
        ):
            h = self.encode(batch)
        b_sz = int(batch.last_idx.numel())
        tc = torch.as_tensor(target_codes, dtype=torch.long, device=dev)
        m_q = int(tc.numel())
        anc_rep = batch.last_idx.repeat_interleave(m_q)
        doc_rep = torch.arange(b_sz, device=dev, dtype=torch.long).repeat_interleave(m_q)
        code_rep = tc.repeat(b_sz)
        hor_rep = torch.full((b_sz * m_q,), float(horizon_days), device=dev, dtype=torch.float32)

        logit_occ, logit_cens = self.query_head.forward_queries(
            h,
            batch,
            self.input_emb.code_emb.weight,
            anc_idx=anc_rep,
            q_doc_id=doc_rep,
            target_code=code_rep,
            horizon_days=hor_rep,
        )
        return (
            torch.sigmoid(logit_occ).view(b_sz, m_q),
            torch.sigmoid(logit_cens).view(b_sz, m_q),
        )
