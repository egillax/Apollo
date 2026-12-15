"""Packed causal GQA Transformer backbone with RoPE, Time-ALiBi FlexAttention, and ResFormer."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from apollo.core.errors import SpecError
from apollo.core.specs import ModelSpec
from apollo.modeling.embeddings import RMSNorm


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU MLP."""
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(g) * u))


def rope_cos_sin(
    pos_ids: torch.Tensor, head_dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE ``(cos, sin)`` tables for packed ``pos_ids`` ``[1, T]``."""
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, head_dim, 2, device=pos_ids.device, dtype=torch.float32) / head_dim)
    )
    angles = pos_ids.float().unsqueeze(-1) * inv_freq
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


def age_rope_cos_sin(age_days: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FEMR continuous Age-RoPE ``(cos, sin)`` over patient age in days ``[1, T]``.

    Matches ``femr/models/transformer.py:fixed_pos_embedding``:
      ``inv_freq = 1.0 / (10000 ** linspace(0, 2, head_dim // 2))`` spanning ``[1, 1e-8]`` rad/day
      so rotary inner products encode exact elapsed calendar time ``age_j - age_i`` across a
      100-year lifespan.
    """
    inv_freq = 1.0 / (
        10000.0
        ** torch.linspace(
            0.0, 2.0, steps=head_dim // 2, device=age_days.device, dtype=torch.float32
        )
    )
    angles = age_days.float().unsqueeze(-1) * inv_freq
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


def time_rope_min_cos_sin(
    time_min: torch.Tensor, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute minute-to-century continuous Time-RoPE ``(cos, sin)`` over ``time_min`` ``[1, T]``.

    Periods are log-spaced from 15 minutes (ICU q15m vitals) to 100 years (longitudinal GP),
    so rotary inner products encode exact elapsed physical time ``t_j - t_i`` across 7 orders of
    magnitude and assign identical phase to simultaneous ``dt = 0`` events.
    """
    min_period = 15.0
    max_period = 100.0 * 365.25 * 1440.0
    periods = torch.logspace(
        math.log10(min_period),
        math.log10(max_period),
        steps=head_dim // 2,
        device=time_min.device,
        dtype=torch.float32,
    )
    inv_freq = (2.0 * math.pi) / periods
    angles = time_min.float().unsqueeze(-1) * inv_freq
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to query or key tensor ``[B, H, T, D]``."""
    d2 = x.shape[-1] // 2
    rot = torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)
    return (x * cos.to(x.dtype)) + (rot * sin.to(x.dtype))


class FlexGQAAttention(nn.Module):
    """Packed GQA with QK-Norm, RoPE, optional ResFormer Layer-0 ``v0``, and Time-ALiBi."""

    time_slopes: torch.Tensor | None

    def __init__(self, spec: ModelSpec, *, use_time_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = spec.num_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.hidden_size // spec.num_heads
        self.use_time_bias = bool(use_time_bias)
        self.use_rope = bool(spec.use_rope)
        self.enable_gqa = self.num_heads != self.num_kv_heads
        self.use_resformer = bool(spec.use_resformer)
        self.learnable_time_slopes = bool(spec.learnable_time_slopes) and self.use_time_bias
        self.use_prefix_exempt_alibi = bool(spec.use_prefix_exempt_alibi) and self.use_time_bias

        self.q_proj = nn.Linear(spec.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, spec.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.drop = nn.Dropout(spec.dropout) if spec.dropout > 0.0 else nn.Identity()

        if self.use_resformer:
            self.v_res_logit: nn.Parameter | None = nn.Parameter(
                torch.tensor(math.log(0.25 / 0.75), dtype=torch.float32)
            )
        else:
            self.register_parameter("v_res_logit", None)

        if self.use_time_bias:
            if (
                self.use_prefix_exempt_alibi
                and self.num_heads >= 4
                and not self.learnable_time_slopes
            ):
                n_zero = 2
                slopes_rest = torch.logspace(
                    math.log10(0.005),
                    math.log10(1.5),
                    self.num_heads - n_zero,
                    dtype=torch.float32,
                )
                slopes_init = torch.cat([torch.zeros(n_zero, dtype=torch.float32), slopes_rest])
            else:
                slopes_init = torch.logspace(
                    math.log10(0.005), math.log10(1.5), self.num_heads, dtype=torch.float32
                )
            if self.learnable_time_slopes:
                self.time_slopes_raw: nn.Parameter | None = nn.Parameter(
                    torch.log(torch.expm1(slopes_init.clamp(min=1e-4)))
                )
                self.register_buffer("time_slopes", None, persistent=False)
            else:
                self.register_parameter("time_slopes_raw", None)
                self.register_buffer("time_slopes", slopes_init, persistent=True)
        else:
            self.register_parameter("time_slopes_raw", None)
            self.register_buffer("time_slopes", None, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask: Any,  # noqa: ANN401
        time_1d: torch.Tensor | None,
        flex_fn: Any,  # noqa: ANN401
        v0: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        is_prefix_1d: torch.Tensor | None = None,
        tie_key_age: torch.Tensor | None = None,
        tie_tgt_age: torch.Tensor | None = None,
        swa_window: int = 0,
    ) -> torch.Tensor:
        """Run packed causal attention with document isolation and Time-ALiBi decay."""
        b_sz, t_len, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b_sz, t_len, self.num_heads, self.head_dim)).transpose(
            1, 2
        )
        k = self.k_norm(
            self.k_proj(x).view(b_sz, t_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(x).view(b_sz, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_resformer and v0 is not None and self.v_res_logit is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)

        if self.use_rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        slopes: torch.Tensor | None = None
        if self.use_time_bias and time_1d is not None:
            if self.time_slopes_raw is not None:
                slopes = F.softplus(self.time_slopes_raw.float())
            elif self.time_slopes is not None:
                slopes = self.time_slopes

        if q.device.type != "cuda" or flex_fn is flex_attention:
            if q.device.type == "cuda" and t_len > 4096:
                raise SpecError(
                    f"Uncompiled dense SDPA fallback on CUDA at T={t_len} (>4096) would OOM "
                    "allocating [1, H, T, T]. Enable compile_flex=True or set pack_tokens <= 4096."
                )
            # Exact document-isolated causal + Time-ALiBi SDPA fallback for CPU/MPS or
            # short uncompiled debug runs (full autograd backward, zero uncompiled flex warnings).
            if doc_ids is not None:
                same_doc = doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0)
            else:
                same_doc = torch.ones((t_len, t_len), dtype=torch.bool, device=q.device)
            allowed = same_doc & torch.tril(
                torch.ones((t_len, t_len), dtype=torch.bool, device=q.device)
            )
            if swa_window > 0:
                idx = torch.arange(t_len, device=q.device)
                in_win = (idx.unsqueeze(1) - idx.unsqueeze(0)) < int(swa_window)
                if is_prefix_1d is not None:
                    in_win = in_win | is_prefix_1d.unsqueeze(0)
                allowed = allowed & in_win
            if tie_key_age is not None and tie_tgt_age is not None:
                # Exact Delphi/model.py mask_ties=True: mask co-occurring tokens sharing target age,
                # falling back to self-attention (diagonal) if a row has no strictly earlier key.
                untied = allowed & (tie_key_age.unsqueeze(0) != tie_tgt_age.unsqueeze(1))
                empty_row = ~untied.any(dim=-1, keepdim=True)
                diag = torch.eye(t_len, dtype=torch.bool, device=q.device)
                allowed = untied | (empty_row & diag)
            if slopes is not None and time_1d is not None:
                dt = torch.clamp(time_1d.unsqueeze(1) - time_1d.unsqueeze(0), min=0.0)
                if self.use_prefix_exempt_alibi and is_prefix_1d is not None:
                    dt = dt.masked_fill(is_prefix_1d.unsqueeze(0), 0.0)
                bias = -slopes.view(1, self.num_heads, 1, 1) * torch.log1p(dt).view(
                    1, 1, t_len, t_len
                )
                attn_mask = bias.masked_fill(~allowed.view(1, 1, t_len, t_len), float("-inf")).to(
                    q.dtype
                )
            else:
                attn_mask = allowed.view(1, 1, t_len, t_len)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, enable_gqa=self.enable_gqa
            )
        elif slopes is not None and time_1d is not None:
            if self.use_prefix_exempt_alibi and is_prefix_1d is not None:

                def score_mod(
                    score: torch.Tensor,
                    b: torch.Tensor,
                    h: torch.Tensor,
                    q_idx: torch.Tensor,
                    kv_idx: torch.Tensor,
                ) -> torch.Tensor:
                    dt = torch.clamp(time_1d[q_idx] - time_1d[kv_idx], min=0.0)
                    dt = torch.where(is_prefix_1d[kv_idx], torch.zeros_like(dt), dt)
                    return score - slopes[h] * torch.log1p(dt)
            else:

                def score_mod(
                    score: torch.Tensor,
                    b: torch.Tensor,
                    h: torch.Tensor,
                    q_idx: torch.Tensor,
                    kv_idx: torch.Tensor,
                ) -> torch.Tensor:
                    dt = torch.clamp(time_1d[q_idx] - time_1d[kv_idx], min=0.0)
                    return score - slopes[h] * torch.log1p(dt)

            y = flex_fn(
                q, k, v, score_mod=score_mod, block_mask=block_mask, enable_gqa=self.enable_gqa
            )
        else:
            y = flex_fn(q, k, v, block_mask=block_mask, enable_gqa=self.enable_gqa)

        y = y.transpose(1, 2).contiguous().view(b_sz, t_len, -1)
        return self.drop(self.o_proj(y))


class TransformerBlock(nn.Module):
    """Pre-norm causal Transformer block with FlexGQAAttention and SwiGLU."""

    def __init__(self, spec: ModelSpec, *, use_time_bias: bool = True) -> None:
        super().__init__()
        self.norm1 = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.attn = FlexGQAAttention(spec, use_time_bias=use_time_bias)
        self.norm2 = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.mlp = SwiGLU(spec.hidden_size, spec.intermediate_size, dropout=spec.dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask: Any,  # noqa: ANN401
        time_1d: torch.Tensor | None,
        flex_fn: Any,  # noqa: ANN401
        cu_seqlens: torch.Tensor | None = None,
        c_t: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        dt_min: torch.Tensor | None = None,
        is_prefix_1d: torch.Tensor | None = None,
        tie_key_age: torch.Tensor | None = None,
        tie_tgt_age: torch.Tensor | None = None,
        swa_window: int = 0,
    ) -> torch.Tensor:
        """Apply attention + SwiGLU residual block."""
        del cu_seqlens, c_t, dt_min
        x = x + self.attn(
            self.norm1(x),
            cos,
            sin,
            block_mask,
            time_1d,
            flex_fn,
            v0=v0,
            doc_ids=doc_ids,
            is_prefix_1d=is_prefix_1d,
            tie_key_age=tie_key_age,
            tie_tgt_age=tie_tgt_age,
            swa_window=swa_window,
        )
        x = x + self.mlp(self.norm2(x))
        return x


def build_causal_doc_mask(
    doc_id: torch.Tensor,
    t_len: int,
    *,
    compile_mask: bool,
    tie_key_age: torch.Tensor | None = None,
    tie_tgt_age: torch.Tensor | None = None,
    tie_has_earlier: torch.Tensor | None = None,
    swa_window: int = 0,
    is_prefix_1d: torch.Tensor | None = None,
) -> Any:  # noqa: ANN401
    """Build document-isolated causal (optional tie-masked or prefix-exempt SWA) block mask."""
    if tie_key_age is not None and tie_tgt_age is not None and tie_has_earlier is not None:

        def mask_mod_ties(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            base = (doc_id[q_idx] == doc_id[kv_idx]) & (q_idx >= kv_idx)
            untied = base & (tie_key_age[kv_idx] != tie_tgt_age[q_idx])
            return untied | ((~tie_has_earlier[q_idx]) & (q_idx == kv_idx))

        return create_block_mask(
            mask_mod_ties,
            B=1,
            H=None,
            Q_LEN=t_len,
            KV_LEN=t_len,
            device=doc_id.device,
            _compile=compile_mask,
        )

    if swa_window > 0:
        win = int(swa_window)
        if is_prefix_1d is not None:

            def mask_mod_swa_pref(
                b: torch.Tensor,
                h: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx: torch.Tensor,
            ) -> torch.Tensor:
                base = (doc_id[q_idx] == doc_id[kv_idx]) & (q_idx >= kv_idx)
                return base & (((q_idx - kv_idx) < win) | is_prefix_1d[kv_idx])

            return create_block_mask(
                mask_mod_swa_pref,
                B=1,
                H=None,
                Q_LEN=t_len,
                KV_LEN=t_len,
                device=doc_id.device,
                _compile=compile_mask,
            )

        def mask_mod_swa(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            return (doc_id[q_idx] == doc_id[kv_idx]) & (q_idx >= kv_idx) & ((q_idx - kv_idx) < win)

        return create_block_mask(
            mask_mod_swa,
            B=1,
            H=None,
            Q_LEN=t_len,
            KV_LEN=t_len,
            device=doc_id.device,
            _compile=compile_mask,
        )

    def mask_mod(
        b: torch.Tensor,
        h: torch.Tensor,
        q_idx: torch.Tensor,
        kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        return (doc_id[q_idx] == doc_id[kv_idx]) & (q_idx >= kv_idx)

    return create_block_mask(
        mask_mod,
        B=1,
        H=None,
        Q_LEN=t_len,
        KV_LEN=t_len,
        device=doc_id.device,
        _compile=compile_mask,
    )


class CausalTransformerBackbone(nn.Module):
    """Pure packed causal GQA Transformer backbone (works on both CPU and CUDA without fla)."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.hidden_size = spec.hidden_size
        self.head_dim = spec.hidden_size // spec.num_heads
        self.layers = nn.ModuleList(
            [
                TransformerBlock(spec, use_time_bias=spec.use_time_bias)
                for _ in range(spec.num_layers)
            ]
        )
        if spec.use_resformer:
            self.v0_norm: RMSNorm | None = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.v0_proj: nn.Linear | None = nn.Linear(
                spec.hidden_size, spec.num_kv_heads * self.head_dim, bias=False
            )
        else:
            self.v0_norm = None
            self.v0_proj = None
        if spec.use_deep_x0_bridge:
            self.x0_mix_norm: RMSNorm | None = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.x0_res_scale: nn.Parameter | None = nn.Parameter(
                torch.ones(spec.num_layers, spec.hidden_size, dtype=torch.float32)
            )
            self.x0_in_scale: nn.Parameter | None = nn.Parameter(
                torch.zeros(spec.num_layers, spec.hidden_size, dtype=torch.float32)
            )
        else:
            self.x0_mix_norm = None
            self.register_parameter("x0_res_scale", None)
            self.register_parameter("x0_in_scale", None)
        self.final_norm = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self._compiled_flex: Any = None

    def _get_flex_fn(self, device: torch.device) -> Any:  # noqa: ANN401
        if self.spec.compile_flex and device.type == "cuda":
            if self._compiled_flex is None:
                self._compiled_flex = torch.compile(flex_attention)
            return self._compiled_flex
        return flex_attention

    def forward_packed(
        self,
        x0: torch.Tensor,
        *,
        time_min: torch.Tensor,
        ts_pos_id: torch.Tensor,
        cu_seqlens: torch.Tensor,
        doc_ids: torch.Tensor,
        c_t: torch.Tensor | None = None,
        dt_min: torch.Tensor | None = None,
        is_prefix_1d: torch.Tensor | None = None,
        age_days: torch.Tensor | None = None,
        tie_key_age: torch.Tensor | None = None,
        tie_tgt_age: torch.Tensor | None = None,
        tie_has_earlier: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run packed causal Transformer forward pass."""
        b_sz, t_len, _ = x0.shape
        if self.spec.use_time_rope_min:
            cos, sin = time_rope_min_cos_sin(time_min, self.head_dim)
        elif self.spec.use_age_rope and age_days is not None:
            cos, sin = age_rope_cos_sin(age_days, self.head_dim)
        else:
            rope_theta = (
                500_000.0
                if (self.spec.use_prefix_exempt_alibi and self.spec.rope_theta == 10_000.0)
                else self.spec.rope_theta
            )
            cos, sin = rope_cos_sin(ts_pos_id, self.head_dim, rope_theta)
        compile_mask = bool(self.spec.compile_flex and x0.is_cuda)
        bm = (
            build_causal_doc_mask(
                doc_ids,
                t_len,
                compile_mask=True,
                tie_key_age=tie_key_age,
                tie_tgt_age=tie_tgt_age,
                tie_has_earlier=tie_has_earlier,
            )
            if compile_mask
            else None
        )
        swa_win = int(self.spec.swa_window)
        bm_swa = (
            build_causal_doc_mask(
                doc_ids,
                t_len,
                compile_mask=True,
                swa_window=swa_win,
                is_prefix_1d=is_prefix_1d,
            )
            if (compile_mask and swa_win > 0 and tie_key_age is None)
            else None
        )
        flex_fn = self._get_flex_fn(x0.device)
        time_1d = time_min[0].float()

        v0: torch.Tensor | None = None
        if self.v0_norm is not None and self.v0_proj is not None:
            v0 = (
                self.v0_proj(self.v0_norm(x0))
                .view(b_sz, t_len, self.spec.num_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
        x0_norm = self.x0_mix_norm(x0) if self.x0_mix_norm is not None else None

        n_layers = len(self.layers)
        x = x0
        for idx, layer in enumerate(self.layers):
            if (
                x0_norm is not None
                and self.x0_res_scale is not None
                and self.x0_in_scale is not None
            ):
                x = (
                    x.float() * self.x0_res_scale[idx].float()
                    + x0_norm.float() * self.x0_in_scale[idx].float()
                ).to(x.dtype)
            is_global = (
                swa_win <= 0
                or ((idx + 1) % self.spec.full_attn_every == 0)
                or (idx == n_layers - 1)
            )
            x = layer(
                x,
                cos=cos,
                sin=sin,
                block_mask=bm if is_global else bm_swa,
                time_1d=time_1d,
                flex_fn=flex_fn,
                cu_seqlens=cu_seqlens,
                c_t=c_t,
                v0=v0,
                doc_ids=doc_ids,
                dt_min=dt_min,
                is_prefix_1d=is_prefix_1d,
                tie_key_age=tie_key_age,
                tie_tgt_age=tie_tgt_age,
                swa_window=0 if is_global else swa_win,
            )
        return self.final_norm(x)
