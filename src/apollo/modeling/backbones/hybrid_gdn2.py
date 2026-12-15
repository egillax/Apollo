"""3:1 GatedDeltaNet-2 + Time-ALiBi FlexAttention hybrid backbone with AdaRMSNorm & ResFormer."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from apollo.core.errors import DataError, MissingDependencyError
from apollo.core.specs import ModelSpec
from apollo.modeling.backbones.causal_transformer import (
    SwiGLU,
    TransformerBlock,
    age_rope_cos_sin,
    build_causal_doc_mask,
    rope_cos_sin,
    time_rope_min_cos_sin,
)
from apollo.modeling.embeddings import AdaRMSNorm, RMSNorm


class ContinuousTimeGatedDeltaNet2(nn.Module):
    """Continuous-Time GatedDeltaNet-2 (v3 A1) using fused ``fla`` ``chunk_gdn2`` kernels.

    Eliminates simultaneous-panel erasure (``dt_min == 0 => g == 0 => exp(g) == 1.0``) and
    removes ``short_conv`` smearing across order-permuted same-timestamp panels.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        expand_v: float = 2.0,
        allow_neg_eigval: bool = True,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        try:
            import fla.layers as fla_layers
        except ImportError as exc:
            raise MissingDependencyError(
                "ContinuousTimeGatedDeltaNet2 requires 'flash-linear-attention'. "
                "Install with: pip install 'ohdsi-apollo[fla]' "
                "(or use backbone='causal_transformer')."
            ) from exc

        self.inner = fla_layers.GatedDeltaNet2(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            expand_v=float(expand_v),
            use_short_conv=False,
            allow_neg_eigval=allow_neg_eigval,
            mode="chunk",
            layer_idx=layer_idx,
        )
        with torch.no_grad():
            rates = torch.logspace(
                math.log10(0.02), math.log10(1.5), num_heads, dtype=torch.float32
            )
            self.inner.A_log.copy_(torch.log(rates))

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        dt_min: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run exact continuous-time log-decay GatedDeltaNet-2 with packed ``cu_seqlens``."""
        from fla.ops.gdn2.chunk import chunk_gdn2
        from fla.ops.gdn2.fused_recurrent import fused_recurrent_gdn2

        m = self.inner
        b_sz, t_len, _ = hidden_states.shape
        q = F.silu(m.q_proj(hidden_states))
        k = F.silu(m.k_proj(hidden_states))
        v = F.silu(m.v_proj(hidden_states))

        g = F.softplus(m.f_proj(hidden_states).float() + m.dt_bias.float())
        if dt_min is not None:
            dt_s = (torch.log1p(dt_min.float().clamp(min=0.0)) * 0.25).unsqueeze(-1)
            g = g * dt_s
        b = m.b_proj(hidden_states).sigmoid()
        w = m.w_proj(hidden_states).sigmoid()

        q = q.view(b_sz, t_len, m.num_heads, m.head_k_dim)
        k = k.view(b_sz, t_len, m.num_heads, m.head_k_dim)
        g = g.view(b_sz, t_len, m.num_heads, m.head_k_dim)
        v = v.view(b_sz, t_len, m.num_v_heads, m.head_v_dim)
        b = b.view(b_sz, t_len, m.num_heads, m.head_k_dim)
        w = w.view(b_sz, t_len, m.num_v_heads, m.head_v_dim)
        g = (-m.A_log.float().exp().view(1, 1, m.num_heads, 1) * g).clamp(min=-5.0, max=0.0)

        if m.allow_neg_eigval:
            b = b * 2.0

        use_chunk = torch.is_grad_enabled() or self.training or (t_len > 64)
        if use_chunk:
            o, _ = chunk_gdn2(
                q=q,
                k=k,
                v=v,
                g=g,
                b=b,
                w=w,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )
        else:
            o, _ = fused_recurrent_gdn2(
                q=q,
                k=k,
                v=v,
                g=g,
                b=b,
                w=w,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )

        gate_out = m.g_proj(hidden_states).view(b_sz, t_len, m.num_v_heads, m.head_v_dim)
        o = m.o_norm(o, gate_out).reshape(b_sz, t_len, m.value_dim)
        return m.o_proj(o)


class GatedDeltaNet2Block(nn.Module):
    """O(L) GatedDeltaNet-2 block with Continuous-Time AdaRMSNorm and SwiGLU MLP."""

    def __init__(self, spec: ModelSpec, *, layer_idx: int) -> None:
        super().__init__()
        self.use_ct_gdn2 = bool(spec.use_ct_gdn2)
        self.use_ada_rmsnorm = bool(spec.use_ada_rmsnorm)
        self.norm1: nn.Module = (
            AdaRMSNorm(spec.hidden_size, cond_dim=spec.time_dim, eps=spec.rms_norm_eps)
            if self.use_ada_rmsnorm
            else RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        )
        n_heads = max(2, spec.hidden_size // 128)
        h_dim = spec.hidden_size // n_heads
        if self.use_ct_gdn2:
            self.mixer: nn.Module = ContinuousTimeGatedDeltaNet2(
                hidden_size=spec.hidden_size,
                num_heads=n_heads,
                head_dim=h_dim,
                expand_v=float(spec.gdn_expand_v),
                allow_neg_eigval=True,
                layer_idx=layer_idx,
            )
        else:
            try:
                import fla.layers as fla_layers
            except ImportError as exc:
                raise MissingDependencyError(
                    "HybridGDN2Backbone requires 'flash-linear-attention'. "
                    "Install with: pip install 'ohdsi-apollo[fla]' "
                    "(or use backbone='causal_transformer')."
                ) from exc
            self.mixer = fla_layers.GatedDeltaNet2(
                hidden_size=spec.hidden_size,
                num_heads=n_heads,
                head_dim=h_dim,
                expand_v=float(spec.gdn_expand_v),
                allow_neg_eigval=True,
                mode="chunk",
                layer_idx=layer_idx,
            )
        self.drop: nn.Module = nn.Dropout(spec.dropout) if spec.dropout > 0.0 else nn.Identity()
        self.norm2 = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.mlp = SwiGLU(spec.hidden_size, spec.gdn_mlp_size, dropout=spec.dropout)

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
    ) -> torch.Tensor:
        """Run AdaRMSNorm -> GatedDeltaNet2 -> SwiGLU residual update."""
        del (
            cos,
            sin,
            block_mask,
            time_1d,
            flex_fn,
            v0,
            doc_ids,
            is_prefix_1d,
            tie_key_age,
            tie_tgt_age,
        )
        h = self.norm1(x, c_t) if self.use_ada_rmsnorm else self.norm1(x)
        orig_dtype = h.dtype
        if h.is_cuda and orig_dtype == torch.float32:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                if self.use_ct_gdn2:
                    res = self.mixer(h, dt_min=dt_min, cu_seqlens=cu_seqlens)
                else:
                    res = self.mixer(h, cu_seqlens=cu_seqlens)
            out = (res[0] if isinstance(res, tuple) else res).to(orig_dtype)
        else:
            if self.use_ct_gdn2:
                res = self.mixer(h, dt_min=dt_min, cu_seqlens=cu_seqlens)
            else:
                res = self.mixer(h, cu_seqlens=cu_seqlens)
            out = res[0] if isinstance(res, tuple) else res
        x = x + self.drop(out)
        x = x + self.mlp(self.norm2(x))
        return x


class HybridGDN2Backbone(nn.Module):
    """3:1 interleaved GatedDeltaNet-2 + Time-ALiBi FlexAttention with ResFormer Layer-0 ``v0``."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.hidden_size = spec.hidden_size
        self.head_dim = spec.hidden_size // spec.num_heads
        self.layers = nn.ModuleList()
        for i in range(spec.num_layers):
            is_global = ((i + 1) % spec.full_attn_every == 0) or (i == spec.num_layers - 1)
            if is_global:
                self.layers.append(TransformerBlock(spec, use_time_bias=spec.use_time_bias))
            else:
                self.layers.append(GatedDeltaNet2Block(spec, layer_idx=i))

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
        self._verified_cu: bool = False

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
        """Run packed hybrid GDN-2 + FlexAttention forward pass."""
        b_sz, t_len, _ = x0.shape
        if not self._verified_cu or cu_seqlens.device.type == "cpu":
            if cu_seqlens.ndim != 1 or int(cu_seqlens.numel()) < 2:
                raise DataError(
                    f"HybridGDN2Backbone requires 1D cu_seqlens with >=2 entries, "
                    f"got {cu_seqlens.shape}"
                )
            cu_end = int(cu_seqlens[-1].item())
            if int(cu_seqlens[0].item()) != 0 or cu_end != t_len:
                raise DataError(
                    f"HybridGDN2Backbone requires cu_seqlens spanning [0, {t_len}] "
                    f"(trailing pad must be closed to avoid uninitialized fla gradients), "
                    f"got [{int(cu_seqlens[0].item())}, {cu_end}]"
                )
            self._verified_cu = True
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
            x = layer(
                x,
                cos=cos,
                sin=sin,
                block_mask=bm,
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
            )
        return self.final_norm(x)
