"""Continuous-time, numeric, and normalization building blocks for Apollo v2."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from apollo.modeling.packing import PackedBatch


class RMSNorm(nn.Module):
    """FP32-variance Root Mean Square normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMSNorm with FP32 variance and return input dtype."""
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


class AdaRMSNorm(nn.Module):
    """Zero-init Continuous-Time Adaptive RMSNorm (DiT / ICCV 2023)."""

    def __init__(self, dim: int, cond_dim: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps=eps)
        self.cond_proj = nn.Linear(int(cond_dim), 2 * int(dim), bias=True)
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, c_t: torch.Tensor | None) -> torch.Tensor:
        """Condition normalized hidden states on continuous time-age vector ``c_t``."""
        h = self.norm(x)
        if c_t is None:
            return h
        c_in = (
            c_t
            if torch.is_autocast_enabled(c_t.device.type)
            else c_t.to(self.cond_proj.weight.dtype)
        )
        gamma, beta = self.cond_proj(c_in).chunk(2, dim=-1)
        return (h.float() * (1.0 + gamma.float()) + beta.float()).to(x.dtype)


class TimePLR(nn.Module):
    """Shared continuous time & age periodic embedding over canonical minutes."""

    def __init__(self, d_c: int = 64, n_freqs: int = 16) -> None:
        super().__init__()
        self.d_c = int(d_c)
        self.n_freqs = int(n_freqs)
        self.freq_t = nn.Parameter(
            torch.logspace(math.log10(0.25), math.log10(32.0), n_freqs, dtype=torch.float32)
        )
        self.freq_a = nn.Parameter(
            torch.logspace(math.log10(0.25), math.log10(16.0), n_freqs, dtype=torch.float32)
        )
        in_dim = 4 * n_freqs + 3
        self.fc1 = nn.Linear(in_dim, self.d_c)
        self.fc2 = nn.Linear(self.d_c, self.d_c)
        self.norm = RMSNorm(self.d_c)

    def forward(
        self,
        dt_min: torch.Tensor,
        age_yrs: torch.Tensor,
        is_dt0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode ``(dt_min, age_yrs)`` into a normalized ``d_c`` conditioning vector."""
        dt_f = dt_min.float().clamp(min=0.0)
        u_t = torch.log1p(dt_f) / 15.0
        u_a = age_yrs.float().clamp(0.0, 120.0) / 100.0
        z0 = (dt_f <= 0.0).float() if is_dt0 is None else is_dt0.float()

        at = 2.0 * math.pi * u_t.unsqueeze(-1) * self.freq_t.float()
        aa = 2.0 * math.pi * u_a.unsqueeze(-1) * self.freq_a.float()
        feats = torch.cat(
            [
                torch.sin(at),
                torch.cos(at),
                torch.sin(aa),
                torch.cos(aa),
                u_t.unsqueeze(-1),
                u_a.unsqueeze(-1),
                z0.unsqueeze(-1),
            ],
            dim=-1,
        )
        f_in = (
            feats
            if torch.is_autocast_enabled(feats.device.type)
            else feats.to(self.fc1.weight.dtype)
        )
        h = F.silu(self.fc1(f_in))
        return self.norm(self.fc2(h))


class PeriodicNumericalEmbedding(nn.Module):
    """Outlier-proof PLR over ``(num_q, clip(asinh(z_rob), -4.5, 4.5) / 4.5)``."""

    def __init__(self, hidden_size: int, n_freqs: int = 16, out_dim: int | None = None) -> None:
        super().__init__()
        self.freq_q = nn.Parameter(
            torch.logspace(math.log10(0.5), math.log10(16.0), n_freqs, dtype=torch.float32)
        )
        self.freq_u = nn.Parameter(
            torch.logspace(math.log10(0.5), math.log10(16.0), n_freqs, dtype=torch.float32)
        )
        in_dim = 4 * n_freqs + 2
        od = hidden_size if out_dim is None else int(out_dim)
        self.fc1 = nn.Linear(in_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, od)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, num_q: torch.Tensor, num_z: torch.Tensor) -> torch.Tensor:
        """Map empirical quantile and robust z-score into periodic numerical features."""
        q_f = num_q.float().clamp(0.0, 1.0)
        u_f = torch.clamp(torch.asinh(num_z.float()), -4.5, 4.5) / 4.5
        aq = 2.0 * math.pi * q_f.unsqueeze(-1) * self.freq_q.float()
        au = 2.0 * math.pi * u_f.unsqueeze(-1) * self.freq_u.float()
        feats = torch.cat(
            [
                torch.sin(aq),
                torch.cos(aq),
                torch.sin(au),
                torch.cos(au),
                q_f.unsqueeze(-1),
                u_f.unsqueeze(-1),
            ],
            dim=-1,
        )
        f_in = (
            feats
            if torch.is_autocast_enabled(feats.device.type)
            else feats.to(self.fc1.weight.dtype)
        )
        return self.fc2(F.silu(self.fc1(f_in)))


class CodeConditionedNumericEmbeddingV3(nn.Module):
    """Code-conditioned bilinear PLE+PLR numeric embedding with causal ``delta_z`` (v3 A4).

    Replaces sign-locked concept-blind FiLM with 16-bin Piecewise Linear Encoding over
    ``q`` and ``u = clip(asinh(z), -3.75, 3.75) / 3.75``, 8-frequency PLR Fourier features,
    causal within-code trajectory ``(delta_z, has_prev)``, and sign-unconstrained bilinear
    interaction with a low-rank ``d_sig`` code signature. Zero-init ``out_proj`` guarantees
    exact step-0 ``code_emb`` identity.
    """

    q_edges: torch.Tensor
    u_edges: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        *,
        n_ple_bins: int = 16,
        n_freqs: int = 8,
        d_sig: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_ple_bins = int(n_ple_bins)
        self.n_freqs = int(n_freqs)
        self.d_sig = int(d_sig)

        self.register_buffer(
            "q_edges", torch.linspace(0.0, 1.0, self.n_ple_bins + 1), persistent=False
        )
        self.register_buffer(
            "u_edges", torch.linspace(-1.0, 1.0, self.n_ple_bins + 1), persistent=False
        )
        self.freq_q = nn.Parameter(
            torch.logspace(math.log10(0.5), math.log10(16.0), n_freqs, dtype=torch.float32)
        )
        self.freq_u = nn.Parameter(
            torch.logspace(math.log10(0.5), math.log10(16.0), n_freqs, dtype=torch.float32)
        )

        in_num = 2 * self.n_ple_bins + 4 * self.n_freqs + 4
        self.num_fc1 = nn.Linear(in_num, self.d_sig)
        self.num_fc2 = nn.Linear(self.d_sig, self.d_sig)
        self.code_norm = RMSNorm(hidden_size)
        self.code_sig = nn.Linear(hidden_size, self.d_sig, bias=False)
        nn.init.normal_(self.code_sig.weight, mean=0.0, std=0.02)
        self.out_proj = nn.Linear(2 * self.d_sig, hidden_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    @staticmethod
    def _ple(x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        lo = edges[:-1]
        w = (edges[1:] - edges[:-1]).clamp(min=1e-6)
        return ((x.unsqueeze(-1) - lo) / w).clamp(0.0, 1.0)

    def forward(
        self,
        code_emb: torch.Tensor,
        num_q: torch.Tensor,
        num_z: torch.Tensor,
        delta_z: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute code-conditioned additive numeric delta ``[B, T, H]``."""
        q_f = num_q.float().clamp(0.0, 1.0)
        u_f = torch.clamp(torch.asinh(num_z.float()), -3.75, 3.75) / 3.75
        dz_f = torch.zeros_like(u_f) if delta_z is None else delta_z.float().clamp(-2.0, 2.0)
        hp_f = torch.zeros_like(u_f) if has_prev is None else has_prev.float().clamp(0.0, 1.0)

        ple_q = self._ple(q_f, self.q_edges)
        ple_u = self._ple(u_f, self.u_edges)
        aq = 2.0 * math.pi * q_f.unsqueeze(-1) * self.freq_q.float()
        au = 2.0 * math.pi * u_f.unsqueeze(-1) * self.freq_u.float()
        num_feats = torch.cat(
            [
                ple_q,
                ple_u,
                torch.sin(aq),
                torch.cos(aq),
                torch.sin(au),
                torch.cos(au),
                q_f.unsqueeze(-1),
                u_f.unsqueeze(-1),
                dz_f.unsqueeze(-1),
                hp_f.unsqueeze(-1),
            ],
            dim=-1,
        )
        f_in = (
            num_feats
            if torch.is_autocast_enabled(num_feats.device.type)
            else num_feats.to(self.num_fc1.weight.dtype)
        )
        v_num = self.num_fc2(F.silu(self.num_fc1(f_in)))
        cn = self.code_norm(code_emb)
        cn_in = (
            cn if torch.is_autocast_enabled(cn.device.type) else cn.to(self.code_sig.weight.dtype)
        )
        c_sig = self.code_sig(cn_in)
        joint = torch.cat([v_num, c_sig * v_num], dim=-1)
        return self.out_proj(joint)


class ContinuousInputEmbedding(nn.Module):
    """Unified Architecture v2/v3 continuous input embedding with FiLM or bilinear PLE+PLR."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        time_dim: int = 64,
        n_freqs: int = 16,
        film_alpha_beta: float = 0.05,
        use_code_cond_num: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.use_code_cond_num = bool(use_code_cond_num)
        self.code_emb = nn.Embedding(self.vocab_size, hidden_size, padding_idx=0)
        nn.init.normal_(self.code_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.code_emb.weight[0].zero_()

        self.plr: PeriodicNumericalEmbedding | CodeConditionedNumericEmbeddingV3
        if self.use_code_cond_num:
            self.plr = CodeConditionedNumericEmbeddingV3(
                hidden_size, n_ple_bins=16, n_freqs=8, d_sig=64
            )
            self.register_parameter("alpha_beta", None)
        else:
            self.plr = PeriodicNumericalEmbedding(
                hidden_size, n_freqs=n_freqs, out_dim=2 * hidden_size
            )
            self.alpha_beta: nn.Parameter | None = nn.Parameter(
                torch.tensor(float(film_alpha_beta), dtype=torch.float32)
            )
        self.time_to_x = nn.Linear(int(time_dim), hidden_size, bias=False)
        nn.init.zeros_(self.time_to_x.weight)

        self.patient_proj = nn.Linear(5, hidden_size, bias=True)
        nn.init.zeros_(self.patient_proj.weight)
        nn.init.zeros_(self.patient_proj.bias)

    def forward(self, batch: PackedBatch, c_t: torch.Tensor) -> torch.Tensor:
        """Compute Layer-0 ``x0`` (casts to autocast dtype on CUDA to save 2.7x VRAM)."""
        x = self.code_emb(batch.code)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        dtype = x.dtype

        has_num = batch.has_num.unsqueeze(-1).to(dtype)
        if isinstance(self.plr, CodeConditionedNumericEmbeddingV3):
            delta_num = self.plr(x, batch.num_q, batch.num_z, batch.delta_z, batch.has_prev).to(
                dtype
            )
            x = x + has_num * delta_num
        else:
            gb = self.plr(batch.num_q, batch.num_z).to(dtype)
            v_gamma, v_beta = gb.chunk(2, dim=-1)
            assert self.alpha_beta is not None
            ab = self.alpha_beta.to(dtype)
            x = x + has_num * (x * torch.tanh(v_gamma) + ab * torch.tanh(v_beta))

        c_in = (
            c_t
            if torch.is_autocast_enabled(c_t.device.type)
            else c_t.to(self.time_to_x.weight.dtype)
        )
        x = x + self.time_to_x(c_in).to(dtype)

        if batch.patient_feats is not None:
            b_sz = int(batch.last_idx.numel())
            doc_starts = batch.cu_seqlens[:b_sz]
            pf_in = (
                batch.patient_feats
                if torch.is_autocast_enabled(batch.patient_feats.device.type)
                else batch.patient_feats.to(self.patient_proj.weight.dtype)
            )
            p_emb = self.patient_proj(pf_in).to(dtype)
            delta_p = torch.zeros_like(x)
            delta_p[0, doc_starts] = p_emb
            x = x + delta_p
        return x
