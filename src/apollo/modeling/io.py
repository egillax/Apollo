"""Zero-pickle safetensors + JSON + Parquet checkpoint and adapter persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from apollo.core.errors import CheckpointError, DataError, SpecError
from apollo.core.provenance import CKPT_SCHEMA_VERSION, build_provenance, sha256_file
from apollo.core.specs import ModelSpec
from apollo.data.store import SurvivalTargetSpec
from apollo.modeling.objectives.motor import MotorFoundationModel
from apollo.modeling.registry import FoundationModel, build_model


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _scrub_vocab_small_cells(vocab_df: pl.DataFrame, *, min_cell_count: int = 5) -> pl.DataFrame:
    """Suppress non-zero train counts strictly below ``min_cell_count`` in shareable checkpoints."""
    if min_cell_count <= 0:
        return vocab_df
    exprs: list[pl.Expr] = []
    for col in ("train_count", "train_patient_count"):
        if col in vocab_df.columns:
            exprs.append(
                pl.when((pl.col(col) > 0) & (pl.col(col) < min_cell_count))
                .then(pl.lit(None, dtype=pl.Int64))
                .otherwise(pl.col(col).cast(pl.Int64))
                .alias(col)
            )
    return vocab_df.with_columns(exprs) if exprs else vocab_df


def _strip_tied_aliases(model: FoundationModel) -> dict[str, torch.Tensor]:
    """Detach state dict to CPU, omitting tied ``lm_head.weight`` alias for safetensors."""
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if not model.spec.untie_lm_head and "lm_head.weight" in sd:
        lm_mod = getattr(model, "lm_head", None)
        if lm_mod is not None and lm_mod.weight is model.input_emb.code_emb.weight:
            del sd["lm_head.weight"]
    return sd


def save_checkpoint(
    model: FoundationModel,
    ckpt_dir: Path | str,
    *,
    surv_spec: SurvivalTargetSpec | None = None,
    vocab_df: pl.DataFrame | None = None,
    vocab_path: Path | str | None = None,
    numeric_stats_df: pl.DataFrame | None = None,
    numeric_stats_path: Path | str | None = None,
    metrics: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
    min_vocab_cell_count: int = 5,
) -> Path:
    """Save a pretrained model checkpoint atomically using safetensors and JSON only."""
    out = Path(ckpt_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_fp = out / "model.safetensors"
    tmp_w = out / "model.safetensors.tmp"
    save_file(_strip_tied_aliases(model), str(tmp_w))
    tmp_w.replace(weights_fp)

    _atomic_write_text(
        out / "config.json", json.dumps(model.spec.to_dict(), indent=2, sort_keys=True)
    )

    if surv_spec is not None:
        _atomic_write_text(
            out / "surv_spec.json",
            json.dumps(surv_spec.to_meta_dict(), indent=2, sort_keys=True),
        )

    v_src = vocab_df
    if v_src is None and vocab_path is not None and Path(vocab_path).exists():
        v_src = pl.read_parquet(vocab_path)
    if v_src is not None:
        scrubbed = _scrub_vocab_small_cells(v_src, min_cell_count=min_vocab_cell_count)
        tmp_v = out / "vocab.parquet.tmp"
        scrubbed.write_parquet(tmp_v)
        tmp_v.replace(out / "vocab.parquet")

    ns_src = numeric_stats_df
    if ns_src is None and numeric_stats_path is not None and Path(numeric_stats_path).exists():
        ns_src = pl.read_parquet(numeric_stats_path)
    if ns_src is not None and ns_src.height > 0:
        if min_vocab_cell_count > 0 and "n" in ns_src.columns:
            ns_clean = ns_src.filter(pl.col("n") >= int(min_vocab_cell_count))
        else:
            ns_clean = ns_src
        if ns_clean.height > 0:
            tmp_ns = out / "numeric_stats.parquet.tmp"
            ns_clean.write_parquet(tmp_ns)
            tmp_ns.replace(out / "numeric_stats.parquet")

    prov = build_provenance(
        kind="apollo_checkpoint",
        schema_version=CKPT_SCHEMA_VERSION,
        extra={
            "weights_sha256": sha256_file(weights_fp),
            "metrics": metrics or {},
            **(extra_meta or {}),
        },
    )
    _atomic_write_text(out / "provenance.json", json.dumps(prov, indent=2, sort_keys=True))
    return out


def checkpoint_weights_sha256(ckpt_dir: Path | str) -> str:
    """Return the verified SHA-256 digest of ``model.safetensors`` inside ``ckpt_dir``."""
    weights_fp = Path(ckpt_dir) / "model.safetensors"
    if not weights_fp.exists():
        raise CheckpointError(f"Checkpoint weights not found: {weights_fp}")
    return sha256_file(weights_fp)


def load_checkpoint(
    ckpt_dir: Path | str,
    *,
    compile_flex: bool | None = None,
    dropout: float | None = None,
    device: torch.device | str = "cpu",
    verify_sha256: bool = True,
) -> tuple[FoundationModel, SurvivalTargetSpec | None, pl.DataFrame | None]:
    """Load an Apollo v2 checkpoint directory strictly via safetensors + JSON (zero pickle)."""
    cdir = Path(ckpt_dir)
    cfg_fp = cdir / "config.json"
    weights_fp = cdir / "model.safetensors"
    if not cfg_fp.exists() or not weights_fp.exists():
        raise CheckpointError(
            f"Expected config.json and model.safetensors inside checkpoint directory {cdir}"
        )

    prov_fp = cdir / "provenance.json"
    if verify_sha256 and not prov_fp.exists():
        raise CheckpointError(
            f"Checkpoint integrity failure in {cdir}: missing provenance.json "
            "(pass verify_sha256=False to load legacy unverified checkpoints)"
        )
    if prov_fp.exists():
        try:
            prov = json.loads(prov_fp.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointError(f"Corrupted provenance.json in {cdir}: {exc}") from exc
        if not isinstance(prov, dict):
            raise CheckpointError(f"Invalid provenance.json object in {cdir}")
        sv = prov.get("schema_version")
        if sv is not None:
            try:
                sv_int = int(sv)
            except (TypeError, ValueError) as exc:
                raise CheckpointError(
                    f"Invalid provenance.json schema_version={sv!r} in {cdir}"
                ) from exc
            if sv_int > CKPT_SCHEMA_VERSION:
                raise CheckpointError(
                    f"Checkpoint schema_version={sv_int} is newer than supported "
                    f"CKPT_SCHEMA_VERSION={CKPT_SCHEMA_VERSION}"
                )
        if verify_sha256:
            expected_sha = prov.get("weights_sha256")
            if (
                not isinstance(expected_sha, str)
                or len(expected_sha) != 64
                or any(ch not in "0123456789abcdefABCDEF" for ch in expected_sha)
            ):
                raise CheckpointError(
                    f"Checkpoint integrity failure in {cdir}: missing or invalid weights_sha256 "
                    "in provenance.json"
                )
            actual_sha = sha256_file(weights_fp)
            if actual_sha != expected_sha.lower():
                raise CheckpointError(
                    f"Checkpoint integrity failure in {cdir}: model.safetensors SHA-256 mismatch "
                    f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
                )

    try:
        cfg_d = json.loads(cfg_fp.read_text())
        if not isinstance(cfg_d, dict) or "vocab_size" not in cfg_d:
            raise CheckpointError(f"Invalid config.json in {cdir}: missing 'vocab_size'")
        if compile_flex is not None:
            cfg_d["compile_flex"] = bool(compile_flex)
        if dropout is not None:
            cfg_d["dropout"] = float(dropout)
        spec = ModelSpec.from_dict(cfg_d)
        model = build_model(spec)
    except CheckpointError:
        raise
    except (OSError, json.JSONDecodeError, SpecError, KeyError, TypeError, ValueError) as exc:
        raise CheckpointError(f"Failed to parse checkpoint config in {cdir}: {exc}") from exc

    try:
        tensors = load_file(str(weights_fp), device="cpu")
    except (OSError, SafetensorError, RuntimeError, ValueError) as exc:
        raise CheckpointError(f"Failed to load safetensors weights in {cdir}: {exc}") from exc

    lm_mod = getattr(model, "lm_head", None)
    if (
        lm_mod is not None
        and not spec.untie_lm_head
        and "lm_head.weight" not in tensors
        and "input_emb.code_emb.weight" in tensors
    ):
        tensors["lm_head.weight"] = tensors["input_emb.code_emb.weight"]
    if isinstance(model, MotorFoundationModel) and "input_emb.ont_ancestors" in tensors:
        model.input_emb.ont_ancestors = torch.empty_like(tensors["input_emb.ont_ancestors"])

    try:
        missing, unexpected = model.load_state_dict(tensors, strict=False)
    except RuntimeError as exc:
        raise CheckpointError(f"Incompatible tensor shapes in {cdir}: {exc}") from exc
    if missing or unexpected:
        raise CheckpointError(
            f"State dict mismatch loading {cdir}: missing={missing}, unexpected={unexpected}"
        )
    if lm_mod is not None and not spec.untie_lm_head:
        lm_mod.weight = model.input_emb.code_emb.weight
    if isinstance(model, MotorFoundationModel):
        model.input_emb.sync_ontology_flag()

    model = model.to(device=device, dtype=torch.float32)

    surv_fp = cdir / "surv_spec.json"
    surv_spec: SurvivalTargetSpec | None = None
    if surv_fp.exists():
        try:
            surv_spec = SurvivalTargetSpec.from_meta_dict(json.loads(surv_fp.read_text()))
        except (OSError, json.JSONDecodeError, DataError, KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"Corrupted surv_spec.json in {cdir}: {exc}") from exc

    vparq = cdir / "vocab.parquet"
    try:
        vocab_df = pl.read_parquet(vparq) if vparq.exists() else None
    except Exception as exc:
        raise CheckpointError(f"Corrupted vocab.parquet in {cdir}: {exc}") from exc
    return model, surv_spec, vocab_df


def save_adapter_state(
    modules: list[torch.nn.Module],
    out_dir: Path | str,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save downstream readout head weights atomically via safetensors (zero pickle)."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for m_idx, mod in enumerate(modules):
        for k, v in mod.state_dict().items():
            tensors[f"m{m_idx}.{k}"] = v.detach().cpu().contiguous()
    tmp = od / "head_state.safetensors.tmp"
    final = od / "head_state.safetensors"
    save_file(tensors, str(tmp))
    tmp.replace(final)
    if meta is not None:
        _atomic_write_text(od / "head_meta.json", json.dumps(meta, indent=2, sort_keys=True))
    return final


def load_adapter_state(
    modules: list[torch.nn.Module],
    out_dir: Path | str,
    *,
    expected_meta: dict[str, Any] | None = None,
) -> bool:
    """Restore downstream readout head weights if present and matching ``expected_meta``.

    Validates all module prefixes and tensor shapes BEFORE mutating any module state so
    a failed or stale cache load can never leave modules partially overwritten.
    """
    od = Path(out_dir)
    fp = od / "head_state.safetensors"
    if not fp.exists():
        return False

    if expected_meta is not None:
        meta_fp = od / "head_meta.json"
        if not meta_fp.exists():
            return False
        try:
            saved_meta = json.loads(meta_fp.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(saved_meta, dict):
            return False
        for k, v in expected_meta.items():
            if saved_meta.get(k) != v:
                return False

    try:
        tensors = load_file(str(fp), device="cpu")
    except (OSError, SafetensorError, RuntimeError):
        return False

    # Pre-validate all modules before mutating any state_dict
    staged: list[dict[str, torch.Tensor]] = []
    for m_idx, mod in enumerate(modules):
        prefix = f"m{m_idx}."
        sub = {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
        cur_sd = mod.state_dict()
        if set(sub.keys()) != set(cur_sd.keys()):
            return False
        for k, v in cur_sd.items():
            if tuple(sub[k].shape) != tuple(v.shape):
                return False
        staged.append(sub)

    for mod, sub in zip(modules, staged, strict=True):
        mod.load_state_dict(sub, strict=True)
    return True
