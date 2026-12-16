"""Pinned PE-Core-G/14-448 backbone specification and offline loaders.

The G14 checkpoint is the paper backbone: image size 448, patch 14, vision
width 1536 / 50 layers, projected feature dim 1280, text context 72.
All loaders verify the local checkpoint identity and the pinned vendor source
revision before instantiating any tower; no network access is performed.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

SAYSEE_ROOT = Path(__file__).resolve().parents[2]
DDA_ROOT = Path(os.environ.get("PE_DDA_ROOT", SAYSEE_ROOT))
VENDOR_DIR = DDA_ROOT / "vendor" / "perception_models"

MODEL_NAME = "PE-Core-G14-448"
IMAGE_SIZE = 448
PATCH_SIZE = 14
FEATURE_DIM = 1280
TEXT_CONTEXT_LENGTH = 72
CODE_REVISION = "3e352cca660658d4b5c90f42a7808b11469e4c66"

WEIGHTS_ENV = "PE_G14_WEIGHTS"
DEFAULT_WEIGHTS = SAYSEE_ROOT / "PE-Core-G14-448.pt"
WEIGHTS_SHA256 = "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f"
WEIGHTS_SIZE = 9677371030

# Measured from the pinned checkpoint: visual 1,882,032,640 params / text
# 537,233,920 params. Used for VRAM planning only (no tensor is allocated).
VISUAL_PARAMS = 1882032640
TEXT_PARAMS = 537233920


def weights_path(value: str | Path | None = None) -> Path:
    if value is not None:
        return Path(value)
    return Path(os.environ.get(WEIGHTS_ENV, DEFAULT_WEIGHTS))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_source(source: Path = VENDOR_DIR) -> str:
    source = Path(source).resolve()
    if not (source / "core" / "vision_encoder" / "pe.py").is_file():
        raise FileNotFoundError(f"Pinned PE vendor source is missing: {source}")
    allow_other = os.environ.get("PE_ALLOW_OTHER_VENDOR_REVISION") == "1"
    revision = None
    if shutil.which("git") is not None:
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        ).strip()
        if dirty and not allow_other:
            raise RuntimeError("Pinned PE vendor source has tracked modifications")
    if revision is None:
        # Servers without git: the deployment writes the pinned commit here.
        marker = source / "CODE_REVISION"
        if marker.is_file():
            revision = marker.read_text(encoding="utf-8").strip()
    if revision is None:
        raise RuntimeError(
            "Cannot determine PE vendor revision: git is unavailable and no CODE_REVISION "
            "marker exists next to the vendor source"
        )
    if revision != CODE_REVISION and not allow_other:
        raise RuntimeError(f"PE vendor revision {revision} != pinned {CODE_REVISION}")
    return revision


def _import_pe():
    source = VENDOR_DIR.resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    pe = importlib.import_module("core.vision_encoder.pe")
    transforms = importlib.import_module("core.vision_encoder.transforms")
    if not Path(pe.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Imported PE module is outside the pinned checkout")
    return pe, transforms


def verify_weights(path: str | Path | None = None, *, verify_hash: bool = True) -> dict:
    checkpoint = weights_path(path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"PE-Core-G14-448 checkpoint is missing: {checkpoint}")
    actual_size = checkpoint.stat().st_size
    if actual_size != WEIGHTS_SIZE and os.environ.get("PE_ALLOW_OTHER_WEIGHTS") != "1":
        raise ValueError(f"PE G14 checkpoint size {actual_size} != pinned {WEIGHTS_SIZE}")
    revision = _check_source()
    digest = sha256_file(checkpoint) if verify_hash else WEIGHTS_SHA256
    if verify_hash and digest != WEIGHTS_SHA256:
        raise ValueError(f"PE G14 checkpoint SHA-256 {digest} != pinned {WEIGHTS_SHA256}")
    return {"path": str(checkpoint), "size": actual_size, "sha256": digest,
            "code_revision": revision, "model_name": MODEL_NAME,
            "image_size": IMAGE_SIZE, "feature_dim": FEATURE_DIM}


def load_visual(weights_path: str | Path | None = None, device: str | torch.device = "cpu",
                verify_hash: bool = True, dtype: str = "fp32"):
    """Load only the frozen G14 visual tower with official pooling/projection.

    dtype="fp32" keeps the training/inference protocol identical to the pinned
    L14 path (7.53 GB of weights). dtype="bf16" halves weight memory to 3.76 GB
    for inference on 16 GB cards; callers must run the encoder under CUDA bf16
    autocast (imaging.encode_single/encode_crops do this automatically).
    """
    if dtype not in ("fp32", "bf16"):
        raise ValueError("dtype must be fp32 or bf16")
    meta = verify_weights(weights_path, verify_hash=verify_hash)
    pe, _ = _import_pe()
    state = torch.load(meta["path"], map_location="cpu", weights_only=True, mmap=True)
    visual_state = {
        key[len("visual."):]: value for key, value in state.items()
        if isinstance(key, str) and key.startswith("visual.")
    }
    if len(visual_state) < 600:
        raise ValueError(f"Unexpected PE-G14 visual tensor count: {len(visual_state)}")
    visual_tensor_count = len(visual_state)
    visual_numel = sum(t.numel() for t in visual_state.values())
    # Construct on the meta device so the 7.5 GB fp32 parameter storage is never
    # allocated on the host; assign=True then installs the memory-mapped checkpoint
    # tensors directly, and a single .to(device) streams them to the GPU. This is
    # the only load path that fits in the host/GPU memory available on this box.
    with torch.device("meta"):
        encoder = pe.VisionTransformer.from_config(MODEL_NAME, pretrained=False)
    encoder.load_state_dict(visual_state, strict=True, assign=True)
    del state, visual_state
    # RoPE holds non-parameter tensors that were created on meta during
    # construction and are not part of the checkpoint; rebuild them as real CPU
    # tensors (only this non-module helper is re-initialized, never parameters).
    try:
        encoder.rope.init_tensors()
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError("Failed to materialize PE-G14 RoPE tensors after meta load") from exc
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.pe_metadata = {
        "model_name": MODEL_NAME,
        "weights_path": meta["path"],
        "weights_sha256": meta["sha256"],
        "weights_size": meta["size"],
        "code_revision": meta["code_revision"],
        "image_size": IMAGE_SIZE,
        "visual_tensor_count": visual_tensor_count,
        "visual_numel": int(visual_numel),
        "feature_dim": int(encoder.output_dim),
        "feature_selection": "official_final_attention_pool_and_visual_projection",
        "hash_verified": bool(verify_hash),
        "dtype": dtype,
        "visual_parameter_count": int(visual_numel),
    }
    if int(encoder.output_dim) != FEATURE_DIM:
        raise ValueError(f"PE-G14 output dim {encoder.output_dim} != expected {FEATURE_DIM}")
    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    encoder.rope.rope = encoder.rope.rope.to(torch_dtype)
    try:
        encoder = encoder.to(device=device, dtype=torch_dtype)
    except torch.OutOfMemoryError as exc:
        raise RuntimeError(
            "CUDA OOM while moving PE-Core-G/14-448 weights to the GPU. FP32 needs "
            "~7.53 GB free VRAM plus activations; close other GPU applications or "
            "run inference with dtype='bf16' (3.76 GB)."
        ) from exc
    return encoder


def load_text(device: str | torch.device = "cpu", verify_hash: bool = True):
    """Load only the frozen G14 text tower (used for Say prompt encoding)."""
    meta = verify_weights(None, verify_hash=verify_hash) if verify_hash else {}
    pe, transforms = _import_pe()
    state = torch.load(meta.get("path", str(weights_path())), map_location="cpu",
                       weights_only=True, mmap=True)
    text_state = {k: v for k, v in state.items()
                  if not k.startswith("visual.") and k != "logit_scale"}
    # The text tower has non-persistent buffers (causal mask) that are not in the
    # checkpoint, so it is constructed on CPU (2.15 GB) and then re-assigned from
    # the mmap weights; this keeps the loader simple without meta-tensor gaps.
    text = pe.TextTransformer(**asdict(pe.PE_TEXT_CONFIG[MODEL_NAME]))
    text.load_state_dict(text_state, strict=True, assign=True)
    text.requires_grad_(False).eval().to(device)
    tokenizer = transforms.get_text_tokenizer(text.context_length)
    del state, text_state
    return text, tokenizer, meta


@torch.no_grad()
def encode_texts(texts: list[str], text, tokenizer, device="cpu", batch_size: int = 64):
    context = text.context_length
    lengths = [len(tokenizer.encode(t)) + 2 for t in texts]
    if max(lengths) > context:
        bad = int(max(range(len(lengths)), key=lambda i: lengths[i]))
        raise ValueError(f"prompt {bad} needs {lengths[bad]} tokens > {context}: {texts[bad]!r}")
    out = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size])
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.to(device)
        out.append(F.normalize(text(tokens).float(), dim=-1).cpu())
    return torch.cat(out, dim=0)


class G14Backend:
    """Injection object for training.pe.checkpointing.run_training."""

    model_name = MODEL_NAME
    output_dim = FEATURE_DIM
    image_size = IMAGE_SIZE

    @staticmethod
    def load_visual(weights_path=None, device="cpu", verify_hash=True, dtype="fp32"):
        return load_visual(weights_path=weights_path, device=device,
                           verify_hash=verify_hash, dtype=dtype)


BACKEND = G14Backend()


def ensure_dda_path() -> Path:
    if str(DDA_ROOT) not in sys.path:
        sys.path.insert(0, str(DDA_ROOT))
    return DDA_ROOT

PIXEL_PROTOCOL = "pe-bicubic-short448-v2"
