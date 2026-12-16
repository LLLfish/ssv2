"""Say: build the generation direction w from condition-paired descriptions.

Eq. (4): d(m,c) = L2(0.5 * gbar(m,c) + 0.5 * nbar(m) ) - rbar(m,c)
Eq. (5): w = mean over image types of the equal-weight mean over content options,
with no final L2 (plan section 2, item 2).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .constants import ARTIFACTS, TEXT_CONTRACT
from .pe_backbone import encode_texts, load_text, sha256_file
from .prompts import IMAGE_TYPES, build_spec


def _normalize(vec: torch.Tensor) -> torch.Tensor:
    return F.normalize(vec, dim=-1)


def compute_directions(embeddings: torch.Tensor, spec: dict) -> dict:
    pairs = spec["pairs"]
    gbar = torch.stack([_normalize(embeddings[p["gen"]].mean(dim=0)) for p in pairs])
    rbar = torch.stack([_normalize(embeddings[p["real"]].mean(dim=0)) for p in pairs])
    nbar = {t: _normalize(embeddings[idx].mean(dim=0))
            for t, idx in spec["generator_index"].items()}
    per_type: dict[str, list[torch.Tensor]] = {}
    d = []
    for i, p in enumerate(pairs):
        mixed = _normalize(0.5 * gbar[i] + 0.5 * nbar[p["type"]])
        d_i = mixed - rbar[i]
        d.append(d_i)
        per_type.setdefault(p["type"], []).append(d_i)
    d = torch.stack(d)
    type_means = [torch.stack(per_type[t]).mean(dim=0) for t, _ in IMAGE_TYPES]
    w = torch.stack(type_means).mean(dim=0)
    mp = spec["minimal_pair"]
    w_min = embeddings[mp["gen"]] - embeddings[mp["real"]]
    return {"gbar": gbar, "rbar": rbar, "d": d, "w": w, "w_minimal_pair": w_min,
            "nbar": {t: nbar[t] for t, _ in IMAGE_TYPES}, "type_means": torch.stack(type_means)}


def build(device: str = "cuda", verify_hash: bool = True,
          out_path: Path | None = None) -> dict:
    spec = build_spec()
    text, tokenizer, meta = load_text(device=device, verify_hash=verify_hash)
    try:
        embeddings = encode_texts(spec["texts"], text, tokenizer, device=device)
    finally:
        del text
        torch.cuda.empty_cache()
    directions = compute_directions(embeddings, spec)
    payload = {
        "schema_version": 1,
        "kind": "saysee_say_direction",
        "texts": spec["texts"],
        "pairs": spec["pairs"],
        "generator_index": spec["generator_index"],
        "minimal_pair": spec["minimal_pair"],
        "meta": spec["meta"],
        "text_embeddings": embeddings,
        "text_contract": TEXT_CONTRACT,
        "pe_weights_sha256": meta.get("sha256"),
        "pe_code_revision": meta.get("code_revision"),
        "aggregation": "per-prompt L2; group mean; group L2; Eq.(4) mix L2; Eq.(5) equal type/content weights; w not renormalized",
        **directions,
    }
    validate(payload)
    out_path = out_path or (ARTIFACTS / "say_direction.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    side = ARTIFACTS / "say_direction.json"
    side.write_text(json.dumps({
        "meta": payload["meta"],
        "pe_weights_sha256": payload["pe_weights_sha256"],
        "text_contract": payload["text_contract"],
        "aggregation": payload["aggregation"],
        "num_texts": len(spec["texts"]),
        "num_pairs": len(spec["pairs"]),
        "w_norm": float(payload["w"].norm()),
        "w_minimal_pair_norm": float(payload["w_minimal_pair"].norm()),
        "artifact_sha256": sha256_file(out_path),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"path": str(out_path), "w_norm": float(payload["w"].norm()),
            "artifact_sha256": sha256_file(out_path), "num_texts": len(spec["texts"])}


def validate(payload: dict) -> None:
    pairs = payload["pairs"]
    if len(pairs) != 50:
        raise ValueError(f"expected 50 pairs, got {len(pairs)}")
    emb = payload["text_embeddings"]
    if emb.shape != (len(payload["texts"]), 1024) or not torch.isfinite(emb).all():
        raise ValueError("invalid text embedding tensor")
    if not torch.allclose(emb.norm(dim=-1), torch.ones(emb.shape[0]), atol=1e-5):
        raise ValueError("text embeddings are not L2 normalized")
    gbar, rbar = payload["gbar"], payload["rbar"]
    for name, tensor in (("gbar", gbar), ("rbar", rbar)):
        if tensor.shape != (50, 1024) or not torch.isfinite(tensor).all():
            raise ValueError(f"invalid {name}")
        if not torch.allclose(tensor.norm(dim=-1), torch.ones(50), atol=1e-5):
            raise ValueError(f"{name} is not L2 normalized")
    if payload["w"].shape != (1024,) or not torch.isfinite(payload["w"]).all():
        raise ValueError("invalid w")
    # Recompute Eq. (4) and Eq. (5) from the saved arrays.
    recomputed = []
    for i, _p in enumerate(pairs):
        nbar = payload["nbar"][_p["type"]]
        recomputed.append(F.normalize(0.5 * gbar[i] + 0.5 * nbar, dim=-1) - rbar[i])
    recomputed = torch.stack(recomputed)
    if not torch.allclose(recomputed, payload["d"], atol=1e-6):
        raise ValueError("stored d differs from Eq. (4) recomputation")
    if not torch.allclose(payload["type_means"].mean(dim=0), payload["w"], atol=1e-6):
        raise ValueError("stored w differs from Eq. (5) recomputation")
