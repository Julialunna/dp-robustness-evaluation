"""Embeddings reais do DINOv2 congelado; cache local por split e cliente."""
from pathlib import Path

import numpy as np
import torch

from artefatos import atomic_write
from federado_dados import load_client_partition, load_real_split
from federado_gerador import device_for
import extrator


def read_embeddings(path, cfg):
    with np.load(path) as z:
        features, labels = z["embeddings"], z["labels"]
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Rótulos devem ser um vetor de inteiros: {path}")
    expected = extrator.DIMS[cfg["generator"]["backbone"]]
    if features.ndim != 2 or features.shape != (len(labels), expected):
        raise ValueError(f"Embeddings incompatíveis em {path}: esperado (N, {expected})")
    if features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError(f"Embeddings devem ser float32 finitos: {path}")
    return features, labels


def real_embeddings(cfg, root, split, cid=None):
    """Nunca usa CVAE ou estatísticas ajustadas em val/test; extrai uma vez por cache."""
    if split not in ("train", "val", "test"):
        raise ValueError("Split inválido")
    limit = cfg["limit_train"] if split == "train" else cfg["limit_eval"]
    owner = "server" if cid is None else f"client_{cid:03d}"
    target = Path(root) / owner / f"real_{split}_limit_{limit}.npz"
    if not target.exists():
        if cid is None:
            images, labels = load_real_split(cfg, split, limit)
        else:
            images, labels = load_client_partition(cfg, cid, split=split)
        if not len(labels):
            raise ValueError(f"Split real vazio: {owner}/{split}")
        device = device_for(cfg)
        backbone = extrator.construir(cfg["generator"]["backbone"], cfg["data"], device)
        try:
            features = extrator.extrair(backbone, images, device,
                lote=cfg["generator"]["embedding_batch"], rotulo=f"{owner}/{split}")
        finally:
            del backbone
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        atomic_write(target, lambda fh: np.savez_compressed(fh, embeddings=features, labels=labels))
    return read_embeddings(target, cfg)
