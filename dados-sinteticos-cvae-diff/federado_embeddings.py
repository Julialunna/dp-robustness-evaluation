"""Embeddings DINOv2: cache local por cliente e compartilhado para testes CIFAR/Tissue."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from artefatos import atomic_write
from federado_dados import load_client_partition, load_real_split
from federado_gerador import device_for
import dados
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


def real_embeddings(cfg, root, split, cid=None, *, sigma=0.0, noise_seed=None,
                    corruption=None, severity=1):
    """Nunca usa CVAE ou estatísticas ajustadas em val/test; extrai uma vez por cache."""
    if split not in ("train", "val", "test"):
        raise ValueError("Split inválido")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma deve ser finito e não negativo")
    if sigma > 0 and (split != "test" or cid is not None):
        raise ValueError("Ruído permitido somente no teste centralizado final")
    tissue = cfg["dataset"] == "tissuemnist"
    if corruption is not None and (cfg["dataset"] not in ("cifar10", "tissuemnist") or split != "test"
                                   or cid is not None or sigma > 0):
        raise ValueError("Corrupções requerem teste centralizado de cifar10/tissuemnist, sem ruído adicional")
    if corruption is not None and tissue and cfg["size"] != 224:
        raise ValueError("TissueMNIST-C requer size=224")
    if corruption is not None and tissue and (type(severity) is not int or severity not in range(1, 6)):
        raise ValueError("Severidade deve estar entre 1 e 5")
    noise_seed = cfg["seed"] if noise_seed is None else noise_seed
    limit = cfg["limit_train"] if split == "train" else cfg["limit_eval"]
    owner = "server" if cid is None else f"client_{cid:03d}"
    target = Path(root) / owner / f"real_{split}_limit_{limit}.npz"
    if cfg["dataset"] in ("cifar10", "tissuemnist") and split == "test" and cid is None:
        # O DINOv2 congelado produz o mesmo teste em todas as seeds e cenários.
        code = Path(extrator.__file__).read_bytes()
        if tissue:
            code += Path(dados.__file__).read_bytes()
        preprocessing = hashlib.sha256(code).hexdigest()[:12]
        target = (Path(cfg["data"]) / "embeddings" / cfg["dataset"] / cfg["generator"]["backbone"]
                  / preprocessing / f"real_test_size_{cfg['size']}_limit_{limit}.npz")
        if limit:
            # Uma amostra limitada depende da seed usada pelo carregador.
            target = target.with_name(f"{target.stem}_seed_{cfg['seed']}.npz")
    if corruption is not None:
        target = target.with_name(f"{target.stem}_{corruption}_severity_{severity}.npz")
    if sigma > 0:
        target = target.with_name(
            f"{target.stem}_gaussian_pre_resize_v3_sigma_{float(sigma).hex()}_seed_{noise_seed}.npz")
    if not target.exists():
        if corruption is not None and tissue:
            state = None
            if corruption == "impulse_noise" and severity > 1:
                # Conserva a sequência oficial do RNG entre severidades, inclusive ao usar cache.
                real_embeddings(cfg, root, split, corruption=corruption, severity=severity - 1)
                previous = target.with_name(target.name.replace(
                    f"_severity_{severity}.npz", f"_severity_{severity - 1}.npz"))
                with np.load(previous) as z:
                    state = json.loads(str(z["rng_state"]))
            images, labels = load_real_split(cfg, split, limit)
            images = dados.TissueMNISTC(images, corruption, severity, rng_state=state)
        elif corruption is not None:
            folder = dados.caminho_cifar10c(cfg["data"], cfg["auto_download"])
            images, labels = dados.carregar(folder, "test", limit, cfg["seed"],
                                             corruption=corruption, severity=severity)
        elif cid is None:
            images, labels = load_real_split(cfg, split, limit)
        else:
            images, labels = load_client_partition(cfg, cid, split=split)
        if not len(labels):
            raise ValueError(f"Split real vazio: {owner}/{split}")
        device = device_for(cfg)
        backbone = extrator.construir(cfg["generator"]["backbone"], cfg["data"], device)
        try:
            noise_options = {"sigma": sigma, "noise_seed": noise_seed} if sigma > 0 else {}
            features = extrator.extrair(backbone, images, device,
                lote=cfg["generator"]["embedding_batch"], rotulo=f"{owner}/{split}", **noise_options)
        finally:
            del backbone
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        metadata = {"sigma": float(sigma), "noise_seed": noise_seed} if sigma > 0 else {}
        if corruption is not None:
            metadata.update(corruption=corruption, severity=severity)
            if tissue:
                metadata["rng_state"] = json.dumps(images.rng.bit_generator.state)
        atomic_write(target, lambda fh: np.savez_compressed(fh, embeddings=features, labels=labels, **metadata))
    if sigma > 0:
        with np.load(target) as z:
            if ("sigma" not in z or "noise_seed" not in z
                    or float(z["sigma"]) != sigma or int(z["noise_seed"]) != noise_seed):
                raise ValueError(f"Cache de ruído incompatível: {target}")
    return read_embeddings(target, cfg)
