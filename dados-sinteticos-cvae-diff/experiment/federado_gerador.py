"""CVAE local: gera embeddings ou, com difusão, imagens; uma amostra por rótulo real."""
import numpy as np
import torch

import dados
from artefatos import atomic_write


def device_for(cfg):
    device = cfg["device"].strip().lower()
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return device


def prepare_client(cfg, cid, images, labels, folder):
    import cvae
    import extrator

    target = folder / "synthetic.npz"
    g, device, seed = cfg["generator"], device_for(cfg), cfg["seed"] + cid
    print(f"Cliente {cid}: preparando gerador para {len(labels)} imagens em {device}", flush=True)
    rng = np.random.default_rng(seed)
    # Validação interna exclusiva do cliente; depois o modelo selecionado é usado localmente.
    validation = []
    for cls in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == cls))
        if len(indices) > 1:
            nv = min(len(indices) - 1, max(1, int(len(indices) * g["validation_fraction"])))
            validation.extend(indices[:nv])
    va = np.asarray(validation, dtype=np.int64)
    tr = np.setdiff1d(np.arange(len(labels)), va)
    if not len(va):
        raise ValueError(f"Cliente {cid}: dados insuficientes para validação interna do CVAE")
    nc = len(dados.nomes_das_classes(cfg["dataset"], cfg["data"]))
    backbone = extrator.construir(g["backbone"], cfg["data"], device)
    embeddings = extrator.extrair(backbone, images, device, lote=g["embedding_batch"], rotulo=f"cliente {cid}")
    del backbone
    privacy = "com DP" if g.get("dp", {}).get("enabled", False) else "sem DP"
    print(f"Cliente {cid}: treinando gerador {privacy}", flush=True)
    model, _, _ = cvae.treinar(embeddings[tr], labels[tr], embeddings[va], labels[va], nc,
        latente=g["latent"], oculta=g["hidden"], epocas=g["cvae_epochs"], lote=g["cvae_batch"],
        lr=g["cvae_lr"], beta=g["beta"], seed=seed, device=device, dp=g.get("dp"))
    if cfg.get("input_space", "images") == "embeddings":
        y = rng.permutation(labels).astype(np.int64)
        synthetic = model.gerar(torch.as_tensor(y), gerador=torch.Generator().manual_seed(seed),
                                lote=g["cvae_batch"]).numpy().astype(np.float32)
        target = folder / "synthetic_embeddings.npz"
        atomic_write(target, lambda fh: np.savez_compressed(fh, embeddings=synthetic, labels=y))
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return

    # A difusão só é importada e executada no modo de imagens sintéticas.
    import difusao
    import gerar

    mean, std = embeddings[tr].mean(0), embeddings[tr].std(0) + 1e-6
    normalized = ((embeddings - mean) / std).astype(np.float32)
    channels = 1 if images.ndim == 3 else images.shape[-1]
    diffusion, _, _ = difusao.treinar(images[tr], normalized[tr], labels[tr],
        images[va], normalized[va], labels[va], channels,
        n_classes_cond=nc if g["class_condition"] else 0, tamanho=cfg["size"],
        largura=g["width"], mult=tuple(g["mult"]), blocos=g["blocks"], epocas=g["diffusion_epochs"],
        lote=g["batch"], lr=g["lr"], ema=g["ema"], p_sem_cond=g["unconditional_prob"],
        aquecimento=g["warmup"], seed=seed, device=device)
    ck = {"media": mean, "desvio": std}
    # Copiar e embaralhar os rótulos preserva exatamente todas as contagens.
    y = rng.permutation(labels).astype(np.int64)
    synthetic, _ = gerar.sinteticos(model, diffusion, ck, y, passos=g["steps"], guia=g["guidance"],
        device=device, lote=g["generation_batch"], seed=seed, log=print)
    atomic_write(target, lambda fh: np.savez_compressed(fh, images=synthetic, labels=y))
    del model, diffusion
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

