"""Lê MedMNIST (.npz) e prepara PathMNIST 64x64 pelo Hugging Face.

Arquivo esperado: <data>/<flag>_<size>.npz, no formato oficial do MedMNIST:
  train_images (N, H, W) ou (N, H, W, C) uint8 e train_labels (N, 1); o mesmo para val_* e test_*.
Se faltar e auto_download=True, baixa o espelho comunitário fixado por commit,
valida imagens/rótulos/splits e salva o NPZ em data_dir, compartilhado entre seeds.
Os metadados vêm de <data>/metadata, de ./metadata ou da definição interna de
PathMNIST. Outros datasets/resoluções continuam aceitos por arquivo NPZ local.
"""
import json
import os

import numpy as np

from artefatos import atomic_write

AQUI = os.path.dirname(os.path.abspath(__file__))
FLAGS = ("pathmnist", "bloodmnist", "dermamnist", "octmnist",
         "tissuemnist", "organamnist", "organcmnist", "organsmnist")

HF_PATHMNIST = {
    "repo": "MagnusSa/medmnist",
    "revision": "b58314ec16d8dc43209b91aeaac7b80f254e33bd",
    "counts": {"train": 89996, "val": 10004, "test": 7180},
}
PATHMNIST_LABELS = (
    "adipose", "background", "debris", "lymphocytes", "mucus",
    "smooth muscle", "normal colon mucosa", "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium",
)


def metadados(flag, data_dir):
    for d in (os.path.join(data_dir, "metadata"), os.path.join(AQUI, "metadata")):
        p = os.path.join(d, f"{flag}.json")
        if os.path.exists(p):
            with open(p) as fh:
                return json.load(fh)
    if flag == "pathmnist":
        return {"flag": flag, "n_classes": 9, "n_channels": 3,
                "labels": {str(i): label for i, label in enumerate(PATHMNIST_LABELS)},
                "n_samples": HF_PATHMNIST["counts"].copy()}
    raise SystemExit(f"sem metadados para {flag!r} (procurei em {data_dir}/metadata e {AQUI}/metadata)")


def nomes_das_classes(flag, data_dir):
    meta = metadados(flag, data_dir)
    return [meta["labels"][str(c)] for c in range(int(meta["n_classes"]))]


def _converter_split_hf(rows, split, expected):
    """Preserva a ordem e os pixels do espelho, sem resize ou nova divisão."""
    if len(rows) != expected:
        raise ValueError(f"{split}: esperado {expected} exemplos, recebido {len(rows)}")
    images = np.empty((expected, 64, 64, 3), dtype=np.uint8)
    labels = np.empty((expected, 1), dtype=np.int64)
    for i, row in enumerate(rows):
        image = np.asarray(row["image"])
        if image.shape != (64, 64, 3) or image.dtype != np.uint8:
            raise ValueError(f"{split}[{i}]: imagem {image.shape}/{image.dtype}; esperado RGB uint8 64x64")
        label = row["label"]
        if isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer)) or not 0 <= label < 9:
            raise ValueError(f"{split}[{i}]: rótulo inválido {label!r}")
        if "split" in row and row["split"] != split:
            raise ValueError(f"{split}[{i}]: coluna split inconsistente: {row['split']!r}")
        images[i], labels[i, 0] = image, label
        if (i + 1) % 10000 == 0:
            print(f"  {split}: {i + 1}/{expected}", flush=True)
    return images, labels


def _baixar_huggingface(flag, size, target):
    if (flag, size) != ("pathmnist", 64):
        raise SystemExit(f"Download Hugging Face disponível para pathmnist 64x64; "
                         f"forneça {flag}_{size}.npz localmente para essa configuração.")
    from datasets import load_dataset

    repo, revision = HF_PATHMNIST["repo"], HF_PATHMNIST["revision"]
    print(f"[Hugging Face] baixando {repo}@{revision}...", flush=True)
    dataset = load_dataset(repo, revision=revision)
    arrays = {"source_repo": np.asarray(repo), "source_revision": np.asarray(revision)}
    for split, expected in HF_PATHMNIST["counts"].items():
        print(f"[Hugging Face] convertendo {split}: {expected} imagens...", flush=True)
        arrays[f"{split}_images"], arrays[f"{split}_labels"] = _converter_split_hf(
            dataset[split], split, expected)
    print(f"[Hugging Face] salvando {target}...", flush=True)
    atomic_write(target, lambda fh: np.savez_compressed(fh, **arrays))
    print(f"[ok] {target} (splits, resolução e rótulos conferidos)", flush=True)


def caminho_npz(flag, size, data_dir, destino, auto_download=True):
    """Procura o NPZ local; se faltar, prepara uma cópia compartilhada em data_dir."""
    nome = f"{flag}_{size}.npz"
    for d in (data_dir, destino):
        p = os.path.join(d, nome)
        if os.path.exists(p):
            return p
    if not auto_download:
        raise SystemExit(f"não achei {nome} em {data_dir} nem em {destino} (e o download automático está desligado)")
    p = os.path.join(data_dir, nome)
    _baixar_huggingface(flag, size, p)
    return p


def carregar(caminho, split, limite=0, seed=0):
    """(imagens uint8 (N, H, W[, C]), rótulos int64 (N,)) de um split. limite > 0 sorteia esse número de linhas
    (sempre as mesmas para a mesma semente), para testes rápidos."""
    with np.load(caminho) as z:
        x = z[f"{split}_images"]
        y = np.asarray(z[f"{split}_labels"]).reshape(len(x), -1)[:, 0].astype(np.int64)
    if limite and len(x) > limite:
        idx = np.sort(np.random.default_rng(seed).choice(len(x), limite, replace=False))
        x, y = x[idx], y[idx]
    return x, y
