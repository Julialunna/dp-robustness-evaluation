"""Lê splits NPZ e prepara PathMNIST 64x64 ou CIFAR-10 32x32 pelo Hugging Face.

Arquivo esperado: <data>/<flag>_<size>.npz, no formato oficial do MedMNIST:
  train_images (N, H, W) ou (N, H, W, C) uint8 e train_labels (N, 1); o mesmo para val_* e test_*.
Se faltar e auto_download=True, baixa o espelho comunitário fixado por commit,
salva o NPZ em MEDMNIST_CACHE_DIR (se definido) ou data_dir, compartilhado entre seeds.
CIFAR-10 usa 90%/10% do treino original para treino/validação, com divisão estratificada e seed fixa 42.
Os metadados vêm de <data>/metadata, de ./metadata ou das definições internas de
PathMNIST e CIFAR-10. Outros datasets/resoluções continuam aceitos por NPZ local.
"""
import json
import os
import random
import tempfile
import time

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
HF_CIFAR10 = {
    "repo": "uoft-cs/cifar10",
    "revision": "0b2714987fa478483af9968de7c934580d0bb9a2",
    "counts": {"train": 45000, "val": 5000, "test": 10000},
}
PATHMNIST_LABELS = (
    "adipose", "background", "debris", "lymphocytes", "mucus",
    "smooth muscle", "normal colon mucosa", "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium",
)
CIFAR10_LABELS = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def metadados(flag, data_dir):
    for d in (os.path.join(data_dir, "metadata"), os.path.join(AQUI, "metadata")):
        p = os.path.join(d, f"{flag}.json")
        if os.path.exists(p):
            with open(p) as fh:
                return json.load(fh)
    if flag == "pathmnist":
        labels, counts = PATHMNIST_LABELS, HF_PATHMNIST["counts"]
    elif flag == "cifar10":
        labels, counts = CIFAR10_LABELS, HF_CIFAR10["counts"]
    else:
        raise SystemExit(f"sem metadados para {flag!r} (procurei em {data_dir}/metadata e {AQUI}/metadata)")
    return {"flag": flag, "n_classes": len(labels), "n_channels": 3,
            "labels": {str(i): label for i, label in enumerate(labels)},
            "n_samples": counts.copy()}


def nomes_das_classes(flag, data_dir):
    meta = metadados(flag, data_dir)
    return [meta["labels"][str(c)] for c in range(int(meta["n_classes"]))]


def _converter_split_hf(rows, split, expected, *, size=64, n_classes=9, image_key="image"):
    """Preserva a ordem e os pixels do espelho, sem resize ou nova divisão."""
    if len(rows) != expected:
        raise ValueError(f"{split}: esperado {expected} exemplos, recebido {len(rows)}")
    shape = (size, size, 3)
    images = np.empty((expected, *shape), dtype=np.uint8)
    labels = np.empty((expected, 1), dtype=np.int64)
    for i, row in enumerate(rows):
        image = np.asarray(row[image_key])
        if image.shape != shape or image.dtype != np.uint8:
            raise ValueError(f"{split}[{i}]: imagem {image.shape}/{image.dtype}; esperado RGB uint8 {size}x{size}")
        label = row["label"]
        if (isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer))
                or not 0 <= label < n_classes):
            raise ValueError(f"{split}[{i}]: rótulo inválido {label!r}")
        if "split" in row and row["split"] != split:
            raise ValueError(f"{split}[{i}]: coluna split inconsistente: {row['split']!r}")
        images[i], labels[i, 0] = image, label
        if (i + 1) % 10000 == 0:
            print(f"  {split}: {i + 1}/{expected}", flush=True)
    return images, labels


def _baixar_cifar10_torchvision(target):
    """Fallback oficial da Univ. de Toronto caso o Hugging Face retorne 429 Too Many Requests."""
    from torchvision.datasets import CIFAR10

    print("[Fallback torchvision] baixando CIFAR-10 direto de cs.toronto.edu...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tr_full = CIFAR10(root=tmp, train=True, download=True)
        te_full = CIFAR10(root=tmp, train=False, download=True)
        x_all = np.asarray(tr_full.data, dtype=np.uint8)
        y_all = np.asarray(tr_full.targets, dtype=np.int64)
        x_test = np.asarray(te_full.data, dtype=np.uint8)
        y_test = np.asarray(te_full.targets, dtype=np.int64)
    rng = np.random.default_rng(42)
    train_idx, val_idx = [], []
    for cls in range(10):
        idx = rng.permutation(np.flatnonzero(y_all == cls))
        nv = len(idx) // 10
        val_idx.append(idx[:nv])
        train_idx.append(idx[nv:])
    tr_i = np.sort(np.concatenate(train_idx))
    va_i = np.sort(np.concatenate(val_idx))
    arrays = {
        "source_repo": np.asarray("torchvision:CIFAR10"),
        "source_revision": np.asarray("fallback"),
        "split_seed": np.asarray(42),
        "train_images": x_all[tr_i],
        "train_labels": y_all[tr_i, None],
        "val_images": x_all[va_i],
        "val_labels": y_all[va_i, None],
        "test_images": x_test,
        "test_labels": y_test[:, None],
    }
    print(f"[Fallback torchvision] salvando {target}...", flush=True)
    atomic_write(target, lambda fh: np.savez_compressed(fh, **arrays))
    print(f"[ok] {target} (CIFAR-10 preparado via torchvision)", flush=True)


def _baixar_huggingface(flag, size, target):
    if (flag, size) == ("pathmnist", 64):
        source, image_key, n_classes = HF_PATHMNIST, "image", 9
    elif (flag, size) == ("cifar10", 32):
        source, image_key, n_classes = HF_CIFAR10, "img", 10
    else:
        raise SystemExit(f"Download Hugging Face disponível para pathmnist 64x64 e cifar10 32x32; "
                         f"forneça {flag}_{size}.npz localmente para essa configuração.")
    from datasets import load_dataset

    repo, revision = source["repo"], source["revision"]
    dataset = None
    last_error = None
    for tentativa in range(1, 5):
        try:
            print(f"[Hugging Face] baixando {repo}@{revision}...", flush=True)
            dataset = load_dataset(repo, revision=revision)
            break
        except Exception as exc:
            last_error = exc
            msg = str(exc)
            retryable = ("429" in msg or "Too Many Requests" in msg
                         or isinstance(exc, (OSError, TimeoutError)))
            if not retryable:
                raise
            if tentativa < 4:
                espera = 10 * (2 ** (tentativa - 1)) + random.uniform(0, 5)
                print(f"[aviso] Hugging Face retornou erro ({exc}); tentando novamente em {espera:.0f}s...", flush=True)
                time.sleep(espera)
    if dataset is None:
        if (flag, size) == ("cifar10", 32):
            print(f"[aviso] Hugging Face indisponível ({last_error}); usando fallback torchvision.", flush=True)
            _baixar_cifar10_torchvision(target)
            return
        raise last_error
    arrays = {"source_repo": np.asarray(repo), "source_revision": np.asarray(revision)}
    if flag == "cifar10":
        train_val = dataset["train"].train_test_split(test_size=0.1, seed=42, stratify_by_column="label")
        dataset = {"train": train_val["train"], "val": train_val["test"], "test": dataset["test"]}
        arrays["split_seed"] = np.asarray(42)
    for split, expected in source["counts"].items():
        print(f"[Hugging Face] convertendo {split}: {expected} imagens...", flush=True)
        arrays[f"{split}_images"], arrays[f"{split}_labels"] = _converter_split_hf(
            dataset[split], split, expected, size=size, n_classes=n_classes, image_key=image_key)
    print(f"[Hugging Face] salvando {target}...", flush=True)
    atomic_write(target, lambda fh: np.savez_compressed(fh, **arrays))
    print(f"[ok] {target} (splits, resolução e rótulos conferidos)", flush=True)


def caminho_npz(flag, size, data_dir, destino, auto_download=True):
    """Procura o NPZ local ou em cache compartilhado; se faltar, baixa via Hugging Face."""
    nome = f"{flag}_{size}.npz"
    cache_dir = os.environ.get("MEDMNIST_CACHE_DIR", "").strip()
    search_dirs = [d for d in (data_dir, cache_dir, destino) if d]
    for d in search_dirs:
        p = os.path.join(d, nome)
        if os.path.exists(p):
            return p
    if not auto_download:
        raise SystemExit(f"não achei {nome} em {data_dir} nem em {destino} (e o download automático está desligado)")
    target_dir = cache_dir or data_dir
    p = os.path.join(target_dir, nome)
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
