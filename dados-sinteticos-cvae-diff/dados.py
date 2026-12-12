"""Lê splits NPZ e prepara PathMNIST 64x64 ou CIFAR-10 32x32 pelo Hugging Face.

Arquivo esperado: <data>/<flag>_<size>.npz, no formato oficial do MedMNIST:
  train_images (N, H, W) ou (N, H, W, C) uint8 e train_labels (N, 1); o mesmo para val_* e test_*.
Se faltar e auto_download=True, baixa o espelho comunitário fixado por commit,
salva o NPZ em data_dir, compartilhado entre seeds. CIFAR-10 usa 90%/10% do
treino original para treino/validação, com divisão estratificada e seed fixa 42.
Os metadados vêm de <data>/metadata, de ./metadata ou das definições internas de
PathMNIST e CIFAR-10. Outros datasets/resoluções continuam aceitos por NPZ local.
CIFAR-10-C usa os arquivos oficiais .npy em <data>/CIFAR-10-C, separados por
corrupção e blocos de severidade, sem conversão para NPZ.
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
CIFAR10C_CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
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
    print(f"[Hugging Face] baixando {repo}@{revision}...", flush=True)
    dataset = load_dataset(repo, revision=revision)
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


def caminho_cifar10c(data_dir, auto_download=True):
    """Localiza a pasta dos arquivos oficiais ou baixa e extrai o conjunto uma vez."""
    folder = os.path.join(data_dir, "CIFAR-10-C")
    if not os.path.exists(os.path.join(folder, "labels.npy")):
        if not auto_download:
            raise SystemExit(f"não achei CIFAR-10-C em {folder} (e o download automático está desligado)")
        from torchvision.datasets.utils import download_and_extract_archive

        download_and_extract_archive("https://zenodo.org/records/2535967/files/CIFAR-10-C.tar",
                                     data_dir, md5="56bf5dcef84df0e2308c6dcbcbbd8499")
    return folder


def carregar(caminho, split, limite=0, seed=0, *, corruption=None, severity=1):
    """(imagens uint8 (N, H, W[, C]), rótulos int64 (N,)) de um split. limite > 0 sorteia esse número de linhas
    (sempre as mesmas para a mesma semente), para testes rápidos.
    Com corruption, caminho é a pasta CIFAR-10-C; severity seleciona um dos cinco blocos do teste.
    """
    if corruption is None:
        with np.load(caminho) as z:
            x = z[f"{split}_images"]
            y = np.asarray(z[f"{split}_labels"]).reshape(len(x), -1)[:, 0].astype(np.int64)
    else:
        if split != "test" or severity not in range(1, 6):
            raise ValueError("CIFAR-10-C requer split='test' e severity entre 1 e 5")
        n = HF_CIFAR10["counts"]["test"]
        start, stop = (severity - 1) * n, severity * n
        x = np.load(os.path.join(caminho, f"{corruption}.npy"), mmap_mode="r")[start:stop]
        # As cinco severidades preservam os mesmos rótulos do teste limpo.
        y = np.load(os.path.join(caminho, "labels.npy"), mmap_mode="r")[:n].astype(np.int64)
    if limite and len(x) > limite:
        idx = np.sort(np.random.default_rng(seed).choice(len(x), limite, replace=False))
        x, y = x[idx], y[idx]
    return x, y
