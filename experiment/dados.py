"""Lê splits NPZ e prepara PathMNIST 64x64 ou CIFAR-10 32x32 pelo Hugging Face.

Arquivo esperado: <data>/<flag>_<size>.npz, no formato oficial do MedMNIST:
  train_images (N, H, W) ou (N, H, W, C) uint8 e train_labels (N, 1); o mesmo para val_* e test_*.
Se faltar e auto_download=True, baixa o espelho comunitário fixado por commit,
salva o NPZ em MEDMNIST_CACHE_DIR (se definido) ou data_dir, compartilhado entre seeds.
CIFAR-10 usa 90%/10% do treino original para treino/validação, com divisão estratificada e seed fixa 42.
Os metadados vêm de <data>/metadata, de ./metadata ou das definições internas de
PathMNIST e CIFAR-10. TissueMNIST usa o NPZ oficial com MD5 dos metadados.
CIFAR-10-C usa os arquivos oficiais .npy em <data>/CIFAR-10-C, separados por
corrupção e blocos de severidade, sem conversão para NPZ.
TissueMNIST-C aplica os operadores oficiais por lote sobre o teste limpo 224x224.
"""
import json
import os
import random
import tempfile
import time
from copy import deepcopy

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


def corrupcoes_tissuemnist():
    """Registro oficial; importado apenas quando TissueMNIST-C é solicitado."""
    from medmnistc.corruptions.registry import CORRUPTIONS_DS
    return CORRUPTIONS_DS["tissuemnist"]


class TissueMNISTC:
    """Vista por lotes do teste limpo, compatível com extrator.extrair()."""
    def __init__(self, images, corruption, severity, rng_state=None):
        if images.dtype != np.uint8 or images.ndim != 3 or images.shape[1:] != (224, 224):
            raise ValueError("TissueMNIST-C requer imagens em cinza uint8 de 224x224")
        if type(severity) is not int or severity not in range(1, 6):
            raise ValueError("Severidade deve estar entre 1 e 5")
        self.images, self.severity = images, severity - 1
        self.corruptor = deepcopy(corrupcoes_tissuemnist()[corruption])
        self.rng = np.random.default_rng(0)  # seed padrão do DatasetManager oficial
        if rng_state is not None:
            self.rng.bit_generator.state = rng_state
        self.corruptor.rng = self.rng

    def __len__(self):
        return len(self.images)

    def __getitem__(self, batch):
        from PIL import Image

        # A API oficial aplica em RGB e reconverte TissueMNIST para cinza.
        return np.stack([np.asarray(Image.fromarray(self.corruptor.apply(
            Image.fromarray(image).convert("RGB"), self.severity)).convert("L"))
            for image in self.images[batch]])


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
    elif flag == "tissuemnist":
        from medmnist import INFO

        info = INFO[flag]
        return {"flag": flag, "task": info["task"], "n_classes": len(info["label"]),
                "n_channels": info["n_channels"], "labels": info["label"],
                "n_samples": info["n_samples"],
                "archives": {str(size): {"url": info[f"url_{size}"], "md5": info[f"MD5_{size}"]}
                             for size in (64, 128, 224)}}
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
    """Procura o NPZ local ou em cache compartilhado; se faltar, prepara uma cópia."""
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
    os.makedirs(target_dir, exist_ok=True)
    p = os.path.join(target_dir, nome)
    if flag == "tissuemnist":
        from torchvision.datasets.utils import download_url

        spec = metadados(flag, data_dir)["archives"][str(size)]
        download_url(spec["url"], target_dir, filename=nome, md5=spec["md5"])
    else:
        _baixar_huggingface(flag, size, p)
    return p


def caminho_cifar10c(data_dir, auto_download=True):
    """Localiza a pasta dos arquivos oficiais ou baixa e extrai o conjunto uma vez."""
    cache_dir = os.environ.get("MEDMNIST_CACHE_DIR", "").strip()
    search_dirs = [d for d in (data_dir, cache_dir) if d]
    for d in search_dirs:
        folder = os.path.join(d, "CIFAR-10-C")
        if os.path.exists(os.path.join(folder, "labels.npy")):
            return folder
    target_dir = cache_dir or data_dir
    folder = os.path.join(target_dir, "CIFAR-10-C")
    if not auto_download:
        raise SystemExit(f"não achei CIFAR-10-C em {folder} (e o download automático está desligado)")
    from torchvision.datasets.utils import download_and_extract_archive

    os.makedirs(target_dir, exist_ok=True)
    for tentativa in range(1, 4):
        try:
            download_and_extract_archive("https://zenodo.org/records/2535967/files/CIFAR-10-C.tar",
                                         target_dir, md5="56bf5dcef84df0e2308c6dcbcbbd8499")
            break
        except (OSError, TimeoutError) as exc:
            if tentativa == 3:
                raise
            espera = 10 * tentativa + random.uniform(0, 5)
            print(f"[aviso] falha ao baixar CIFAR-10-C ({exc}); tentando novamente em {espera:.0f}s...", flush=True)
            time.sleep(espera)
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
