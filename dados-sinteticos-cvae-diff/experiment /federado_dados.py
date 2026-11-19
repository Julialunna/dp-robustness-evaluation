"""Partições reproduzíveis e cache de imagens por cliente; sem DP."""
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import Dataset
from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner

import dados

#imagems 28x28 não dá!!
def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    cfg.setdefault("use_synthetic", True)
    if not isinstance(cfg["use_synthetic"], bool):
        raise ValueError("use_synthetic deve ser true ou false")
    for key in ("data", "output"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    if cfg["min_client_size"] < 2:
        raise ValueError("Cada cliente precisa de pelo menos 2 imagens")
    return cfg


def make_partitioner(labels, n, mode, alpha, seed, minimum=2):
    """Configura o particionador Flower; cada cliente solicita seu próprio ID."""
    if len(labels) < n * minimum:
        raise ValueError("Dados insuficientes para o mínimo por cliente")
    dataset = Dataset.from_dict({"index": np.arange(len(labels)), "label": labels}).shuffle(seed=seed)
    if mode == "iid":
        partitioner = IidPartitioner(num_partitions=n)
    elif mode == "dirichlet":
        partitioner = DirichletPartitioner(
            num_partitions=n, partition_by="label", alpha=alpha,
            min_partition_size=minimum, self_balancing=True, shuffle=True, seed=seed,
        )
    else:
        raise ValueError("Particionamento inválido")
    partitioner.dataset = dataset
    return partitioner


def source_path(cfg):
    return dados.caminho_npz(cfg["dataset"], cfg["size"], cfg["data"],
                              str(Path(cfg["output"]) / "dados"), cfg["auto_download"])


def experiment_dir(cfg):
    """Separa os resultados por dados, modo de treino, parâmetros e código."""
    # O conteúdo do arquivo, parâmetros e implementação invalidam caches antigos.
    path = source_path(cfg)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    signature = {k: cfg[k] for k in ("dataset", "size", "seed", "num_clients", "partition", "alpha",
                                     "min_client_size", "limit_train")}
    signature["use_synthetic"] = cfg.get("use_synthetic", True)
    signature["source_sha256"] = h.hexdigest()
    code = hashlib.sha256()
    code_files = ["federado_dados.py", "dados.py", "artefatos.py"]
    if signature["use_synthetic"]:
        signature["generator"] = cfg["generator"]
        code_files.extend(["federado_gerador.py", "cvae.py", "difusao.py", "gerar.py", "extrator.py"])
    for name in code_files:
        code.update(Path(__file__).with_name(name).read_bytes())
    signature["code_sha256"] = code.hexdigest()
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    root = Path(cfg["output"]) / digest
    root.mkdir(parents=True, exist_ok=True)
    return root


def load_real_split(cfg, split, limit=0):
    """Carrega diretamente do NPZ o split real solicitado."""
    return dados.carregar(source_path(cfg), split, limit, cfg["seed"])


def load_client_partition(cfg, cid, split="train"):
    """Obtém treino ou validação real pelo ID, com divisão fixa entre rodadas."""
    limit = cfg["limit_train"] if split == "train" else cfg["limit_eval"]
    minimum = cfg["min_client_size"] if split == "train" else 1
    x, y = load_real_split(cfg, split, limit)
    partitioner = make_partitioner(y, cfg["num_clients"], cfg["partition"], cfg["alpha"],
                             cfg["seed"], minimum)
    partition = partitioner.load_partition(cid)
    idx = np.sort(np.asarray(partition["index"], dtype=np.int64))
    return x[idx], y[idx]


def cached_images(root, cid):
    with np.load(Path(root) / f"client_{cid:03d}" / "synthetic.npz") as z:
        return z["images"], z["labels"]
