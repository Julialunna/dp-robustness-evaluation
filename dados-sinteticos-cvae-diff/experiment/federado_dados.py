"""Partições reproduzíveis e caches de imagens/embeddings por cliente."""
import hashlib
import json
import math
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
    cfg.setdefault("input_space", "images")
    if cfg["input_space"] not in ("images", "embeddings"):
        raise ValueError("input_space deve ser images ou embeddings")
    cfg.setdefault("aggregation", "fedavg")
    if cfg["aggregation"] not in ("fedavg", "fedprox", "fednova", "feddyn"):
        raise ValueError("aggregation deve ser fedavg, fedprox, fednova ou feddyn")
    for key, default in (("fedprox_mu", 0.01), ("feddyn_alpha", 0.01)):
        value = cfg.setdefault(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} deve ser um número finito positivo")
    if cfg["input_space"] == "embeddings":
        from extrator import DIMS
        if cfg.get("generator", {}).get("backbone") not in DIMS:
            raise ValueError("Embeddings requerem generator.backbone válido")
        mlp = cfg.setdefault("mlp", {})
        mlp.setdefault("hidden_dims", [512, 256, 128])
        mlp.setdefault("dropout", 0.2)
        mlp.setdefault("weight_decay", 0.0001)
        if (not isinstance(mlp["hidden_dims"], list) or not mlp["hidden_dims"]
                or any(type(n) is not int or n < 1 for n in mlp["hidden_dims"])):
            raise ValueError("mlp.hidden_dims deve ser uma lista de inteiros positivos")
        for key in ("dropout", "weight_decay"):
            value = mlp[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"mlp.{key} deve ser um número finito não negativo")
        if mlp["dropout"] >= 1:
            raise ValueError("mlp.dropout deve ser menor que 1")
    robustness = cfg.setdefault("robustness", {})
    if not isinstance(robustness, dict):
        raise ValueError("robustness deve ser um objeto de configuração")
    robustness.setdefault("enabled", False)
    robustness.setdefault("sigmas", [0.0, 0.08, 0.16, 0.28])
    robustness.setdefault("noise_seed", cfg["seed"])
    if not isinstance(robustness["enabled"], bool):
        raise ValueError("robustness.enabled deve ser true ou false")
    sigmas = robustness["sigmas"]
    if (not isinstance(sigmas, list) or not sigmas
            or any(isinstance(s, bool) or not isinstance(s, (int, float))
                   or not math.isfinite(s) or s < 0 for s in sigmas)):
        raise ValueError("robustness.sigmas deve conter números finitos não negativos")
    if 0 not in sigmas or len(set(sigmas)) != len(sigmas):
        raise ValueError("robustness.sigmas deve incluir 0 e não pode repetir valores")
    robustness["sigmas"] = [float(s) for s in sigmas]
    seed = robustness["noise_seed"]
    if type(seed) is not int or not 0 <= seed <= np.iinfo(np.int64).max:
        raise ValueError("robustness.noise_seed deve ser um inteiro entre 0 e 2**63-1")
    if robustness["enabled"] and cfg["input_space"] != "embeddings":
        raise ValueError("robustness.enabled requer input_space=embeddings para avaliar com DINOv2")
    dp = cfg.get("generator", {}).get("dp")
    if dp is not None:
        if not isinstance(dp, dict) or not isinstance(dp.get("enabled", False), bool):
            raise ValueError("generator.dp deve ser um objeto com enabled booleano")
        dp.setdefault("enabled", False)
        for key, default in (("epsilon", 8.0), ("delta", 1e-5), ("max_grad_norm", 1.0)):
            value = dp.setdefault(key, default)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"generator.dp.{key} deve ser um número finito positivo")
        if dp["delta"] >= 1:
            raise ValueError("generator.dp.delta deve ser menor que 1")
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
    signature["input_space"] = cfg.get("input_space", "images")
    signature["source_sha256"] = h.hexdigest()
    code = hashlib.sha256()
    code_files = ["federado_dados.py", "dados.py", "artefatos.py"]
    if signature["input_space"] == "embeddings":
        signature["backbone"] = cfg["generator"]["backbone"]
        code_files.extend(["extrator.py", "federado_embeddings.py"])
    if signature["use_synthetic"]:
        signature["generator_dp"] = cfg["generator"].get("dp", {"enabled": False})
        if signature["input_space"] == "embeddings":
            keys = ("backbone", "embedding_batch", "validation_fraction", "cvae_epochs", "latent",
                    "hidden", "cvae_batch", "cvae_lr", "beta")
            signature["generator"] = {key: cfg["generator"][key] for key in keys}
            code_files.extend(["federado_gerador.py", "cvae.py"])
        else:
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


def synthetic_path(cfg, root, cid):
    name = "synthetic_embeddings.npz" if cfg.get("input_space", "images") == "embeddings" else "synthetic.npz"
    return Path(root) / f"client_{cid:03d}" / name


def cached_synthetic(cfg, root, cid):
    if cfg.get("input_space", "images") == "images":
        return cached_images(root, cid)
    from federado_embeddings import read_embeddings
    return read_embeddings(synthetic_path(cfg, root, cid), cfg)
