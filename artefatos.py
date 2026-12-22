"""Publica artefatos completos sem substituir o destino por uma escrita parcial."""
import json
import os
from pathlib import Path
import tempfile


def print_run_config(cfg):
    """Publica os parâmetros do treino antes dos demais logs, sem depender de ML."""
    synthetic = cfg.get("use_synthetic", True)
    partition = cfg.get("partition", "não informado")
    alpha = cfg.get("alpha", "não informado") if partition == "dirichlet" else "não se aplica"
    dp = (cfg.get("generator") or {}).get("dp") or {}
    epsilon = dp.get("epsilon", 8.0) if dp.get("enabled", False) else "desativado"
    if dp.get("enabled", False) and not synthetic:
        epsilon = f"{epsilon} (não aplicado: use_synthetic=false)"
    fields = {
        "dataset": cfg.get("dataset", "não informado"),
        "use_synthetic": str(synthetic).lower(),
        "input_space": cfg.get("input_space", "images"),
        "aggregation": cfg.get("aggregation", "fedavg"),
        "partition": partition,
        "alpha": alpha,
        "epsilon": epsilon,
    }
    print(" | ".join(f"{key}={value}" for key, value in fields.items()), flush=True)


def atomic_write(path, writer):
    """writer recebe um arquivo binário temporário, no mesmo filesystem do destino."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as fh:
            temporary = Path(fh.name)
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(path, lambda fh: fh.write(json.dumps(value, indent=2).encode("utf-8")))
