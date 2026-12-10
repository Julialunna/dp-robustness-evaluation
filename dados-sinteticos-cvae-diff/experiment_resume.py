"""Validação e preparação de retomadas; não executa treinamentos."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random

from artefatos import atomic_json


def experiment_seeds(runs, base_seed):
    if runs < 1:
        raise ValueError("--runs deve ser positivo")
    return random.Random(base_seed).sample(range(2**31), runs)


def resolve_config(config, base_dir):
    """Resolve cópias com a mesma referência de caminhos do JSON original."""
    cfg = copy.deepcopy(config)
    if cfg.get("limit_eval", 0) != 0:
        raise ValueError("Use limit_eval=0 para manter o teste oficial completo nas repetições")
    for key in ("data", "output"):
        cfg[key] = str((Path(base_dir) / cfg[key]).resolve())
    # Congela o default antes de mudar cfg.seed em cada repetição.
    cfg.setdefault("robustness", {}).setdefault("noise_seed", cfg["seed"])
    return cfg


def load_resume_state(group, cfg, runs, base_seed):
    """Confere configuração e seeds; o resumo define quais seeds terminaram."""
    saved = json.loads((group / "config.json").read_text())
    if saved != cfg:
        raise ValueError(f"Configuração incompatível com a retomada: {group}")
    summary = json.loads((group / "summary.json").read_text())
    if summary["seeds"] != experiment_seeds(runs, base_seed):
        raise ValueError(f"Seeds ou número de execuções incompatíveis: {group}")
    return summary["runs"]


def prepare_run(group, record, cfg):
    """Pula seeds concluídas e prepara uma saída nova para cada seed pendente."""
    if "metric" in record:
        print(f"Seed {record['seed']} já concluída; pulando.", flush=True)
        return False
    folder = group / f"seed_{record['seed']}" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    effective = copy.deepcopy(cfg)
    effective.update(seed=record["seed"], output=str(folder / "output"))
    atomic_json(folder / "config.json", effective)
    record.update(config=str(folder / "config.json"), output=effective["output"])
    return True
