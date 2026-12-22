"""Robustez final: ruído gaussiano ou corrupções oficiais CIFAR-10-C/TissueMNIST-C."""
import numpy as np
import torch

import dados
from dados import CIFAR10C_CORRUPTIONS, corrupcoes_tissuemnist
from federado_dados import load_real_split
from federado_embeddings import real_embeddings
from federado_gerador import device_for
from federado_modelo import evaluate, loader


def _image_batches(images, labels, batch_size, *, sigma=0.0, noise_seed=0):
    """Pixels -> NCHW float32 [-1,1], com ruído em [0,1] antes da normalização."""
    rng = np.random.default_rng(noise_seed)
    for start in range(0, len(labels), batch_size):
        stop = start + batch_size
        # Slices também permitem vistas de corrupções que geram um lote por vez.
        x = torch.from_numpy(np.array(images[start:stop], copy=True)).float()
        x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
        if sigma > 0:
            noise = rng.standard_normal(tuple(x.shape), dtype=np.float32)
            x = (x / 255.0 + sigma * torch.from_numpy(noise)).clamp_(0.0, 1.0)
            x = x * 2.0 - 1.0
        else:
            x = x / 127.5 - 1.0
        yield x, torch.as_tensor(labels[start:stop], dtype=torch.long)


def evaluate_robustness(net, cfg, root, clean_loss, clean_metrics):
    options = cfg["robustness"]
    official = cfg["dataset"] in ("cifar10", "tissuemnist")
    if official:
        corruptions = (CIFAR10C_CORRUPTIONS if cfg["dataset"] == "cifar10"
                       else corrupcoes_tissuemnist())
        test_conditions = [{"corruption": corruption, "severity": severity}
                           for corruption in corruptions for severity in range(1, 6)]
        embedding_options = {}
        result = {"dataset": f"{cfg['dataset']}c"}
    else:
        seed = options.get("noise_seed", cfg["seed"])
        test_conditions = [{"sigma": float(sigma)} for sigma in options.get("sigmas", [0.0, 0.08, 0.16, 0.28])]
        embedding_options = {"noise_seed": seed}
        result = {"noise": "gaussian", "noise_seed": seed}
    clean = {"loss": clean_loss, **clean_metrics}
    conditions = []
    input_space = cfg.get("input_space", "images")
    clean_images = clean_labels = tissue_rng_state = None
    for condition in test_conditions:
        if official:
            print(f"{result['dataset']}: {condition['corruption']}, severidade {condition['severity']}/5", flush=True)
        if condition.get("sigma") == 0:
            values = clean.copy()
        else:
            if input_space == "images":
                if official and cfg["dataset"] == "cifar10":
                    folder = dados.caminho_cifar10c(cfg["data"], cfg["auto_download"])
                    images, labels = dados.carregar(folder, "test", cfg["limit_eval"],
                                                    cfg["seed"], **condition)
                else:
                    if clean_images is None:
                        clean_images, clean_labels = load_real_split(cfg, "test", cfg["limit_eval"])
                    images, labels = clean_images, clean_labels
                    if official:
                        state = tissue_rng_state if condition["corruption"] == "impulse_noise" else None
                        images = dados.TissueMNISTC(images, **condition, rng_state=state)
                batches = _image_batches(images, labels, cfg["batch_size"],
                                         sigma=condition.get("sigma", 0.0),
                                         noise_seed=options.get("noise_seed", cfg["seed"]))
            else:
                features, labels = real_embeddings(cfg, root, "test", **condition, **embedding_options)
                batches = loader(features, labels, cfg["batch_size"], input_space="embeddings")
            loss, metrics = evaluate(net, batches, device_for(cfg))
            if input_space == "images" and official and cfg["dataset"] == "tissuemnist":
                if condition["corruption"] == "impulse_noise":
                    tissue_rng_state = images.rng.bit_generator.state
            values = {"loss": loss, **metrics}
        conditions.append({**condition, **values,
            **{f"{name}_drop": clean[name] - values[name]
               for name in ("accuracy", "balanced_accuracy", "f1_macro")},
            "loss_increase": values["loss"] - clean["loss"]})
    result["conditions"] = conditions
    return result
