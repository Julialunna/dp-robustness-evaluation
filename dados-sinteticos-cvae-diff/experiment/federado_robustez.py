"""Avaliação gaussiana final: somente inferência com o classificador global agregado."""
from federado_embeddings import real_embeddings
from federado_gerador import device_for
from federado_modelo import evaluate, loader


def evaluate_robustness(net, cfg, root, clean_loss, clean_metrics):
    options = cfg["robustness"]
    seed = options.get("noise_seed", cfg["seed"])
    clean = {"loss": clean_loss, **clean_metrics}
    conditions = []
    for sigma in options.get("sigmas", [0.0, 0.08, 0.16, 0.28]):
        if sigma == 0:
            values = clean.copy()
        else:
            features, labels = real_embeddings(cfg, root, "test", sigma=sigma, noise_seed=seed)
            batches = loader(features, labels, cfg["batch_size"], input_space="embeddings")
            loss, metrics = evaluate(net, batches, device_for(cfg))
            values = {"loss": loss, **metrics}
        conditions.append({"sigma": float(sigma), **values,
            **{f"{name}_drop": clean[name] - values[name]
               for name in ("accuracy", "balanced_accuracy", "f1_macro")},
            "loss_increase": values["loss"] - clean["loss"]})
    return {"noise": "gaussian", "noise_seed": seed, "conditions": conditions}
