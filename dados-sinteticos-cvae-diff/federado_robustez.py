"""Robustez final: ruído gaussiano ou corrupções oficiais CIFAR-10-C/TissueMNIST-C."""
from dados import CIFAR10C_CORRUPTIONS, corrupcoes_tissuemnist
from federado_embeddings import real_embeddings
from federado_gerador import device_for
from federado_modelo import evaluate, loader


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
    for condition in test_conditions:
        if official:
            print(f"{result['dataset']}: {condition['corruption']}, severidade {condition['severity']}/5", flush=True)
        if condition.get("sigma") == 0:
            values = clean.copy()
        else:
            features, labels = real_embeddings(cfg, root, "test", **condition, **embedding_options)
            batches = loader(features, labels, cfg["batch_size"], input_space="embeddings")
            loss, metrics = evaluate(net, batches, device_for(cfg))
            values = {"loss": loss, **metrics}
        conditions.append({**condition, **values,
            **{f"{name}_drop": clean[name] - values[name]
               for name in ("accuracy", "balanced_accuracy", "f1_macro")},
            "loss_increase": values["loss"] - clean["loss"]})
    result["conditions"] = conditions
    return result
