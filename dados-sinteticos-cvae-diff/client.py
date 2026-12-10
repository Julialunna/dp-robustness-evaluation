"""Cliente Flower: somente CNN/MLP é federada; dados e geradores ficam locais."""
from pathlib import Path

import torch
from flwr.client import ClientApp, NumPyClient

from federado_dados import cached_synthetic, load_client_partition, synthetic_path
from federado_gerador import device_for, prepare_client
from federado_modelo import evaluate as evaluate_model
from federado_modelo import build_model, get_weights, loader, set_weights


class FlowerClient(NumPyClient):
    def __init__(self, cfg, root, cid, channels, classes):
        self.cfg, self.cid, self.root = cfg, cid, Path(root)
        self.device = device_for(cfg)
        torch.manual_seed(cfg["seed"])
        self.input_space = cfg.get("input_space", "images")
        self.net = build_model(cfg, channels, classes).to(self.device)
        self.inputs = self.labels = None

    def prepare_data(self):
        if self.inputs is not None:
            return
        if self.cfg.get("use_synthetic", True):
            folder = self.root / f"client_{self.cid:03d}"
            if not synthetic_path(self.cfg, self.root, self.cid).exists():
                images, labels = load_client_partition(self.cfg, self.cid)
                folder.mkdir(parents=True, exist_ok=True)
                prepare_client(self.cfg, self.cid, images, labels, folder)
            self.inputs, self.labels = cached_synthetic(self.cfg, self.root, self.cid)
        elif self.input_space == "embeddings":
            from federado_embeddings import real_embeddings
            self.inputs, self.labels = real_embeddings(self.cfg, self.root, "train", self.cid)
        else:
            self.inputs, self.labels = load_client_partition(self.cfg, self.cid)
        self.n = len(self.labels)
        if not self.n:
            raise ValueError(f"Dados de treino vazios: cliente {self.cid}")

    def get_parameters(self, config):
        return get_weights(self.net)

    def fit(self, parameters, config):
        self.prepare_data()
        set_weights(self.net, parameters)
        seed = self.cfg["seed"] + self.cid + int(config["server_round"]) * self.cfg["num_clients"]
        torch.manual_seed(seed)
        batches = loader(self.inputs, self.labels, self.cfg["batch_size"], True, seed,
                         input_space=self.input_space)
        if self.input_space == "embeddings":
            optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["classifier_lr"],
                                          weight_decay=self.cfg["mlp"]["weight_decay"])
        else:
            optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg["classifier_lr"])
        self.net.train()
        total = count = 0
        for _ in range(self.cfg["local_epochs"]):
            for x, y in batches:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(self.net(x), y)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
                count += len(y)
        return get_weights(self.net), self.n, {"train_loss": total / count}

    def evaluate(self, parameters, config):
        """Avalia o modelo global no val real local, sem preparar geradores ou sintéticos."""
        set_weights(self.net, parameters)
        if self.input_space == "embeddings":
            from federado_embeddings import real_embeddings
            inputs, labels = real_embeddings(self.cfg, self.root, "val", self.cid)
        else:
            inputs, labels = load_client_partition(self.cfg, self.cid, split="val")
        batches = loader(inputs, labels, self.cfg["batch_size"], input_space=self.input_space)
        loss, metrics = evaluate_model(self.net, batches, self.device)
        return loss, len(labels), {"client_id": self.cid, **metrics}


def make_client_app(cfg, root, channels, classes):
    def client_fn(context):
        cid = int(context.node_config["partition-id"])
        return FlowerClient(cfg, root, cid, channels, classes).to_client()
    return ClientApp(client_fn=client_fn)
