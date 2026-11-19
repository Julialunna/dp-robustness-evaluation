"""Cliente Flower: somente a CNN é federada; imagens e geradores ficam locais."""
from pathlib import Path

import numpy as np
import torch
from flwr.client import ClientApp, NumPyClient

import dados
from artefatos import atomic_write
from federado_dados import cached_images, load_client_partition
from federado_gerador import device_for, prepare_client
from federado_modelo import evaluate as evaluate_model
from federado_modelo import get_weights, loader, model, set_weights


class FlowerClient(NumPyClient):
    def __init__(self, cfg, root, cid, channels, classes):
        self.cfg, self.cid, self.root = cfg, cid, Path(root)
        self.device = device_for(cfg)
        torch.manual_seed(cfg["seed"])
        self.net = model(channels, classes, cfg["classifier_width"]).to(self.device)
        self.images = self.labels = None

    def prepare_data(self):
        if self.images is not None:
            return
        folder = self.root / f"client_{self.cid:03d}"
        if not (folder / "synthetic.npz").exists():
            images, labels = load_client_partition(self.cfg, self.cid)
            folder.mkdir(parents=True, exist_ok=True)
            prepare_client(self.cfg, self.cid, images, labels, folder)
        self.images, self.labels = cached_images(self.root, self.cid)
        self.n = len(self.labels)
        if not self.n:
            raise ValueError(f"Cache vazio: cliente {self.cid}")
        if not (folder / "amostras.png").exists():
            self.save_samples(folder / "amostras.png")

    def save_samples(self, path):
        """Uma imagem do próprio cache por classe presente, em uma única figura."""
        from matplotlib.figure import Figure

        classes, first_indices = np.unique(self.labels, return_index=True)
        names = dados.nomes_das_classes(self.cfg["dataset"], self.cfg["data"])
        figure = Figure(figsize=(2.2 * len(classes), 3), layout="constrained")
        axes = figure.subplots(1, len(classes), squeeze=False)
        for axis, cls, idx in zip(axes.flat, classes, first_indices):
            image = self.images[idx].squeeze()
            axis.imshow(image, cmap="gray" if image.ndim == 2 else None,
                        vmin=0, vmax=255, interpolation="nearest")
            axis.set_title(f"{cls}: {names[cls]}", fontsize=8, wrap=True)
            axis.axis("off")
        figure.suptitle(f"Cliente {self.cid} — uma imagem sintética por classe")
        atomic_write(path, lambda fh: figure.savefig(fh, format="png", dpi=120))

    def get_parameters(self, config):
        return get_weights(self.net)

    def fit(self, parameters, config):
        self.prepare_data()
        set_weights(self.net, parameters)
        seed = self.cfg["seed"] + self.cid + int(config["server_round"]) * self.cfg["num_clients"]
        torch.manual_seed(seed)
        batches = loader(self.images, self.labels, self.cfg["batch_size"], True, seed)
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
        images, labels = load_client_partition(self.cfg, self.cid, split="val")
        batches = loader(images, labels, self.cfg["batch_size"])
        loss, metrics = evaluate_model(self.net, batches, self.device)
        return loss, len(labels), {"client_id": self.cid, **metrics}


def make_client_app(cfg, root, channels, classes):
    def client_fn(context):
        cid = int(context.node_config["partition-id"])
        return FlowerClient(cfg, root, cid, channels, classes).to_client()
    return ClientApp(client_fn=client_fn)
