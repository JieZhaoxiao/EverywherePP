"""Portable entry points for the six archived panels."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torchvision import models, transforms

from .dataset import ROOT, clean_pixels, load_data, panels

def numerics(seed=0):
 import random,numpy as np,torch
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.use_deterministic_algorithms(True,warn_only=True)



def classifier(name, device):
    weights = {
        "resnet50": models.ResNet50_Weights.IMAGENET1K_V2,
        "densenet121": models.DenseNet121_Weights.IMAGENET1K_V1,
        "convnext_tiny": models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
        "mobilenet_v2": models.MobileNet_V2_Weights.IMAGENET1K_V1,
    }
    net = getattr(models, name)(weights=weights[name])
    norm = transforms.Normalize([.485, .456, .406], [.229, .224, .225])
    return torch.nn.Sequential(norm, net).to(device).eval().requires_grad_(False)


def make_idaa(model, cfg):
    vendor = str(ROOT / "TransferAttack")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    from transferattack.input_transformation.idaa import IDAA

    class FixedSourceIDAA(IDAA):
        def load_model(self, model_name):
            return model

    return FixedSourceIDAA(model_name=cfg["source"], targeted=True,
                           device="cuda:0", epoch=cfg["updates"], **cfg["parameters"])


def generate(panel, output, batches, ranking_path=None):
    from .cfm import attack as cfm_attack
    from .idaa import idaa
    from .views import Views

    if not torch.cuda.is_available():
        raise RuntimeError("The original generation code requires a CUDA device.")
    rows, rankings = load_data(ranking_path)
    cfg = panels()[panel]
    directory = (Path(output) / Path(panel).name).resolve()
    for protected in ("data", "output", "TransferAttack", "EverywherePP", "api", "evaluation"):
        if directory.is_relative_to((ROOT / protected).resolve()):
            raise ValueError("Choose a separate directory for regenerated images.")
    directory.mkdir(exist_ok=True, parents=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Use a new or empty destination: {directory}")
    numerics()
    model = classifier("resnet50", "cuda:0")
    size = cfg["batch_size"]
    stop = len(rows) if batches is None else size * batches
    for offset in range(0, stop, size):
        batch = rows[offset:offset + size]
        numerics(offset)
        pixels = np.stack([clean_pixels(row["filename"]) for row in batch])
        x = torch.from_numpy(pixels.astype(np.float32)/255).permute(0, 3, 1, 2).contiguous().cuda()
        labels = torch.tensor([[r[k] for r in batch] for k in ("label", "targeted_label")], device=x.device)
        if cfg["method"] == "cfm":
            ranks = [rankings[r["filename"]] for r in batch] if cfg["N"] else []
            delta, _ = cfm_attack(model, x, labels[1], cfg, ranks, offset)
        else:
            views = Views(cfg, batch, offset, rankings) if cfg["N"] else None
            base = make_idaa(model, cfg)
            delta = idaa(base, x, labels, views) if views else base(x, labels)
        if not torch.isfinite(delta).all() or float(delta.abs().max()) > cfg["parameters"]["epsilon"] + 1e-5:
            raise ValueError(f"Invalid perturbation at batch offset {offset}")
        images = (x + delta).detach().permute(0, 2, 3, 1).cpu().numpy()
        images = np.rint(np.clip(images, 0, 1)*255).astype(np.uint8)
        for row, image in zip(batch, images):
            Image.fromarray(image).save(directory / row["filename"], format="PNG")
        print(f"{offset + len(batch)}/{stop} -> {directory}", flush=True)
