"""
Chargement du CNN entraîné (EfficientNet-B3) et prédiction sur une image du fond d'œil.

Sorties transmises au module flou, à partir des probabilités p_0..p_4 :
    S = sum_k k * p_k  (sévérité attendue, [0, 4])      C = max_k p_k  (confiance, [0, 1])
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import timm
import torch

from preprocessing import preprocess_image, to_tensor

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


@dataclass
class Prediction:
    probs: np.ndarray                 # probabilités des 5 grades
    grade: int                        # grade prédit (argmax)
    S: float                          # sévérité attendue
    C: float                          # confiance
    image: np.ndarray = field(repr=False)          # image prétraitée (RGB uint8), pour l'affichage / Grad-CAM
    tensor: torch.Tensor = field(repr=False)       # entrée normalisée du réseau
    seconds: float = 0.0              # temps de prétraitement + inférence


class RetinaModel:
    def __init__(self, models_dir: Path | str = MODELS_DIR, device: str = "cpu"):
        models_dir = Path(models_dir)
        with open(models_dir / "model_config.json", encoding="utf-8") as f:
            self.config = json.load(f)
        self.device = torch.device(device)
        self.class_names = self.config["class_names"]
        self.img_size = self.config["img_size"]

        self.net = timm.create_model(self.config["model_name"], pretrained=False,
                                     num_classes=self.config["num_classes"])
        state = torch.load(models_dir / "best_model.pth", map_location=self.device, weights_only=True)
        self.net.load_state_dict(state)          # strict : erreur si les poids ne correspondent pas
        self.net.to(self.device).eval()

    @torch.no_grad()
    def predict(self, img_rgb: np.ndarray) -> Prediction:
        """img_rgb : image brute (RGB uint8, n'importe quelle taille)."""
        t0 = time.perf_counter()
        image = preprocess_image(img_rgb, self.img_size)
        x = to_tensor(image, self.config["mean"], self.config["std"]).to(self.device)
        probs = torch.softmax(self.net(x).float(), dim=1)[0].cpu().numpy()
        S = float((probs * np.arange(len(probs))).sum())
        C = float(probs.max())
        return Prediction(probs, int(probs.argmax()), S, C, image, x, time.perf_counter() - t0)
