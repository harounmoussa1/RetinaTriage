"""
Carte de chaleur Grad-CAM : zones de la rétine qui ont le plus influencé le grade prédit par le CNN.

Couche cible : conv_head d'EfficientNet (dernière convolution avant le pooling global),
la plus riche sémantiquement qui garde encore une information spatiale.
"""
from __future__ import annotations

import cv2
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from model import Prediction, RetinaModel


def retina_mask(image: np.ndarray, tol: int = 15) -> np.ndarray:
    """Masque (0/1) de la rétine sur l'image prétraitée : exclut les bandes noires ajoutées."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    binary = (gray > tol).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(binary)
    if contours:                      # on remplit le plus grand contour : le disque rétinien
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    else:
        mask[:] = 1
    return mask.astype(np.float32)


def compute_gradcam(model: RetinaModel, pred: Prediction, target_grade: int | None = None,
                    mask_background: bool = True, image_weight: float = 0.55):
    """
    Renvoie (cam, overlay) :
        cam     : carte (H, W) dans [0, 1]
        overlay : image prétraitée + carte de chaleur, RGB uint8
    target_grade : grade expliqué (par défaut le grade prédit).
    mask_background : met à zéro la carte hors de la rétine (bandes noires sans information).
    """
    target = pred.grade if target_grade is None else target_grade
    with GradCAM(model=model.net, target_layers=[model.net.conv_head]) as cam_engine:
        cam = cam_engine(input_tensor=pred.tensor, targets=[ClassifierOutputTarget(target)])[0]
    if mask_background:
        mask = retina_mask(pred.image)
        cam = cam * mask
        if cam.max() > 0:
            cam = cam / cam.max()          # ré-étale la carte sur [0, 1] à l'intérieur de la rétine
    overlay = show_cam_on_image(pred.image.astype(np.float32) / 255.0, cam, use_rgb=True,
                                image_weight=image_weight)
    if mask_background:
        overlay = np.where(mask[..., None] > 0, overlay, pred.image)   # fond laissé noir
    return cam, overlay
