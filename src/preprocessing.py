"""
Prétraitement des images du fond d'œil.

IDENTIQUE à celui du notebook d'entraînement (notebooks/train_cnn.ipynb) : toute différence ici
fausserait les prédictions du modèle. Chaîne : recadrage -> carré -> redimensionnement -> CLAHE.
"""
import cv2
import numpy as np


def load_rgb(path) -> np.ndarray:
    """Lit une image depuis un fichier et la renvoie en RGB (uint8)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Image illisible : {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_rgb_bytes(data: bytes) -> np.ndarray:
    """Décode une image JPEG/PNG reçue en mémoire (téléversement Streamlit) en RGB (uint8)."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Fichier non reconnu comme image JPEG ou PNG.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop_retina(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Supprime les bords noirs autour de la rétine."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not mask.any():                    # image entièrement sombre : on ne coupe rien
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def pad_to_square(img: np.ndarray) -> np.ndarray:
    """Complète l'image en carré avec du noir, centrée."""
    h, w = img.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Égalisation adaptative du contraste sur la luminance (espace LAB)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    lab = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess_image(img: np.ndarray, size: int = 300) -> np.ndarray:
    """Chaîne complète : recadrage -> carré -> redimensionnement -> CLAHE. Entrée et sortie en RGB uint8."""
    img = crop_retina(img)
    img = pad_to_square(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return apply_clahe(img)


def to_tensor(img: np.ndarray, mean, std):
    """RGB uint8 (H, W, 3) -> tenseur normalisé (1, 3, H, W), comme ToTensor + Normalize du notebook."""
    import torch

    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0)
