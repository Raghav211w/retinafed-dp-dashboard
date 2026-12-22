from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image


def rgb(image: bytes | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, bytes):
        image = Image.open(BytesIO(image))
    if isinstance(image, Image.Image):
        if image.width * image.height > 32000000:
            raise ValueError("Image exceeds 32 MP")
        image = image.convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def crop_fundus(img_rgb, tol: int = 7) -> np.ndarray:
    a = rgb(img_rgb)
    m = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) > tol
    y = np.flatnonzero(m.any(1))
    x = np.flatnonzero(m.any(0))
    return a[y[0] : y[-1] + 1, x[0] : x[-1] + 1] if y.size else a


def pad_to_square(img_rgb: np.ndarray) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    a, b = max(w - h, 0), max(h - w, 0)
    return cv2.copyMakeBorder(
        img_rgb, a // 2, a - a // 2, b // 2, b - b // 2, cv2.BORDER_CONSTANT, value=0
    )


def load_cropped_rgb(img_rgb, img_size: int = 256) -> np.ndarray:
    return cv2.resize(
        pad_to_square(crop_fundus(img_rgb)),
        (img_size, img_size),
        interpolation=cv2.INTER_AREA,
    )


def ben_graham_preprocess(
    img_rgb, img_size: int = 256, sigma_x: float = 10
) -> np.ndarray:
    a = load_cropped_rgb(img_rgb, img_size)
    return cv2.addWeighted(a, 4, cv2.GaussianBlur(a, (0, 0), sigma_x), -4, 128)


def build_fundus_mask(cropped_rgb: np.ndarray, tol: int = 7) -> np.ndarray:
    mask = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2GRAY) > tol
    return cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), "uint8")
    ).astype(bool)


def tensor(enhanced: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(enhanced).permute(2, 0, 1).float() / 255
    return (
        (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    ).unsqueeze(0)
